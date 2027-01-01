include_fixture <- function() {
  root <- tempfile("stanli includes π ")
  dir.create(root)
  dir.create(file.path(root, "nested"))
  writeLines('#include <nested/center.stanfunctions>',
             file.path(root, "helpers.stanfunctions"), useBytes = TRUE)
  writeLines("real center() { return 2.0; }",
             file.path(root, "nested", "center.stanfunctions"), useBytes = TRUE)
  prior <- "theta ~ normal(shift + center(), 1);"
  writeLines(prior, file.path(root, "prior.stan"), useBytes = TRUE)
  tail <- paste0("transformed data { real shift = normal_rng(0, 1); }\n",
                 "parameters { real theta; }\nmodel {\n")
  code <- paste0('functions {\n#include "helpers.stanfunctions"\n',
                 '#include helpers.stanfunctions\n}\n', tail,
                 '#include prior.stan\n}\n')
  expanded <- paste0("functions { real center() { return 2.0; } }\n",
                     tail, prior, "\n}\n")
  file <- file.path(root, "model.stan")
  writeBin(charToRaw(enc2utf8(code)), file)
  list(root = root, file = file, code = code, expanded = expanded)
}

test_that("file and inline includes preserve model values and path precedence", {
  skip_without_runtime()
  f <- include_fixture()
  on.exit(unlink(f$root, recursive = TRUE), add = TRUE)
  expected <- log_prob_grad(stanli_model(code = f$expanded, seed = 41), 0.3)
  expect_false(identical(getwd(), f$root))
  expect_identical(log_prob_grad(stanli_model(file = f$file, seed = 41), 0.3),
                   expected)
  expect_identical(log_prob_grad(stanli_model(code = f$code, seed = 41,
                                             include_paths = f$root), 0.3), expected)
  dirs <- file.path(f$root, c("first", "second"))
  for (i in seq_along(dirs)) {
    dir.create(dirs[[i]])
    writeLines(sprintf("theta ~ normal(shift + center(), %d);", i + 1L),
               file.path(dirs[[i]], "prior.stan"))
  }
  for (paths in list(dirs, rev(dirs))) {
    scale <- if (identical(paths, dirs)) 2 else 3
    ref <- stanli_model(code = sub("center(), 1", paste0("center(), ", scale),
                                   f$expanded, fixed = TRUE), seed = 41)
    model <- stanli_model(file = f$file, include_paths = paths, seed = 41)
    expect_identical(log_prob_grad(model, 0.3), log_prob_grad(ref, 0.3))
  }
})

test_that("included models retain their source for seed rebuilds", {
  skip_without_runtime()
  f <- include_fixture()
  on.exit(unlink(f$root, recursive = TRUE), add = TRUE)
  model <- stanli_model(file = f$file)
  ref <- stanli_model(code = f$expanded)
  unlink(f$root, recursive = TRUE)
  opts <- list(seed = 7, chains = 1, warmup = 20, samples = 21,
               init_radius = 0, refresh = 0)
  got <- do.call(sample_model, c(list(model), opts))
  want <- do.call(sample_model, c(list(ref), opts))
  expect_identical(got$draws, want$draws)
  expect_identical(got$sampler, want$sampler)
  expect_identical(got$model$model_code, f$code)
})

test_that("include errors retain filenames and paths do not leak", {
  skip_without_runtime()
  f <- include_fixture()
  on.exit(unlink(f$root, recursive = TRUE), add = TRUE)
  writeLines("#include cycle.stan", file.path(f$root, "cycle.stan"))
  writeLines("parameters { real theta } model {}", file.path(f$root, "bad.stan"))
  expect_error(stanli_model(code = "#include missing.stan\n", include_paths = f$root),
                "missing.stan", fixed = TRUE)
  expect_error(stanli_model(code = "#include cycle.stan\n", include_paths = f$root),
                "recursively included", fixed = TRUE)
  expect_error(stanli_model(code = "#include bad.stan\n", include_paths = f$root),
                "bad.stan", fixed = TRUE)
  expect_error(stanli_model(code = f$code), "helpers.stanfunctions", fixed = TRUE)
  expect_s3_class(stanli_model(file = f$file), "stanli_model")
  for (paths in list(1, NA_character_, "", file.path(f$root, "absent"), f$file))
    expect_error(stanli_model(code = "model {}", include_paths = paths), "include_paths")
})

test_that("include resolution rejects code that is not a single string", {
  for (code in list(c("model {}", "invalid Stan"), NA_character_, 1L, NULL))
    expect_error(stanli:::resolve_include_paths(code, character()),
                 "code must be a single string of Stan source", fixed = TRUE)
  # The empty model still reaches the compiler, which warns about it.
  expect_identical(stanli:::resolve_include_paths(""), character())
})

test_that("the R JavaScript compiler uses Stan's nested include semantics", {
  skip_without_js_compiler()
  f <- include_fixture()
  on.exit(unlink(f$root, recursive = TRUE), add = TRUE)
  compile <- function(code) stanli:::mir_from_js(code, include_paths = f$root)
  mir <- compile(f$code)
  expect_true(startsWith(mir, "STANLI6:"))
  # Comments and string literals must never become filesystem dependencies.
  harmless <- paste0('/* #include absent.stan */\n// #include absent.stan\n',
                      'model { print("#include absent.stan"); }')
  looked_up <- character()
  with_mocked_bindings(
    lookup_include_file = function(name, include_paths) {
      looked_up <<- c(looked_up, name)
      NULL
    },
    .package = "stanli",
    expect_true(startsWith(compile(harmless), "STANLI6:"))
  )
  expect_identical(looked_up, character())
  expect_error(compile("#include absent.stan\n"), "absent.stan", fixed = TRUE)
  writeLines("#include cycle.stan", file.path(f$root, "cycle.stan"))
  expect_error(compile("#include cycle.stan\n"), "recursively included", fixed = TRUE)
  writeLines("parameters { real theta } model {}", file.path(f$root, "bad.stan"))
  expect_error(compile("#include bad.stan\n"), "bad.stan", fixed = TRUE)
  expect_error(stanli:::mir_from_js(f$code), "helpers.stanfunctions", fixed = TRUE)
  writeLines(f$expanded, file.path(f$root, "spaced π.stan"), useBytes = TRUE)
  for (directive in c('#include "spaced π.stan"\r\n',
                       '#include\n<spaced π.stan>\n',
                       '#include\t"spaced π.stan" // comment\n'))
    expect_true(startsWith(compile(directive), "STANLI6:"))
  # The bare alternative wins when it consumes more than the delimited form.
  # These filename characters are valid on Unix, but forbidden on Windows.
  if (.Platform$OS.type != "windows") {
    for (name in c('"body"tail', '<body>tail>')) {
      writeLines(f$expanded, file.path(f$root, name), useBytes = TRUE)
      expect_true(startsWith(compile(paste0("#include ", name, "\n")), "STANLI6:"))
    }
  }
  if (stanli_available())
    expect_identical(log_prob_grad(stanli_model(mir = mir, seed = 41), 0.3),
                     log_prob_grad(stanli_model(code = f$expanded, seed = 41), 0.3))
})

test_that("include resolution parity matrix holds across JS engines and native compiler", {
  skip_without_js_compiler()
  root <- tempfile("stanli includes matrix ")
  model_dir <- file.path(root, "model_pkg", "stan")
  sub_dir <- file.path(model_dir, "sub")
  sib_dir <- file.path(root, "model_pkg", "shared", "stan")
  top_dir <- file.path(root, "top_shared")
  alt_dir <- file.path(root, "alt_override")
  dir.create(sub_dir, recursive = TRUE)
  dir.create(sib_dir, recursive = TRUE)
  dir.create(top_dir, recursive = TRUE)
  dir.create(alt_dir, recursive = TRUE)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)

  writeLines("real fn_a() { return 1.0; }", file.path(model_dir, "local.stanfunctions"))
  writeLines("real fn_b() { return 2.0; }", file.path(sub_dir, "child.stanfunctions"))
  writeLines("real fn_c() { return 3.0; }", file.path(sib_dir, "util.stanfunctions"))
  writeLines("real fn_d() { return 4.0; }", file.path(top_dir, "leaf.stanfunctions"))
  writeLines("#include sub/child.stanfunctions\nreal fn_nest() { return fn_b() + 0.5; }",
             file.path(sib_dir, "nested_ok.stanfunctions"))
  # Relative to model_dir, NOT sib_dir (matching stanc3/CmdStan semantics).
  writeLines("#include ../nonexistent/x.stanfunctions\nreal fn_bad() { return 0.0; }",
             file.path(sib_dir, "nested_miss.stanfunctions"))
  # Override file for include_paths precedence check.
  writeLines("real fn_a() { return 10.0; }", file.path(alt_dir, "local.stanfunctions"))

  model_file <- file.path(model_dir, "model.stan")
  file.create(model_file)
  paths <- stanli:::resolve_include_paths("#include", file = model_file)

  cases <- list(
    list(name = "sibling bare",       path = "local.stanfunctions",                quote = "",   fn = "fn_a()",    ok = TRUE),
    list(name = "sibling quoted",     path = "local.stanfunctions",                quote = '"',  fn = "fn_a()",    ok = TRUE),
    list(name = "dot-slash bare",     path = "./local.stanfunctions",              quote = "",   fn = "fn_a()",    ok = TRUE),
    list(name = "dot-slash quoted",   path = "./local.stanfunctions",              quote = '"',  fn = "fn_a()",    ok = TRUE),
    list(name = "subdir bare",        path = "sub/child.stanfunctions",            quote = "",   fn = "fn_b()",    ok = TRUE),
    list(name = "parent sib bare",    path = "../shared/stan/util.stanfunctions",  quote = "",   fn = "fn_c()",    ok = TRUE),
    list(name = "parent sib quoted",  path = "../shared/stan/util.stanfunctions",  quote = '"',  fn = "fn_c()",    ok = TRUE),
    list(name = "grandparent bare",   path = "../../top_shared/leaf.stanfunctions", quote = "",  fn = "fn_d()",    ok = TRUE),
    list(name = "grandparent quoted", path = "../../top_shared/leaf.stanfunctions", quote = '"', fn = "fn_d()",    ok = TRUE),
    list(name = "nested via roots",   path = "../shared/stan/nested_ok.stanfunctions", quote = '"', fn = "fn_nest()", ok = TRUE),
    list(name = "nested miss",        path = "../shared/stan/nested_miss.stanfunctions", quote = '"', fn = "fn_bad()", ok = FALSE),
    list(name = "missing file",       path = "does_not_exist.stanfunctions",       quote = '"',  fn = "1.0",       ok = FALSE),
    list(name = "abs unix",           path = file.path(top_dir, "leaf.stanfunctions"), quote = '"', fn = "fn_d()", ok = FALSE),
    list(name = "abs etc",            path = "/etc/passwd",                        quote = '"',  fn = "1.0",       ok = FALSE),
    list(name = "win drive slash",    path = "C:/secret.stan",                     quote = '"',  fn = "1.0",       ok = FALSE),
    list(name = "win drive relative", path = "C:secret.stan",                      quote = '"',  fn = "1.0",       ok = FALSE),
    list(name = "unc slash",          path = "//server/share/secret.stan",         quote = '"',  fn = "1.0",       ok = FALSE),
    list(name = "unc backslash",      path = "\\\\server\\share\\secret.stan",     quote = '"',  fn = "1.0",       ok = FALSE)
  )

  installed_engines <- Filter(function(eng) requireNamespace(eng, quietly = TRUE),
                              stanli:::js_engines)
  has_native <- stanli_available()
  for (tc in cases) {
    inc_expr <- paste0(tc$quote, tc$path, tc$quote)
    code <- sprintf("functions {\n#include %s\n}\nparameters { real theta; }\nmodel { target += normal_lpdf(theta | %s, 1.0); }\n",
                    inc_expr, tc$fn)
    if (tc$ok) {
      expect_true(is.character(stanli:::lookup_include_file(tc$path, paths)), info = tc$name)
      mirs <- list()
      for (eng in installed_engines) {
        mir <- stanli:::mir_from_js(code, include_paths = paths, file = model_file,
                                    engine = eng, model_only = TRUE)
        expect_true(startsWith(mir, "STANLI6:"), info = paste(tc$name, eng))
        mirs[[eng]] <- mir
      }
      if (length(mirs) >= 2L)
        expect_identical(mirs[[1L]], mirs[[2L]], info = paste(tc$name, "engine parity"))
      if (has_native) {
        nm <- stanli_model(code = code, include_paths = paths, file = model_file, seed = 41L)
        jm <- stanli_model(mir = mirs[[1L]], seed = 41L)
        expect_identical(log_prob_grad(nm, 0.3), log_prob_grad(jm, 0.3),
                         info = paste(tc$name, "native parity"))
      }
    } else {
      if (!identical(tc$name, "nested miss"))
        expect_null(stanli:::lookup_include_file(tc$path, paths), info = tc$name)
      for (eng in installed_engines) {
        expect_error(
          stanli:::mir_from_js(code, include_paths = paths, file = model_file,
                               engine = eng, model_only = TRUE),
          "Could not find include file", fixed = TRUE,
          info = paste(tc$name, eng))
      }
      if (has_native) {
        expect_error(
          stanli_model(code = code, include_paths = paths, file = model_file, seed = 41L),
          "Could not find include file", fixed = TRUE,
          info = paste(tc$name, "native"))
      }
    }
  }

  # Explicit include_paths precedence: alt_dir overrides model_dir.
  prec_paths <- stanli:::resolve_include_paths("#include", include_paths = alt_dir,
                                               file = model_file)
  expect_match(stanli:::lookup_include_file("local.stanfunctions", prec_paths),
               "10.0", fixed = TRUE)
})

test_that("webR resolves nested include files in one pass via Module.FS", {
  skip_if_not_installed("V8")
  f <- include_fixture()
  outside <- tempfile("stanli includes outside ")
  dir.create(outside)
  sibling <- paste0(f$root, "_sibling")
  dir.create(sibling)
  on.exit(unlink(c(f$root, outside, sibling), recursive = TRUE), add = TRUE)
  writeLines("real secret() { return 99.0; }", file.path(outside, "secret.stan"))
  writeLines("real sib() { return 88.0; }", file.path(sibling, "sib.stan"))

  state <- stanli:::stanc_js_ctx
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)
  state$webr_loaded <- NULL

  # In-memory Emscripten Module.FS mock supporting lookupPath (canonicalizing
  # "."/".." and following symlinks), stat, isDir, readFile, and writeFile.
  # Emscripten always uses a POSIX virtual filesystem rooted at "/", so mount
  # the fixture tree at POSIX paths rather than host paths (which have drive
  # letters and backslashes on Windows).
  ctx <- V8::v8()
  vm_root <- "/webr_test/root"
  vm_outside <- "/webr_test/outside"
  vm_sibling <- "/webr_test/root_sibling"
  fs_files <- list()
  for (rel in c("helpers.stanfunctions", "nested/center.stanfunctions", "prior.stan")) {
    fs_files[[paste0(vm_root, "/", rel)]] <-
      stanli:::read_utf8_file(file.path(f$root, rel))
  }
  fs_files[[paste0(vm_outside, "/secret.stan")]] <-
    stanli:::read_utf8_file(file.path(outside, "secret.stan"))
  fs_files[[paste0(vm_sibling, "/sib.stan")]] <-
    stanli:::read_utf8_file(file.path(sibling, "sib.stan"))
  fs_dirs <- unique(c("/", "/webr_test", vm_root, paste0(vm_root, "/nested"),
                      vm_outside, vm_sibling))
  fs_links <- stats::setNames(
    list(paste0(vm_outside, "/secret.stan")),
    paste0(vm_root, "/escape_link.stan"))
  ctx$assign("__fs_files", fs_files)
  ctx$assign("__fs_dirs", fs_dirs)
  ctx$assign("__fs_links", fs_links)
  ctx$eval("
    globalThis.__compile_calls = 0;
    globalThis.__loaded_core = 0;
    globalThis.__fs_written = null;
    function __norm(p) {
      var parts = String(p).replace(/\\\\/g, '/').split('/'), out = [];
      for (var i = 0; i < parts.length; i++) {
        var seg = parts[i];
        if (!seg || seg === '.') continue;
        if (seg === '..') out.pop();
        else out.push(seg);
      }
      return '/' + out.join('/');
    }
    globalThis.Module = {FS: {
      isDir: function(mode) { return (mode & 0xF000) === 0x4000; },
      lookupPath: function(path, opts) {
        var p = __norm(path);
        var seen = 0;
        while (opts && opts.follow && Object.prototype.hasOwnProperty.call(__fs_links, p) && seen++ < 8)
          p = __norm(__fs_links[p]);
        if (__fs_dirs.indexOf(p) === -1 && !Object.prototype.hasOwnProperty.call(__fs_files, p))
          throw new Error('ENOENT: ' + p);
        return {path: p};
      },
      stat: function(path) {
        var p = __norm(path);
        if (__fs_dirs.indexOf(p) !== -1) return {mode: 0x41ED};
        if (Object.prototype.hasOwnProperty.call(__fs_files, p)) return {mode: 0x81A4};
        throw new Error('ENOENT: ' + p);
      },
      readFile: function(path) {
        var p = __norm(path);
        if (!Object.prototype.hasOwnProperty.call(__fs_files, p))
          throw new Error('ENOENT: ' + p);
        return __fs_files[p];
      },
      writeFile: function(path, value) {
        globalThis.__fs_written = {path: path, value: String(value)};
      }
    }};
  ")

  eval_js <- function(script) {
    if (!grepl("globalThis.__stanli_webr = o;", script, fixed = TRUE)) {
      # Loading stanc.js / js_webr_core, or reading result/warning scalars.
      if (grepl("function __stanli_webr_lookup", script, fixed = TRUE))
        ctx$eval("globalThis.__loaded_core += 1")
      return(ctx$eval(script))
    }
    # Count single-pass compilation calls and verify only the main src file
    # (zero include temp files) is read from R's temp directory.
    ctx$eval("globalThis.__compile_calls += 1")
    m <- regexec("Module\\.FS\\.readFile\\(([^,]+),", script)
    g <- regmatches(script, m)[[1L]]
    expect_length(g, 2L)
    src_path <- ctx$eval(g[[2L]])
    ctx$eval(sprintf("__fs_files[__norm(%s)] = %s;",
                     stanli:::js_string_literal(src_path),
                     jsonlite::toJSON(stanli:::read_utf8_file(src_path),
                                      auto_unbox = TRUE)))
    ctx$eval("globalThis.__fs_written = null")
    status <- ctx$eval(script)
    written <- ctx$get("__fs_written")
    if (!is.null(written))
      stanli:::write_utf8_file(written$path, written$value)
    status
  }

  # (a) Nested #include files load stanc.js + core once and compile in 1 pass.
  mir <- stanli:::mir_from_webr(eval_js, f$code, include_paths = vm_root)
  expect_identical(as.integer(ctx$eval("globalThis.__loaded_core")), 1L)
  expect_identical(as.integer(ctx$eval("globalThis.__compile_calls")), 1L)
  expect_identical(mir, stanli:::mir_from_js(f$code, include_paths = f$root))

  # (b) Second compile reuses installed stanc.js + js_webr_core.
  mir2 <- stanli:::mir_from_webr(eval_js, f$code, include_paths = vm_root)
  expect_identical(as.integer(ctx$eval("globalThis.__loaded_core")), 1L)
  expect_identical(as.integer(ctx$eval("globalThis.__compile_calls")), 2L)
  expect_identical(mir2, mir)

  # (c) Missing include, .. traversal, sibling-prefix escape, symlink escape,
  # and absolute paths are all rejected by Module.FS syncLookup and reported.
  rel_escape <- "../outside/secret.stan"
  sib_escape <- "../root_sibling/sib.stan"
  abs_escape <- paste0(vm_outside, "/secret.stan")
  for (bad in c("absent.stan", rel_escape, sib_escape, "escape_link.stan",
                abs_escape, "C:/secret.stan", "\\\\server\\share\\secret.stan")) {
    expect_error(
      stanli:::mir_from_webr(eval_js, sprintf('#include "%s"\nmodel {}', bad),
                             include_paths = vm_root),
      "Could not find include file", fixed = TRUE, info = bad)
  }

  # (d) Stack-overflow recovery drops webr_loaded and reloads both stanc.js
  # and js_webr_core on the next compile.
  ctx$eval("globalThis.__orig_compile = globalThis.stanli_compile;
            globalThis.stanli_compile = function() { throw '248,Stack_overflow,-9'; };")
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "ran out of stack space", fixed = TRUE)
  expect_null(state$webr_loaded)
  ctx$eval("globalThis.stanli_compile = globalThis.__orig_compile;")
  mir3 <- stanli:::mir_from_webr(eval_js, f$code, include_paths = vm_root)
  expect_identical(as.integer(ctx$eval("globalThis.__loaded_core")), 2L)
  expect_identical(mir3, mir)
})

test_that("CmdStanR-style sampling forwards include paths", {
  skip_without_runtime()
  f <- include_fixture()
  on.exit(unlink(f$root, recursive = TRUE), add = TRUE)
  opts <- list(seed = 7, chains = 1, iter_warmup = 20, iter_sampling = 21,
               init_radius = 0, refresh = 0)
  got <- do.call(stanli:::sample_cstan, c(list(f$code, include_paths = f$root), opts))
  model <- cstan_model(f$code, include_paths = f$root)
  want <- do.call(stanli:::sample_cstan, c(list(f$expanded), opts))
  expect_identical(got$draws(), want$draws())
  expect_identical(do.call(model$sample, opts)$draws(), want$draws())
})
