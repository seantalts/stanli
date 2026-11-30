# The JavaScript path works without a runtime: the stanli compiler built to
# JavaScript and run through V8 or QuickJSR. Keep one compiler test
# independent of runtime availability so every package-checking host
# exercises source compilation.

portable_payload <- function(mir) {
  expect_true(startsWith(mir, "STANLI5:"))
  jsonlite::base64_dec(substring(mir, 9L))
}

# What a fake stanli-compile writes for --messages-json.
write_messages <- function(args, warnings = character()) {
  path <- args[[which(args == "--messages-json") + 1L]]
  path <- sub("^[\"'](.*)[\"']$", "\\1", path)
  writeLines(jsonlite::toJSON(list(warnings = I(warnings)),
                              auto_unbox = TRUE),
             path, useBytes = TRUE)
}

raw_contains <- function(haystack, needle) {
  if (is.character(needle)) needle <- charToRaw(enc2utf8(needle))
  if (length(needle) == 0L) return(TRUE)
  if (length(haystack) < length(needle)) return(FALSE)
  any(vapply(seq_len(length(haystack) - length(needle) + 1L), function(i) {
    identical(haystack[i:(i + length(needle) - 1L)], needle)
  }, logical(1)))
}

test_that("the bundled JavaScript compiler produces MIR", {
  skip_without_js_compiler()

  mir <- stanli:::mir_from_js("
    data { int<lower=0> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    model { y ~ normal(mu, sigma); }")

  expect_type(mir, "character")
  payload <- portable_payload(mir)
  # Decode the envelope before looking for the model's own symbols. This
  # rejects a valid-looking prefix around an empty or unrelated document.
  expect_gt(length(payload), 100L)
  expect_true(raw_contains(payload, "mu"))
  expect_true(raw_contains(payload, "sigma"))
  expect_true(raw_contains(payload, "normal"))
})

test_that("the bundled JavaScript compiler applies O1", {
  skip_without_js_compiler()

  mir <- stanli:::mir_from_js("
    parameters { real theta; }
    model {
      if (1) theta ~ normal(0, 1);
      else theta ~ student_t(3, 0, 1);
    }")

  # O1 removes the dead branch while preserving the live source arithmetic.
  payload <- portable_payload(mir)
  expect_true(raw_contains(payload, "normal_lpdf"))
  expect_false(raw_contains(payload, "student_t_lpdf"))
})

test_that("the bundled JavaScript compiler names the model file and reports warnings", {
  skip_without_js_compiler()

  err <- tryCatch(
    stanli:::mir_from_js("parameters { real mu } model { }",
                         file = "models/broken.stan"),
    error = conditionMessage)
  expect_match(err, "models/broken.stan", fixed = TRUE)
  expect_no_match(err, "'string'", fixed = TRUE)

  expect_warning(stanli:::mir_from_js("", file = "models/empty.stan"),
                 "Empty model", fixed = TRUE)
  expect_warning(stanli:::mir_from_js(""), "Empty model", fixed = TRUE)
})

test_that("the bundled JavaScript compiler reads @latent and warns on other annotations", {
  skip_without_js_compiler()

  latent <- "parameters { @latent vector[3] a; real mu; }
             model { a ~ normal(mu, 1); }"
  expect_no_warning(stanli:::mir_from_js(latent))
  unknown <- sub("real mu;", "@foo real mu;", latent, fixed = TRUE)
  expect_warning(stanli:::mir_from_js(unknown),
                 "Unknown annotation '@foo'", fixed = TRUE)
})

test_that("each JavaScript engine calls stanli_compile and reports its messages", {
  skip_if_not_installed("jsonlite")
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")

  for (engine in engines) {
    js <- bare_js_context(engine)
    js$eval("globalThis.__stanli_calls = {
      portable: 0, arguments: 0, name: null, source: null
    };
    globalThis.stanli_compile = function(name, source) {
      globalThis.__stanli_calls.portable += 1;
      globalThis.__stanli_calls.arguments = arguments.length;
      globalThis.__stanli_calls.name = name;
      globalThis.__stanli_calls.source = source;
      return {result: 'STANLI5:ZmFrZQ==', warnings: ['warning with θ']};
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    calls <- function() jsonlite::fromJSON(
      js$eval("JSON.stringify(globalThis.__stanli_calls)"))

    source <- enc2utf8("transformed data { print(\"π ☃ θ\"); } model {}")
    expect_warning(
      mir <- stanli:::mir_from_js(source, enc2utf8("portable_π"), engine = engine),
      "warning with θ", fixed = TRUE)
    expect_identical(mir, "STANLI5:ZmFrZQ==")
    expect_identical(calls()$portable, 1L)
    expect_identical(calls()$arguments, 3L)
    expect_identical(calls()$name, enc2utf8("portable_π"))
    expect_identical(calls()$source, source)

    js$eval("globalThis.stanli_compile = function(name, source, includes, file) {
      globalThis.__stanli_calls.arguments = arguments.length;
      globalThis.__stanli_calls.file = file;
      return {result: 'STANLI5:ZmFrZQ==', warnings: []};
    }; 0")
    expect_no_warning(
      stanli:::mir_from_js(source, file = "models/θ.stan", engine = engine))
    expect_identical(calls()$arguments, 4L)
    expect_identical(calls()$file, "models/θ.stan")

    js$eval("globalThis.stanli_compile = function() {
      globalThis.__stanli_calls.portable += 1;
      return {errors: ['portable failure'], warnings: []};
    }; 0")
    expect_error(stanli:::mir_from_js("bad model", engine = engine),
                 "stanli_compile: portable failure", fixed = TRUE)
    expect_identical(calls()$portable, 2L)

    js$eval("globalThis.stanli_compile = {}; 0")
    expect_error(stanli:::mir_from_js("model {}", engine = engine),
                 "stanli_compile: export is not a function", fixed = TRUE)

    js$eval("delete globalThis.stanli_compile;
    globalThis.stanc = function() { return {result: '(legacy MIR)'}; }; 0")
    expect_error(stanli:::mir_from_js("model {}", engine = engine),
                 "no stanli_compile() export", fixed = TRUE)
    restore()
  }
})

test_that("V8 is tried first, then QuickJSR, and neither is an error", {
  has <- function(...) function(pkg) pkg %in% c(...)
  expect_identical(stanli:::default_js_engine(has("V8", "QuickJSR")), "V8")
  expect_identical(stanli:::default_js_engine(has("QuickJSR")), "QuickJSR")
  err <- tryCatch(stanli:::default_js_engine(has()), error = conditionMessage)
  expect_match(err, "V8", fixed = TRUE)
  expect_match(err, "QuickJSR", fixed = TRUE)
})

test_that("V8 and QuickJSR give the same MIR, warnings and errors", {
  skip_if_not_installed("V8")
  skip_if_not_installed("QuickJSR")
  skip_without_js_compiler()

  root <- tempfile("stanli-engines-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  writeLines("real twice(real x) { return 2 * x; }",
             file.path(root, "twice.stanfunctions"))
  regression <- "
    data { int<lower=0> N; vector[N] x; vector[N] y; }
    parameters { real a; real b; real<lower=0> sigma; }
    model { y ~ normal(a + b * x, sigma); }"
  cases <- list(
    valid = list(code = regression),
    fast = list(code = regression, fast_math = TRUE),
    warning = list(code = "parameters { @foo real mu; } model { mu ~ normal(0, 1); }"),
    include = list(code = paste0("functions {\n#include twice.stanfunctions\n}\n",
                                 "parameters { real mu; }\n",
                                 "model { mu ~ normal(twice(1), 1); }\n"),
                   include_paths = root),
    named = list(code = "", file = "models/empty π.stan"),
    invalid = list(code = "parameters { real mu; } model { mu ~ normal(y, 1); }"),
    syntax = list(code = "parameters { real mu } model { }", file = "models/broken.stan"))

  run <- function(case, engine) {
    warnings <- character()
    value <- withCallingHandlers(
      tryCatch(do.call(stanli:::mir_from_js, c(case, engine = engine)),
               error = function(e) structure(conditionMessage(e), class = "failed")),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      })
    list(value = value, warnings = warnings)
  }
  for (label in names(cases)) {
    v8 <- run(cases[[label]], "V8")
    qjs <- run(cases[[label]], "QuickJSR")
    expect_identical(qjs, v8, label = paste("QuickJSR", label))
  }
  expect_true(startsWith(run(cases$valid, "QuickJSR")$value, "STANLI5:"))
  expect_false(identical(run(cases$valid, "QuickJSR")$value,
                         run(cases$fast, "QuickJSR")$value))
  expect_match(run(cases$warning, "QuickJSR")$warnings, "Unknown annotation")
  expect_s3_class(run(cases$invalid, "QuickJSR")$value, "failed")
  expect_match(run(cases$syntax, "QuickJSR")$value, "models/broken.stan", fixed = TRUE)
})

test_that("the native compiler reports messages from its JSON file", {
  seen <- NULL
  run_stanc <- function(compiler, args, stdout, stderr) {
    seen <<- list(compiler = compiler, args = args,
                  stdout = stdout, stderr = stderr,
                  work = dirname(stdout))
    source <- file.path(dirname(stdout), "model.stan")
    source_bytes <- readBin(source, "raw", n = file.info(source)$size)
    expect_identical(source_bytes,
                     charToRaw(enc2utf8("model { // θ\r\n}\r\n")))
    con <- file(stdout, open = "wb")
    writeChar("STANLI5:dGhldGEgzrg=", con,
              eos = NULL, useBytes = TRUE)
    close(con)
    writeLines("text for people on stderr", stderr, useBytes = TRUE)
    write_messages(args, "a successful frontend warning θ")
    0L
  }

  expect_warning(
    mir <- stanli:::mir_from_binary(
      "fake-stanli-compile", "model { // θ\r\n}\r\n",
      run_stanc = run_stanc),
    "a successful frontend warning θ", fixed = TRUE)
  expect_identical(mir, "STANLI5:dGhldGEgzrg=")
  expect_identical(seen$compiler, "fake-stanli-compile")
  expect_length(seen$args, 3)
  expect_identical(seen$args[[1]], "--messages-json")
  expect_false(dir.exists(seen$work))

  expect_warning(
    stanli:::mir_from_binary("fake-stanli-compile", "model { // θ\r\n}\r\n",
                             run_stanc = run_stanc, file = "dir/m.stan"),
    "a successful frontend warning θ", fixed = TRUE)
  expect_identical(seen$args[1:2], c("--filename", shQuote("dir/m.stan")))
})

test_that("UTF-8 Stan files survive locale-independent compiler staging", {
  source_file <- tempfile(fileext = ".stan")
  on.exit(unlink(source_file), add = TRUE)
  source_text <- enc2utf8("transformed data { print(\"\u03b8\"); }\nmodel {}\n")
  writeBin(charToRaw(source_text), source_file)

  old_locale <- Sys.getlocale("LC_CTYPE")
  on.exit(suppressWarnings(Sys.setlocale("LC_CTYPE", old_locale)), add = TRUE)
  expect_true(nzchar(suppressWarnings(Sys.setlocale("LC_CTYPE", "C"))))

  code <- stanli:::read_utf8_file(source_file)
  expected <- charToRaw(source_text)
  expect_identical(charToRaw(code), expected)

  run_stanc <- function(compiler, args, stdout, stderr) {
    staged <- file.path(dirname(stdout), "model.stan")
    expect_identical(readBin(staged, "raw", n = file.info(staged)$size),
                     expected)
    writeChar("STANLI5:ZmFrZQ==", stdout, eos = NULL,
              useBytes = TRUE)
    file.create(stderr)
    write_messages(args)
    0L
  }
  expect_identical(
    stanli:::mir_from_binary("fake-stanli-compile", code,
                              run_stanc = run_stanc),
    "STANLI5:ZmFrZQ==")
})

test_that("a failing compiler is not hidden by partial output", {
  run_stanc <- function(compiler, args, stdout, stderr) {
    writeLines("partial portable output", stdout)
    writeLines("source-bearing syntax error", stderr)
    1L
  }

  expect_error(
    stanli:::mir_from_binary("fake-stanli-compile", "bad model",
                              run_stanc = run_stanc),
    "source-bearing syntax error")
})

test_that("a compiler that never starts names its path, status and warning", {
  compiler <- file.path("C:", "stanli", "lib", "stanli-compile.exe")
  run_stanc <- function(compiler, args, stdout, stderr) {
    warning("running command 'x' had status 127")
    127L
  }

  expect_no_warning(
    err <- expect_error(
      stanli:::mir_from_binary(compiler, "model {}", run_stanc = run_stanc)))
  msg <- conditionMessage(err)
  expect_match(msg, compiler, fixed = TRUE)
  expect_match(msg, "status 127", fixed = TRUE)
  expect_match(msg, "running command 'x' had status 127", fixed = TRUE)
  expect_match(msg, "R could not run the program", fixed = TRUE)
  expect_match(msg, "stanli::stanli_install(overwrite = TRUE)", fixed = TRUE)
  expect_match(msg, "antivirus", fixed = TRUE)
  expect_no_match(msg, "produced no MIR", fixed = TRUE)
})

test_that("a compiler that exits cleanly with no output names its path", {
  run_stanc <- function(compiler, args, stdout, stderr) {
    file.create(stdout, stderr)
    0L
  }

  err <- expect_error(
    stanli:::mir_from_binary("/opt/stanli/stanli-compile", "model {}",
                             run_stanc = run_stanc))
  msg <- conditionMessage(err)
  expect_match(msg, "/opt/stanli/stanli-compile", fixed = TRUE)
  expect_match(msg, "status 0", fixed = TRUE)
  expect_match(msg, "stanli::stanli_install(overwrite = TRUE)", fixed = TRUE)
  expect_no_match(msg, "R could not run the program", fixed = TRUE)
})

test_that("compiler diagnostics on stderr are reported unchanged", {
  run_stanc <- function(compiler, args, stdout, stderr) {
    warning("running command 'x' had status 1")
    writeLines("Syntax error in 'model.stan', line 1", stderr)
    1L
  }

  expect_no_warning(
    err <- expect_error(
      stanli:::mir_from_binary("fake-stanli-compile", "bad model",
                               run_stanc = run_stanc)))
  expect_identical(conditionMessage(err),
                   "stanc failed:\nSyntax error in 'model.stan', line 1\n")
})

test_that("Windows line endings in compiler diagnostics become newlines", {
  run_stanc <- function(compiler, args, stdout, stderr) {
    writeBin(charToRaw("Syntax error in 'model.stan', line 1\r\n"), stderr)
    1L
  }

  err <- expect_error(
    stanli:::mir_from_binary("fake-stanli-compile", "bad model",
                             run_stanc = run_stanc))
  expect_identical(conditionMessage(err),
                   "stanc failed:\nSyntax error in 'model.stan', line 1\n")
})

test_that("a warning from a successful compiler run is not shown", {
  run_stanc <- function(compiler, args, stdout, stderr) {
    warning("unrelated system2 warning")
    writeChar("STANLI5:ZmFrZQ==", stdout, eos = NULL, useBytes = TRUE)
    file.create(stderr)
    write_messages(args)
    0L
  }

  expect_no_warning(
    stanli:::mir_from_binary("fake-stanli-compile", "model {}",
                             run_stanc = run_stanc))
})

test_that("native discovery finds stanli-compile beside the runtime only", {
  work <- tempfile("stanli-compiler-discovery-")
  dir.create(work)
  on.exit(unlink(work, recursive = TRUE), add = TRUE)
  runtime <- file.path(work, "stanli.dll")
  portable <- file.path(work, "stanli-compile.exe")
  file.create(runtime, portable, file.path(work, "stanc.exe"))

  found <- stanli:::find_native_compiler("Windows", runtime)
  expect_identical(normalizePath(found, winslash = "/", mustWork = TRUE),
                   normalizePath(portable, winslash = "/", mustWork = TRUE))

  # A stock stanc beside the runtime is not a compiler stanli uses.
  unlink(portable)
  expect_null(stanli:::find_native_compiler("Windows", runtime))

  file.create(portable)
  expect_null(stanli:::find_native_compiler("Emscripten", runtime))
})

test_that("the webR helper calls stanli_compile and reports its messages", {
  skip_if_not_installed("V8")
  skip_if_not_installed("jsonlite")

  state <- stanli:::stanc_js_ctx
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)
  state$webr_loaded <- TRUE

  ctx <- V8::v8()
  literal_value <- enc2utf8("C:\\Users\\runner\\file_'π\n")
  expect_identical(
    ctx$eval(stanli:::js_string_literal(literal_value)), literal_value)
  ctx$eval("globalThis.__stanli_source = '';
  globalThis.__stanli_written = null;
  globalThis.__stanli_calls = {
    portable: 0, arguments: 0, name: null, source: null, warnings: 0
  };
  globalThis.Module = {FS: {
    readFile: function() { return globalThis.__stanli_source; },
    writeFile: function(path, value) {
      globalThis.__stanli_written = {path: path, value: String(value)};
    }
  }};
  globalThis.stanli_compile = function(name, source) {
    globalThis.__stanli_calls.portable += 1;
    globalThis.__stanli_calls.arguments = arguments.length;
    globalThis.__stanli_calls.name = name;
    globalThis.__stanli_calls.source = source;
    var r = {result: 'STANLI5:ZmFrZQ==', warnings: ['warning with ☃']};
    globalThis.__stanli_calls.warnings = r.warnings.length;
    return r;
  };")

  eval_js <- function(script) {
    match <- regexec("Module\\.FS\\.readFile\\(([^,]+),", script)
    groups <- regmatches(script, match)[[1]]
    if (!length(groups)) return(ctx$eval(script))
    expect_length(groups, 2)
    source_path <- ctx$eval(groups[[2]])
    ctx$assign("__stanli_source",
               stanli:::read_compiler_output(source_path))
    status <- ctx$eval(script)
    payload <- ctx$eval(
      "globalThis.__stanli_written
        ? JSON.stringify(globalThis.__stanli_written) : ''")
    if (nzchar(payload)) {
      written <- jsonlite::fromJSON(payload, simplifyVector = TRUE)
      stanli:::write_utf8_file(written$path, written$value)
      ctx$eval("globalThis.__stanli_written = null")
    }
    status
  }

  source <- enc2utf8("model { // π ☃ θ\n}")
  model_name <- enc2utf8("webr_'π\\name")
  expect_warning(
    mir <- stanli:::mir_from_webr(eval_js, source, model_name),
    "warning with ☃", fixed = TRUE)
  expect_identical(mir, "STANLI5:ZmFrZQ==")
  calls <- jsonlite::fromJSON(
    ctx$eval("JSON.stringify(globalThis.__stanli_calls)"))
  expect_identical(calls$portable, 1L)
  expect_identical(calls$arguments, 3L)
  expect_identical(calls$name, model_name)
  expect_identical(calls$source, source)
  expect_identical(calls$warnings, 1L)

  ctx$eval("globalThis.stanli_compile = function(name, source, includes, file) {
    globalThis.__stanli_calls.portable += 1;
    globalThis.__stanli_calls.arguments = arguments.length;
    globalThis.__stanli_calls.file = file;
    return {result: 'STANLI5:ZmFrZQ==', warnings: []};
  };")
  expect_no_warning(
    stanli:::mir_from_webr(eval_js, "model {}", file = "models/θ.stan"))
  calls <- jsonlite::fromJSON(
    ctx$eval("JSON.stringify(globalThis.__stanli_calls)"))
  expect_identical(calls$arguments, 4L)
  expect_identical(calls$file, "models/θ.stan")

  ctx$eval("globalThis.stanli_compile = function() {
    globalThis.__stanli_calls.portable += 1;
    return {errors: ['portable failure'], warnings: []};
  };")
  expect_error(stanli:::mir_from_webr(eval_js, "bad model"),
               "stanli_compile: portable failure", fixed = TRUE)
  calls <- jsonlite::fromJSON(
    ctx$eval("JSON.stringify(globalThis.__stanli_calls)"))
  expect_identical(calls$portable, 3L)

  ctx$eval("globalThis.stanli_compile = {};")
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "stanli_compile: export is not a function", fixed = TRUE)

  ctx$eval("delete globalThis.stanli_compile;
  globalThis.stanc = function() { return {result: '(legacy MIR)'}; };")
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "no stanli_compile() export", fixed = TRUE)
})

test_that("a model that does not typecheck is an error, not empty MIR", {
  skip_without_js_compiler()

  # `y` is undeclared. The portable compiler reports this through `errors`
  # rather than a thrown exception, so the wrapper has to look for it: without
  # that check a broken model reaches the lowering pass as NULL.
  expect_error(
    stanli:::mir_from_js("parameters { real mu; } model { mu ~ normal(y, 1); }"),
    "stanli_compile", fixed = TRUE)
})

test_that("runtime asset names match the five published targets", {
  # r/R/install.R and the release workflow build these names independently.
  # Check the supported targets directly: R CMD check may itself run on an
  # unsupported host, such as Windows arm64.
  published <- c("stanli-runtime-darwin-arm64.tar.gz",
                 "stanli-runtime-darwin-x86_64.tar.gz",
                 "stanli-runtime-linux-x86_64.tar.gz",
                 "stanli-runtime-linux-arm64.tar.gz",
                 "stanli-runtime-windows-x86_64.tar.gz")
  os <- c("darwin", "darwin", "linux", "linux", "windows")
  arch <- c("arm64", "x86_64", "x86_64", "arm64", "x86_64")
  actual <- mapply(stanli:::runtime_asset, os, arch, USE.NAMES = FALSE)

  expect_equal(actual, published)
})

test_that("fast_math selects the fast producer in every compile path", {
  skip_if_not_installed("jsonlite")

  seen <- NULL
  run_stanc <- function(compiler, args, stdout, stderr) {
    seen <<- args
    con <- file(stdout, open = "wb")
    writeChar("STANLI5:ZmFrZQ==", con, eos = NULL, useBytes = TRUE)
    close(con)
    write_messages(args)
    0L
  }
  stanli:::mir_from_binary("fake", "model {}", run_stanc = run_stanc)
  expect_length(seen, 3)
  stanli:::mir_from_binary("fake", "model {}", run_stanc = run_stanc,
                           fast_math = TRUE)
  expect_identical(seen[[1]], "--fast-math")
  expect_length(seen, 4)

  for (engine in installed_js_engines()) {
    js <- bare_js_context(engine)
    js$eval("globalThis.__calls = [];
    globalThis.stanli_compile = function() {
      globalThis.__calls.push('plain'); return {result: 'STANLI5:cGxhaW4='};
    };
    globalThis.stanli_compile_fast = function() {
      globalThis.__calls.push('fast'); return {result: 'STANLI5:ZmFzdA=='};
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    expect_identical(stanli:::mir_from_js("model {}", engine = engine),
                     "STANLI5:cGxhaW4=")
    expect_identical(stanli:::mir_from_js("model {}", fast_math = TRUE,
                                          engine = engine),
                     "STANLI5:ZmFzdA==")
    expect_identical(jsonlite::fromJSON(js$eval("JSON.stringify(__calls)")),
                     c("plain", "fast"))

    js$eval("delete globalThis.stanli_compile_fast; 0")
    expect_error(stanli:::mir_from_js("model {}", fast_math = TRUE,
                                      engine = engine), "fast_math")
    restore()
  }
})

test_that("the bundled JavaScript compiler fuses multiply-adds only in fast mode", {
  skip_without_js_compiler()

  code <- "
    data { int<lower=0> N; vector[N] x; vector[N] y; }
    parameters { real a; real b; real<lower=0> sigma; }
    model { y ~ normal(a + b * x, sigma); }"
  plain <- stanli:::mir_from_js(code)
  fast <- stanli:::mir_from_js(code, fast_math = TRUE)
  expect_false(identical(plain, fast))
  expect_true(raw_contains(portable_payload(fast), "fma"))
  expect_false(raw_contains(portable_payload(plain), "fma"))
  expect_identical(stanli:::stanc_mir(code, fast_math = FALSE), plain)
})
