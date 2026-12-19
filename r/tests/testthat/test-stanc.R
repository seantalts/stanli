# The JavaScript path works without a runtime: the stanli compiler built to
# JavaScript and run through V8 or QuickJSR. Keep one compiler test
# independent of runtime availability so every package-checking host
# exercises source compilation.

portable_payload <- function(mir) {
  expect_true(startsWith(mir, "STANLI6:"))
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
  expect_true(startsWith(run(cases$valid, "QuickJSR")$value, "STANLI6:"))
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

  # A global export is found without reading CommonJS module.exports.
  ctx$eval("Object.defineProperty(globalThis, 'module', {configurable: true,
    get: function() { throw new Error('module.exports was read'); }});")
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
  ctx$eval("delete globalThis.module;")

  ctx$eval("globalThis.__stanli_write = Module.FS.writeFile;
  Module.FS.writeFile = function() { throw new Error('disk full'); };")
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "stanli_compile: could not write the MIR: Error: disk full",
               fixed = TRUE)
  expect_identical(ctx$eval("String(globalThis.__stanli_webr.ok)"), "false")
  ctx$eval("Module.FS.writeFile = globalThis.__stanli_write;")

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
  expect_identical(calls$portable, 4L)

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

# A model whose else-if chain has n branches. Every compiler pass walks the
# chain, so deep chains test how the JavaScript compiler handles its stack.
else_if_chain <- function(n) {
  i <- seq_len(n)
  paste0("data { int k; } parameters { real mu; } model {\n",
         paste0(ifelse(i == 1L, "if", "else if"), " (k == ", i,
                ") mu ~ normal(", i, ", 1);", collapse = "\n"),
         "\n}\n")
}

test_that("QuickJS gets a finite stack limit inside R's C stack", {
  size <- stanli:::quickjs_stack_size
  reserve <- stanli:::quickjs_stack_reserve
  expect_null(size(c(size = NA, current = NA, direction = 1, eval_depth = 1)))
  expect_equal(size(c(size = 8e6, current = 1e6)), 7e6 - reserve)
  # Less than twice the reserve free: half of what is left.
  expect_equal(size(c(size = 2e6, current = 1e6)), 5e5)
  # Never 0, which QuickJS takes as no limit at all.
  expect_equal(size(c(size = 1e6, current = 1e6)), 1)
  expect_equal(size(c(size = 1e11, current = 0)), .Machine$integer.max)
  if (!is.null(size())) expect_gt(size(), 0)
})

test_that("a QuickJS compiler called from past its stack limit is rebuilt", {
  past <- stanli:::quickjs_past_limit
  expect_false(past(NULL, c(size = 8e6, current = 7e6)))
  expect_false(past(2e6, c(size = 8e6, current = 1e6)))
  expect_true(past(2e6, c(size = 8e6, current = 3e6)))
  expect_false(past(2e6, c(size = NA, current = NA)))

  state <- stanli:::stanc_js_ctx
  old <- state$compilers
  on.exit(state$compilers <- old, add = TRUE)
  kept <- structure(function(request) "kept", stack_end = Inf)
  state$compilers <- list(QuickJSR = kept)
  expect_identical(stanli:::js_compiler("QuickJSR"), kept)

  skip_if_not_installed("QuickJSR")
  skip_without_js_compiler()
  # Without R's stack size and position there is no limit to check against.
  skip_if(is.null(stanli:::quickjs_stack_size()),
          "R does not report its C stack size here")
  stale <- structure(function(request) "stale", stack_end = -1)
  state$compilers <- list(QuickJSR = stale)
  rebuilt <- stanli:::js_compiler("QuickJSR")
  expect_false(identical(rebuilt, stale))
  expect_gt(attr(rebuilt, "stack_end"), 0)
  expect_identical(state$compilers$QuickJSR, rebuilt)
  expect_type(stanli:::mir_from_js("model {}", engine = "QuickJSR"), "character")
})

test_that("a JavaScript stack overflow is recognized in each form that reaches R", {
  overflow <- stanli:::is_js_stack_overflow
  expect_true(overflow(paste0("stanli_compile: 0,Internal compiler error:\n",
                              "Stack overflow\n\n\nThis should never happen.")))
  expect_true(overflow("stanli_compile: 248,Stack_overflow,-9"))
  expect_true(overflow("stanli_compile: RangeError: Maximum call stack size exceeded"))
  expect_true(overflow("stanli_compile: InternalError: too much recursion"))
  expect_true(overflow("stanli_compile: InternalError: stack overflow"))
  expect_true(overflow("InternalError: stack overflow"))
  expect_true(overflow(paste0("JavaScript Exception: \nInternalError: ",
                              "stack overflow\n    at f (<input>:1:25)\n")))
  expect_false(overflow(paste0("stanli_compile: 0,Semantic error: ",
                               "Identifier 'Stack_overflow' not in scope.")))
  # Errors that quote the model can contain the same words.
  expect_false(overflow(paste0(
    "stanli_compile: 0,Syntax error in 'string', line 1, column 0:\n",
    "1: print(\"Internal compiler error: Stack overflow\");")))
  expect_false(overflow(paste0(
    "stanli_compile: 0,Semantic error in 'string', line 1:\n",
    "1: reject(\"RangeError: Maximum call stack size exceeded\", 248,",
    "Stack_overflow,-9);")))
})

test_that("an error from the JavaScript engine itself drops the context", {
  state <- stanli:::stanc_js_ctx
  old <- state$compilers
  on.exit(state$compilers <- old, add = TRUE)
  state$compilers <- list(fake = function(request)
    stop("InternalError: stack overflow"))
  err <- tryCatch(stanli:::mir_from_js("model {}", engine = "fake"),
                  error = conditionMessage)
  expect_match(err, "ran out of stack space", fixed = TRUE)
  expect_null(state$compilers[["fake"]])

  # QuickJSR's own error when JavaScript overflows outside the wrapper. The
  # limit has to leave room for the R frames between here and the call: on
  # Linux they take about 80 KB, and QuickJSR 1.11 crashes R when a call
  # starts past the limit.
  if (requireNamespace("QuickJSR", quietly = TRUE)) {
    ctx <- QuickJSR::JSContext$new(stack_size = 1024 * 1024)
    ctx$source(code = "function deep(n) { return n ? deep(n - 1) + 1 : 0; }")
    state$compilers <- list(fake = function(request) ctx$call("deep", 1e6))
    err <- tryCatch(stanli:::mir_from_js("model {}", engine = "fake"),
                    error = conditionMessage)
    expect_match(err, "ran out of stack space", fixed = TRUE)
    expect_null(state$compilers[["fake"]])
  }

  state$compilers <- list(fake = function(request) stop("engine failure"))
  expect_error(stanli:::mir_from_js("model {}", engine = "fake"),
               "engine failure", fixed = TRUE)
  expect_null(state$compilers[["fake"]])
})

test_that("a stack overflow under webR is an R error and reloads the compiler", {
  state <- stanli:::stanc_js_ctx
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)

  ice <- paste0("stanli_compile: 0,Internal compiler error:\n",
                "Stack overflow\n")
  state$webr_loaded <- TRUE
  eval_js <- function(script)
    if (grepl("__stanli_webr.error", script, fixed = TRUE)) ice else TRUE
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "ran out of stack space", fixed = TRUE)
  expect_null(state$webr_loaded)

  state$webr_loaded <- TRUE
  eval_js <- function(script) stop("RangeError: Maximum call stack size exceeded")
  expect_error(stanli:::mir_from_webr(eval_js, "model {}"),
               "ran out of stack space", fixed = TRUE)
  expect_null(state$webr_loaded)
})

test_that("a stack overflow in QuickJS is an R error and drops the context", {
  skip_if_not_installed("QuickJSR")
  skip_without_js_compiler()

  # Loading the compiler needs about 120 KB of this, and the chain about
  # 3.4 MB (on arm64 macOS).
  ctx <- QuickJSR::JSContext$new(stack_size = 512 * 1024)
  ctx$source(stanli:::stanc_js_path())
  restore <- use_js_compiler("QuickJSR", ctx)
  on.exit(restore(), add = TRUE)
  err <- tryCatch(stanli:::mir_from_js(else_if_chain(1000), engine = "QuickJSR"),
                  error = conditionMessage)
  expect_match(err, "ran out of stack space", fixed = TRUE)
  expect_match(err, "else-if", fixed = TRUE)
  # The next compilation starts from a fresh context.
  expect_null(stanli:::stanc_js_ctx$compilers[["QuickJSR"]])
})

test_that("QuickJS compiles a long else-if chain and stops a deeper one without a crash", {
  skip_if_not_installed("QuickJSR")
  skip_if_not_installed("callr")
  skip_if_no_subprocess()
  skip_without_js_compiler()

  # In a separate R process, so that a crash fails this test rather than
  # ending the test run. The compiler's own stack limit there is set from
  # that process's C stack, as in a user's session, and the chain lengths
  # are set from that limit: each branch needs about 3.4 KB of stack (on
  # arm64 macOS), so "ok" stays far below the limit on any platform and
  # "deep" needs several times more than the limit.
  result <- callr::r(function(chain) {
    limit <- stanli:::quickjs_stack_size()
    if (is.null(limit) || limit > 128 * 2^20) return(list(limit = limit))
    compile <- function(n) tryCatch({
      stanli:::mir_from_js(chain(n), engine = "QuickJSR")
      "compiled"
    }, error = conditionMessage)
    list(limit = limit,
         ok = compile(200L),
         deep = compile(as.integer(ceiling(4 * limit / 3000))),
         after = compile(2L))
  }, args = list(chain = `environment<-`(else_if_chain, baseenv())),
  libpath = .libPaths())

  if (is.null(result$ok))
    skip(paste("the C stack size in a child R process is",
               if (is.null(result$limit)) "unknown" else "very large"))
  expect_identical(result$ok, "compiled")
  expect_match(result$deep, "ran out of stack space", fixed = TRUE)
  expect_identical(result$after, "compiled")
})

test_that("model_only reaches the native compiler as --model-only", {
  seen <- NULL
  run_stanc <- function(compiler, args, stdout, stderr) {
    seen <<- args
    writeLines("STANLI5:ZmFrZQ==", stdout)
    write_messages(args)
    0L
  }
  stanli:::mir_from_binary("fake-stanli-compile", "model {}",
                           run_stanc = run_stanc, model_only = TRUE)
  expect_identical(seen[[1]], "--model-only")
  stanli:::mir_from_binary("fake-stanli-compile", "model {}",
                           run_stanc = run_stanc)
  expect_false("--model-only" %in% seen)
})

test_that("model_only selects the stanli_compile_model export in each JavaScript engine", {
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")
  for (engine in engines) {
    js <- bare_js_context(engine)
    js$eval("globalThis.__stanli_called = [];
    globalThis.stanli_compile = function() {
      globalThis.__stanli_called.push('stanli_compile');
      return {result: 'STANLI5:ZnVsbA==', warnings: []};
    };
    globalThis.stanli_compile_model = function() {
      globalThis.__stanli_called.push('stanli_compile_model');
      return {result: 'STANLI5:bW9kZWw=', warnings: []};
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    called <- function() jsonlite::fromJSON(
      js$eval("JSON.stringify(globalThis.__stanli_called)"))
    expect_identical(stanli:::mir_from_js("model {}", engine = engine,
                                          model_only = TRUE),
                     "STANLI5:bW9kZWw=")
    expect_identical(stanli:::mir_from_js("model {}", engine = engine),
                     "STANLI5:ZnVsbA==")
    expect_identical(called(), c("stanli_compile_model", "stanli_compile"))
    # A compiler without the export is an error, not a full compilation.
    js$eval("delete globalThis.stanli_compile_model; 0")
    expect_error(stanli:::mir_from_js("model {}", engine = engine,
                                      model_only = TRUE),
                 "no stanli_compile_model() export", fixed = TRUE)
    restore()
  }
})

test_that("the bundled JavaScript compiler drops unreachable functions with model_only", {
  skip_without_js_compiler()
  code <- "
    functions {
      real unreachable_helper_fn(real x) { return x + 1; }
    }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }"
  full <- portable_payload(stanli:::mir_from_js(code))
  model <- portable_payload(stanli:::mir_from_js(code, model_only = TRUE))
  expect_true(raw_contains(full, "unreachable_helper_fn"))
  expect_false(raw_contains(model, "unreachable_helper_fn"))
  expect_true(raw_contains(model, "normal"))
})

test_that("model_only selects the stanli_compile_model export under webR", {
  skip_if_not_installed("V8")
  state <- stanli:::stanc_js_ctx
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)
  state$webr_loaded <- TRUE
  ctx <- V8::v8()
  ctx$eval("globalThis.__stanli_called = [];
  globalThis.Module = {FS: {
    readFile: function() { return 'model {}'; },
    writeFile: function(path, value) {
      globalThis.__stanli_written = String(value);
    }
  }};
  globalThis.stanli_compile = function() {
    globalThis.__stanli_called.push('stanli_compile');
    return {result: 'STANLI5:ZnVsbA==', warnings: []};
  };
  globalThis.stanli_compile_model = function() {
    globalThis.__stanli_called.push('stanli_compile_model');
    return {result: 'STANLI5:bW9kZWw=', warnings: []};
  };")
  # The mock filesystem keeps the MIR in a global; copy it to the real file.
  eval_js <- function(script) {
    status <- ctx$eval(script)
    path <- regmatches(script, regexec(
      "Module\\.FS\\.writeFile\\(([^,]+),", script))[[1]]
    if (length(path))
      stanli:::write_utf8_file(ctx$eval(path[[2]]),
                               ctx$eval("globalThis.__stanli_written"))
    status
  }
  expect_identical(stanli:::mir_from_webr(eval_js, "model {}",
                                          model_only = TRUE),
                   "STANLI5:bW9kZWw=")
  expect_identical(stanli:::mir_from_webr(eval_js, "model {}"),
                   "STANLI5:ZnVsbA==")
  expect_identical(jsonlite::fromJSON(
    ctx$eval("JSON.stringify(globalThis.__stanli_called)")),
    c("stanli_compile_model", "stanli_compile"))
})

test_that("model_only reaches every compiler that stanc_mir can choose", {
  seen <- list()
  record <- function(backend) function(...) {
    seen[[backend]] <<- list(...)$model_only
    "STANLI5:ZmFrZQ=="
  }
  local_mocked_bindings(mir_from_binary = record("binary"),
                        mir_from_webr = record("webr"),
                        mir_from_js = record("js"), .package = "stanli")
  local_mocked_bindings(find_native_compiler = function() "stanli-compile",
                        .package = "stanli")
  stanli:::stanc_mir("model {}", model_only = TRUE)
  local_mocked_bindings(find_native_compiler = function() NULL,
                        webr_eval_js = function() function(script) NULL,
                        .package = "stanli")
  stanli:::stanc_mir("model {}", model_only = TRUE)
  local_mocked_bindings(webr_eval_js = function() NULL, .package = "stanli")
  stanli:::stanc_mir("model {}", model_only = TRUE)
  expect_identical(seen, list(binary = TRUE, webr = TRUE, js = TRUE))
  stanli:::stanc_mir("model {}")
  expect_false(seen$js)
})

test_that("compile_stan_mir passes model_only on without the embedded compiler", {
  seen <- NULL
  local_mocked_bindings(
    load_runtime = function(...) invisible(TRUE),
    has_embedded_stanc = function() FALSE,
    commit_mismatch_note = function(...) NULL,
    stanc_mir = function(code, include_paths, file, model_only = FALSE) {
      seen <<- model_only
      "STANLI5:ZmFrZQ=="
    }, .package = "stanli")
  stanli:::compile_stan_mir("model {}", model_only = TRUE, paths = character())
  expect_true(seen)
  stanli:::compile_stan_mir("model {}", paths = character())
  expect_false(seen)
})

test_that("a stack overflow from stanli_compile_model is recognized", {
  overflow <- stanli:::is_js_stack_overflow
  expect_true(overflow("stanli_compile_model: 248,Stack_overflow,-9"))
  expect_true(overflow(paste0("stanli_compile_model: 0,Internal compiler ",
                              "error:\nStack overflow\n")))
  expect_true(overflow(paste0("stanli_compile_model: RangeError: Maximum ",
                              "call stack size exceeded")))
  expect_false(overflow(paste0("stanli_compile_model: 0,Semantic error: ",
                               "Identifier 'Stack_overflow' not in scope.")))
  expect_false(overflow("stanli_compile_models: 248,Stack_overflow,-9"))
})

test_that("a model_only overflow in a JavaScript engine drops the context", {
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")
  state <- stanli:::stanc_js_ctx
  for (engine in engines) {
    js <- bare_js_context(engine)
    js$eval("globalThis.stanli_compile_model = function() {
      throw '248,Stack_overflow,-9';
    }; globalThis.stanli_compile = function() {
      throw '0,Semantic error: not a model';
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    cached <- state$compilers[[engine]]
    expect_false(is.null(cached))
    # An ordinary compiler error keeps the context in use.
    expect_error(stanli:::mir_from_js("model {}", engine = engine),
                 "stanli_compile: 0,Semantic error", fixed = TRUE)
    expect_identical(state$compilers[[engine]], cached)
    # The overflow from stanli_compile_model() is the overflow error, and the
    # next compilation starts from a fresh context.
    err <- tryCatch(stanli:::mir_from_js("model {}", engine = engine,
                                         model_only = TRUE),
                    error = conditionMessage)
    expect_match(err, "ran out of stack space", fixed = TRUE)
    expect_match(err, engine, fixed = TRUE)
    expect_null(state$compilers[[engine]])
    restore()
  }
})

test_that("webR keeps the compiler after an ordinary error and reloads it after a model_only overflow", {
  state <- stanli:::stanc_js_ctx
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)
  respond <- function(error) function(script)
    if (grepl("__stanli_webr.error", script, fixed = TRUE)) error else TRUE

  state$webr_loaded <- TRUE
  expect_error(stanli:::mir_from_webr(
    respond("stanli_compile: 0,Semantic error: not a model"), "model {}"),
    "Semantic error: not a model", fixed = TRUE)
  expect_true(state$webr_loaded)

  expect_error(stanli:::mir_from_webr(
    respond("stanli_compile_model: 248,Stack_overflow,-9"), "model {}",
    model_only = TRUE), "ran out of stack space", fixed = TRUE)
  expect_null(state$webr_loaded)

  # Any other error that eval_js() raises also reloads the compiler, and
  # keeps the original condition.
  state$webr_loaded <- TRUE
  err <- tryCatch(stanli:::mir_from_webr(
    function(script) stop(structure(
      class = c("webr_failure", "error", "condition"),
      list(message = "worker gone", call = NULL))), "model {}"),
    error = identity)
  expect_s3_class(err, "webr_failure")
  expect_null(state$webr_loaded)
})

test_that("fail_js_compile drops the compiler only for overflows and engine errors", {
  dropped <- 0L
  drop <- function() dropped <<- dropped + 1L
  fail <- stanli:::fail_js_compile
  expect_error(fail("stanli_compile: 0,Syntax error", "V8", drop),
               "stanli_compile: 0,Syntax error", fixed = TRUE)
  expect_identical(dropped, 0L)
  expect_error(fail("stanli_compile: 248,Stack_overflow,-9", "V8", drop),
               "ran out of stack space", fixed = TRUE)
  expect_identical(dropped, 1L)
  condition <- simpleError("engine failure")
  err <- tryCatch(fail("engine failure", "V8", drop, condition),
                  error = identity)
  expect_identical(err, condition)
  expect_identical(dropped, 2L)
})

test_that("each JavaScript path reports a missing stanc.js the same way", {
  local_mocked_bindings(stanc_js_path = function() "", .package = "stanli")
  expect_error(stanli:::require_stanc_js(),
               "the bundled stanc.js is missing", fixed = TRUE)
  state <- stanli:::stanc_js_ctx
  old <- state$compilers
  on.exit(state$compilers <- old, add = TRUE)
  state$compilers <- list()
  expect_error(stanli:::js_compiler("V8"),
               "the bundled stanc.js is missing", fixed = TRUE)
  had_loaded <- exists("webr_loaded", envir = state, inherits = FALSE)
  old_loaded <- state$webr_loaded
  on.exit(if (had_loaded) state$webr_loaded <- old_loaded else
            rm("webr_loaded", envir = state), add = TRUE)
  state$webr_loaded <- NULL
  expect_error(stanli:::mir_from_webr(function(script) stop("not reached"),
                                      "model {}"),
               "the bundled stanc.js is missing", fixed = TRUE)
  local_mocked_bindings(stanc_js_path = function()
    file.path(tempdir(), "no-such-stanc.js"), .package = "stanli")
  expect_error(stanli:::require_stanc_js(),
               "the bundled stanc.js is missing", fixed = TRUE)
})

test_that("stanc.js host lookup handles nested includes, ignores comments, and blocks traversal", {
  skip_without_js_compiler()
  root <- tempfile("stanli-stanc-includes-")
  outside <- tempfile("stanli-stanc-outside-")
  dir.create(file.path(root, "sub", "deep"), recursive = TRUE)
  dir.create(outside, recursive = TRUE)
  on.exit(unlink(c(root, outside), recursive = TRUE), add = TRUE)

  writeLines("real leaf_val() { return 3.0; }",
             file.path(root, "sub", "deep", "leaf.stanfunctions"))
  writeLines("#include <sub/deep/leaf.stanfunctions>\nreal mid_val() { return leaf_val() + 1.0; }",
             file.path(root, "sub", "mid.stanfunctions"))
  writeLines("real secret() { return 99.0; }", file.path(outside, "secret.stan"))

  # Multi-level nested #include resolves on demand.
  nested_code <- paste0(
    "functions {\n",
    "  // #include nonexistent_line_comment.stan\n",
    "  /* #include nonexistent_block_comment.stan */\n",
    "  #include \"sub/mid.stanfunctions\"\n",
    "}\n",
    "parameters { real mu; }\n",
    "model {\n",
    "  print(\"#include nonexistent_string_literal.stan\");\n",
    "  mu ~ normal(mid_val(), 1);\n",
    "}\n"
  )
  requested <- character()
  real_lookup <- stanli:::lookup_include_file
  with_mocked_bindings(
    lookup_include_file = function(name, include_paths) {
      requested <<- c(requested, name)
      real_lookup(name, include_paths)
    },
    .package = "stanli",
    {
      mir <- stanli:::mir_from_js(nested_code, include_paths = root)
      expect_true(startsWith(mir, "STANLI6:"))
    }
  )
  expect_identical(requested, c("sub/mid.stanfunctions", "sub/deep/leaf.stanfunctions"))

  # Comments containing #include never trigger host lookups.
  requested <- character()
  comment_only <- paste0(
    "// #include missing_one.stan\n",
    "/*\n * #include missing_two.stan\n */\n",
    "parameters { real mu; }\n",
    "model { mu ~ normal(0, 1); }\n"
  )
  with_mocked_bindings(
    lookup_include_file = function(name, include_paths) {
      requested <<- c(requested, name)
      real_lookup(name, include_paths)
    },
    .package = "stanli",
    {
      expect_true(startsWith(stanli:::mir_from_js(comment_only, include_paths = root),
                             "STANLI6:"))
    }
  )
  expect_identical(requested, character())

  # Missing include produces a clean compiler error naming the file and is looked up once.
  requested <- character()
  with_mocked_bindings(
    lookup_include_file = function(name, include_paths) {
      requested <<- c(requested, name)
      real_lookup(name, include_paths)
    },
    .package = "stanli",
    {
      expect_error(
        stanli:::mir_from_js("#include absent_header.stan\nparameters { real mu; } model {}",
                             include_paths = root, file = "models/top.stan"),
        "Could not find include file 'absent_header.stan'", fixed = TRUE
      )
    }
  )
  expect_identical(requested, "absent_header.stan")

  # Traversal and absolute paths are refused by lookup_include_file.
  rel_escape <- file.path("..", basename(outside), "secret.stan")
  abs_escape <- file.path(outside, "secret.stan")
  expect_null(stanli:::lookup_include_file(rel_escape, root))
  expect_null(stanli:::lookup_include_file(abs_escape, root))
  expect_error(
    stanli:::mir_from_js(sprintf("#include \"%s\"\nmodel {}", rel_escape),
                         include_paths = root),
    "Could not find include file", fixed = TRUE
  )
  expect_error(
    stanli:::mir_from_js(sprintf("#include \"%s\"\nmodel {}", abs_escape),
                         include_paths = root),
    "Could not find include file", fixed = TRUE
  )

  # Direct JS callback resolver works in stanli_compile() itself, alongside static maps.
  for (engine in installed_js_engines()) {
    js <- bare_js_context(engine)
    js$ctx$source(stanli:::stanc_js_path())
    js$eval("
      var cbCalls = [];
      var files = {'a.stan': '#include b.stan', 'b.stan': 'parameters { real theta; } model { theta ~ normal(0, 1); }'};
      globalThis.__cb_res = stanli_compile('cb_model', '#include a.stan', function(f) {
        cbCalls.push(f);
        return Object.prototype.hasOwnProperty.call(files, f) ? files[f] : null;
      });
      globalThis.__cb_calls = cbCalls;
      globalThis.__map_res = stanli_compile('map_model', '#include a.stan', files);
      globalThis.__miss_res = stanli_compile('miss_model', '#include nope.stan', function() { return null; });
      0;
    ")
    cb_calls <- jsonlite::fromJSON(js$eval("JSON.stringify(globalThis.__cb_calls)"))
    expect_identical(cb_calls, c("a.stan", "b.stan"))
    cb_mir <- js$eval("globalThis.__cb_res.result")
    map_mir <- js$eval("globalThis.__map_res.result")
    expect_true(startsWith(cb_mir, "STANLI6:"))
    expect_identical(cb_mir, map_mir)
    expect_identical(js$eval("globalThis.__miss_res.missingInclude"), "nope.stan")
  }
})

test_that("mir_from_js resolves many includes in one synchronous pass on each engine", {
  skip_without_js_compiler()
  root <- tempfile("stanli-stanc-many-includes-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)

  n <- 50L
  expected_names <- sprintf("f%02d.stanfunctions", seq_len(n))
  for (i in seq_len(n)) {
    writeLines(sprintf("real f%02d() { return %d.0; }", i, i),
               file.path(root, expected_names[[i]]))
  }
  code <- paste0(
    "functions {\n",
    paste(sprintf('#include "%s"', expected_names), collapse = "\n"),
    "\n}\nparameters { real theta; }\nmodel { theta ~ normal(0, 1); }\n"
  )

  real_lookup <- stanli:::lookup_include_file
  mirs <- list()
  for (engine in installed_js_engines()) {
    requested <- character()
    with_mocked_bindings(
      lookup_include_file = function(name, include_paths) {
        requested <<- c(requested, name)
        real_lookup(name, include_paths)
      },
      .package = "stanli",
      {
        mir <- stanli:::mir_from_js(code, include_paths = root, engine = engine)
        expect_true(startsWith(mir, "STANLI6:"))
        mirs[[engine]] <- mir
      }
    )
    expect_identical(requested, expected_names)
    if (identical(engine, "V8"))
      expect_length(stanli:::stanc_js_ctx$v8_lookups, 0L)
  }
  if (length(mirs) > 1L)
    expect_identical(mirs[[1L]], mirs[[2L]])
})

test_that("mir_from_js V8 fallback works when console.r is unavailable", {
  skip_if_not_installed("V8")
  skip_without_js_compiler()
  root <- tempfile("stanli-v8-noconsole-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  writeLines("real helper() { return 1.0; }", file.path(root, "h.stanfunctions"))
  code <- "functions { #include \"h.stanfunctions\" }\nparameters { real x; }\nmodel { x ~ normal(helper(), 1); }\n"

  ctx <- V8::v8(console = FALSE)
  ctx$source(stanli:::stanc_js_path())
  restore <- use_js_compiler("V8", ctx)
  on.exit(restore(), add = TRUE)

  mir <- stanli:::mir_from_js(code, include_paths = root, engine = "V8")
  expect_true(startsWith(mir, "STANLI6:"))
  expect_length(stanli:::stanc_js_ctx$v8_lookups, 0L)
})
