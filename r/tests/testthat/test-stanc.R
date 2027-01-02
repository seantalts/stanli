# The JavaScript path works without a runtime: the stanli compiler built to
# JavaScript and run through V8 or QuickJSR. Keep one compiler test
# independent of runtime availability so every package-checking host
# exercises source compilation.

portable_payload <- function(mir) {
  expect_true(startsWith(mir, "STANLI6:"))
  jsonlite::base64_dec(substring(mir, 9L))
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

test_that("the bundled JavaScript compiler preserves source branches in MIR", {
  skip_without_js_compiler()

  mir <- stanli:::mir_from_js("
    parameters { real theta; }
    model {
      if (1) theta ~ normal(0, 1);
      else theta ~ student_t(3, 0, 1);
    }")

  # stanc emits unoptimized portable MIR (optimization runs in StanLIR), so
  # both branches remain in the serialized payload.
  payload <- portable_payload(mir)
  expect_true(raw_contains(payload, "normal_lpdf"))
  expect_true(raw_contains(payload, "student_t_lpdf"))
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
      return {result: 'STANLI6:ZmFrZQ==', warnings: ['warning with θ']};
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    calls <- function() jsonlite::fromJSON(
      js$eval("JSON.stringify(globalThis.__stanli_calls)"))

    source <- enc2utf8("transformed data { print(\"π ☃ θ\"); } model {}")
    expect_warning(
      mir <- stanli:::mir_from_js(source, enc2utf8("portable_π"), engine = engine),
      "warning with θ", fixed = TRUE)
    expect_identical(mir, "STANLI6:ZmFrZQ==")
    expect_identical(calls()$portable, 1L)
    expect_identical(calls()$arguments, 3L)
    expect_identical(calls()$name, enc2utf8("portable_π"))
    expect_identical(calls()$source, source)

    js$eval("globalThis.stanli_compile = function(name, source, includes, file) {
      globalThis.__stanli_calls.arguments = arguments.length;
      globalThis.__stanli_calls.file = file;
      return {result: 'STANLI6:ZmFrZQ==', warnings: []};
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

test_that("UTF-8 Stan files survive locale-independent reads", {
  source_file <- tempfile(fileext = ".stan")
  on.exit(unlink(source_file), add = TRUE)
  source_text <- enc2utf8("transformed data { print(\"\u03b8\"); }\nmodel {}\n")
  writeBin(charToRaw(source_text), source_file)

  old_locale <- Sys.getlocale("LC_CTYPE")
  on.exit(suppressWarnings(Sys.setlocale("LC_CTYPE", old_locale)), add = TRUE)
  expect_true(nzchar(suppressWarnings(Sys.setlocale("LC_CTYPE", "C"))))

  code <- stanli:::read_utf8_file(source_file)
  expect_identical(charToRaw(code), charToRaw(source_text))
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
  ctx$eval(stanli:::js_webr_core)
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
    var r = {result: 'STANLI6:ZmFrZQ==', warnings: ['warning with ☃']};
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
  expect_identical(mir, "STANLI6:ZmFrZQ==")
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
    return {result: 'STANLI6:ZmFrZQ==', warnings: []};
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

test_that("model_only selects the stanli_compile_model export in each JavaScript engine", {
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")
  for (engine in engines) {
    js <- bare_js_context(engine)
    js$eval("globalThis.__stanli_called = [];
    globalThis.stanli_compile = function() {
      globalThis.__stanli_called.push('stanli_compile');
      return {result: 'STANLI6:ZnVsbA==', warnings: []};
    };
    globalThis.stanli_compile_model = function() {
      globalThis.__stanli_called.push('stanli_compile_model');
      return {result: 'STANLI6:bW9kZWw=', warnings: []};
    }; 0")
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)
    called <- function() jsonlite::fromJSON(
      js$eval("JSON.stringify(globalThis.__stanli_called)"))
    expect_identical(stanli:::mir_from_js("model {}", engine = engine,
                                          model_only = TRUE),
                     "STANLI6:bW9kZWw=")
    expect_identical(stanli:::mir_from_js("model {}", engine = engine),
                     "STANLI6:ZnVsbA==")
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
  ctx$eval(stanli:::js_webr_core)
  ctx$eval("globalThis.__stanli_called = [];
  globalThis.Module = {FS: {
    readFile: function() { return 'model {}'; },
    writeFile: function(path, value) {
      globalThis.__stanli_written = String(value);
    }
  }};
  globalThis.stanli_compile = function() {
    globalThis.__stanli_called.push('stanli_compile');
    return {result: 'STANLI6:ZnVsbA==', warnings: []};
  };
  globalThis.stanli_compile_model = function() {
    globalThis.__stanli_called.push('stanli_compile_model');
    return {result: 'STANLI6:bW9kZWw=', warnings: []};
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
                   "STANLI6:bW9kZWw=")
  expect_identical(stanli:::mir_from_webr(eval_js, "model {}"),
                   "STANLI6:ZnVsbA==")
  expect_identical(jsonlite::fromJSON(
    ctx$eval("JSON.stringify(globalThis.__stanli_called)")),
    c("stanli_compile_model", "stanli_compile"))
})

test_that("model_only reaches every compiler that stanc_mir can choose", {
  seen <- list()
  record <- function(backend) function(...) {
    seen[[backend]] <<- list(...)$model_only
    "STANLI6:ZmFrZQ=="
  }
  local_mocked_bindings(mir_from_webr = record("webr"),
                        mir_from_js = record("js"), .package = "stanli")
  local_mocked_bindings(webr_eval_js = function() function(script) NULL,
                        .package = "stanli")
  stanli:::stanc_mir("model {}", model_only = TRUE)
  local_mocked_bindings(webr_eval_js = function() NULL, .package = "stanli")
  stanli:::stanc_mir("model {}", model_only = TRUE)
  expect_identical(seen, list(webr = TRUE, js = TRUE))
  stanli:::stanc_mir("model {}")
  expect_false(seen$js)
})

test_that("compile_stan_mir passes model_only on without the embedded compiler", {
  seen <- NULL
  local_mocked_bindings(
    load_runtime = function(...) invisible(TRUE),
    has_embedded_stanc = function() FALSE,
    stanc_mir = function(code, include_paths, file, model_only = FALSE) {
      seen <<- model_only
      "STANLI6:ZmFrZQ=="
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

test_that("stanc.js host lookup handles nested and relative parent includes, ignores comments, and blocks absolute paths", {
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

  # Relative parent includes resolve (matching stanc3/CmdStan); absolute paths remain refused.
  rel_sibling <- file.path("..", basename(outside), "secret.stan")
  abs_escape <- file.path(outside, "secret.stan")
  expect_true(is.character(stanli:::lookup_include_file(rel_sibling, root)))
  expect_true(startsWith(
    stanli:::mir_from_js(sprintf("functions {\n#include \"%s\"\n}\nmodel {}", rel_sibling),
                         include_paths = root),
    "STANLI6:"
  ))
  for (bad_abs in c(abs_escape, "C:/secret.stan", "C:secret.stan",
                    "//server/share/secret.stan", "\\\\server\\share\\secret.stan")) {
    expect_null(stanli:::lookup_include_file(bad_abs, root), info = bad_abs)
  }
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

test_that("raw string passing preserves quotes, backslashes, UTF-8, and clears globals", {
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")

  tricky_src <- enc2utf8("/* \"quotes\" \\\\ 'single' \\n \u03bc caf\u00e9 \u2603 */\nmodel {}\n")
  big_mir <- paste0("STANLI6:", paste(rep("AbCd0123+/\"\\\n\u03b8", 2000L), collapse = ""))
  for (engine in engines) {
    js <- bare_js_context(engine)
    js$eval("globalThis.__seen_src = null;
    globalThis.stanli_compile = function(name, source) {
      globalThis.__seen_src = source;
      return {result: globalThis.__wanted_mir, warnings: []};
    }; 0")
    if (identical(engine, "V8")) {
      js$ctx$assign("__wanted_mir", big_mir)
    } else {
      js$ctx$assign("__wanted_mir", big_mir)
    }
    restore <- use_js_compiler(engine, js$ctx)
    on.exit(restore(), add = TRUE)

    got <- stanli:::mir_from_js(tricky_src, engine = engine)
    expect_identical(got, big_mir, label = engine)
    expect_identical(js$eval("globalThis.__seen_src"), tricky_src, label = engine)
    expect_identical(js$eval("globalThis.__stanli_r_src === null ? 'ok' : 'bad'"),
                     "ok", label = engine)
    expect_identical(js$eval("globalThis.__stanli_r_mir === null ? 'ok' : 'bad'"),
                     "ok", label = engine)
    restore()
  }
})

test_that("in-session MIR cache reuses compiled MIR, replays warnings, skips includes, and evicts LRU", {
  engines <- installed_js_engines()
  skip_if(!length(engines), "neither V8 nor QuickJSR is installed")

  engine <- engines[[1L]]
  js <- bare_js_context(engine)
  js$eval("globalThis.__calls = 0;
  globalThis.stanli_compile = function(name, source) {
    globalThis.__calls += 1;
    if (source === 'BAD') return {errors: ['compile error'], warnings: []};
    return {
      result: 'STANLI6:' + globalThis.__calls + ':' + name + ':' + source,
      warnings: source.indexOf('WARN') >= 0 ? ['careful with ' + name] : []
    };
  };
  globalThis.stanli_compile_model = function(name, source) {
    globalThis.__calls += 1;
    return {result: 'STANLI6:MODELONLY:' + globalThis.__calls, warnings: []};
  }; 0")
  restore <- use_js_compiler(engine, js$ctx)
  on.exit(restore(), add = TRUE)
  state <- stanli:::stanc_js_ctx
  compile <- state$compilers[[engine]]
  attr(compile, "mir_cache") <- stanli:::mir_cache_new(max_entries = 2L, max_bytes = 200L)
  state$compilers[[engine]] <- compile
  call_count <- function() as.integer(js$eval("globalThis.__calls"))

  # First compile misses; second identical compile hits and replays warnings.
  expect_warning(m1 <- stanli:::mir_from_js("WARN model {}", engine = engine),
                 "careful with stanli_model", fixed = TRUE)
  expect_identical(call_count(), 1L)
  expect_warning(m2 <- stanli:::mir_from_js("WARN model {}", engine = engine),
                 "careful with stanli_model", fixed = TRUE)
  expect_identical(m2, m1)
  expect_identical(call_count(), 1L)

  # Different name, file, or model_only misses the cache.
  m_named <- stanli:::mir_from_js("WARN model {}", name = "other", engine = engine) |>
    suppressWarnings()
  expect_identical(call_count(), 2L)
  expect_false(identical(m_named, m1))

  m_mo <- stanli:::mir_from_js("WARN model {}", model_only = TRUE, engine = engine)
  expect_identical(call_count(), 3L)
  expect_true(startsWith(m_mo, "STANLI6:MODELONLY:"))

  # Cache capacity = 2 evicted the oldest entry (m1), while keeping m_named & m_mo.
  expect_warning(m1_again <- stanli:::mir_from_js("WARN model {}", engine = engine),
                 "careful with stanli_model", fixed = TRUE)
  expect_identical(call_count(), 4L)
  expect_false(identical(m1_again, m1))

  # include_paths bypasses the cache so edited #include files are never stale.
  inc_dir <- tempfile("stanli-cache-inc-")
  dir.create(inc_dir)
  on.exit(unlink(inc_dir, recursive = TRUE), add = TRUE)
  stanli:::mir_from_js("WARN model {}", include_paths = inc_dir, engine = engine) |>
    suppressWarnings()
  expect_identical(call_count(), 5L)
  stanli:::mir_from_js("WARN model {}", include_paths = inc_dir, engine = engine) |>
    suppressWarnings()
  expect_identical(call_count(), 6L)

  # Failed compiles are never cached.
  expect_error(stanli:::mir_from_js("BAD", engine = engine), "compile error", fixed = TRUE)
  expect_identical(call_count(), 7L)
  expect_error(stanli:::mir_from_js("BAD", engine = engine), "compile error", fixed = TRUE)
  expect_identical(call_count(), 8L)

  # Oversized MIR (> max_bytes) is not stored in the cache.
  huge_src <- paste(rep("x", 250L), collapse = "")
  stanli:::mir_from_js(huge_src, engine = engine)
  expect_identical(call_count(), 9L)
  stanli:::mir_from_js(huge_src, engine = engine)
  expect_identical(call_count(), 10L)

  restore()
})

test_that("bundled stanc.js runs on V8 without Object.hasOwn without falling back to QuickJSR", {
  skip_if_not_installed("V8")
  skip_without_js_compiler()

  state <- stanli:::stanc_js_ctx
  old_compilers <- state$compilers
  old_unusable <- state$unusable_engines
  old_stack_size <- state$stack_size
  on.exit({
    state$compilers <- old_compilers
    state$unusable_engines <- old_unusable
    state$stack_size <- old_stack_size
  }, add = TRUE)
  state$compilers <- list()
  state$unusable_engines <- NULL

  orig_v8 <- V8::v8
  local_mocked_bindings(
    v8 = function(...) {
      ctx <- orig_v8(...)
      ctx$eval("delete Object.hasOwn;")
      expect_identical(ctx$eval("typeof Object.hasOwn"), "undefined")
      ctx
    },
    .package = "V8"
  )

  model_code <- "parameters { real mu; } model { mu ~ normal(0, 1); }"
  mir <- stanli:::mir_from_js(model_code)
  expect_true(startsWith(mir, "STANLI6:"))
  expect_false("V8" %in% state$unusable_engines)
  expect_identical(attr(state$compilers$V8, "engine"), "V8")
  expect_null(state$compilers$QuickJSR)
})

test_that("old V8 failing to parse stanc.js falls back to QuickJSR and caches engine failure", {
  skip_if_not_installed("V8")
  skip_if_not_installed("QuickJSR")
  skip_without_js_compiler()

  state <- stanli:::stanc_js_ctx
  old_compilers <- state$compilers
  old_unusable <- state$unusable_engines
  old_stack_size <- state$stack_size
  on.exit({
    state$compilers <- old_compilers
    state$unusable_engines <- old_unusable
    state$stack_size <- old_stack_size
  }, add = TRUE)
  state$compilers <- list()
  state$unusable_engines <- NULL

  v8_calls <- 0L
  local_mocked_bindings(
    v8 = function(...) {
      v8_calls <<- v8_calls + 1L
      list(
        source = function(path) stop("SyntaxError: Unexpected token '.'"),
        eval = function(code) "true"
      )
    },
    .package = "V8"
  )

  model_code <- "parameters { real mu; } model { mu ~ normal(0, 1); }"
  mir <- stanli:::mir_from_js(model_code)
  expect_true(startsWith(mir, "STANLI6:"))
  expect_identical(v8_calls, 1L)
  expect_true("V8" %in% state$unusable_engines)
  expect_null(state$compilers$V8)
  expect_identical(attr(state$compilers$QuickJSR, "engine"), "QuickJSR")

  # Dropping the QuickJSR context must rebuild QuickJSR without re-probing V8.
  state$compilers$QuickJSR <- NULL
  mir2 <- stanli:::mir_from_js(model_code)
  expect_identical(mir2, mir)
  expect_identical(v8_calls, 1L)

  # mir_from_js() must attribute runtime errors and cache drops to QuickJSR.
  failing_qjs <- structure(
    function(request) stop("InternalError: stack overflow"),
    engine = "QuickJSR"
  )
  state$compilers$QuickJSR <- failing_qjs
  err <- tryCatch(stanli:::mir_from_js("model {}"), error = conditionMessage)
  expect_match(err, "(QuickJSR)", fixed = TRUE)
  expect_no_match(err, "(V8)", fixed = TRUE)
  expect_null(state$compilers$QuickJSR)
})

test_that("V8 failing the init-time compilation probe falls back to QuickJSR", {
  skip_if_not_installed("V8")
  skip_if_not_installed("QuickJSR")
  skip_without_js_compiler()

  state <- stanli:::stanc_js_ctx
  old_compilers <- state$compilers
  old_unusable <- state$unusable_engines
  old_stack_size <- state$stack_size
  on.exit({
    state$compilers <- old_compilers
    state$unusable_engines <- old_unusable
    state$stack_size <- old_stack_size
  }, add = TRUE)
  state$compilers <- list()
  state$unusable_engines <- NULL

  v8_calls <- 0L
  local_mocked_bindings(
    v8 = function(...) {
      v8_calls <<- v8_calls + 1L
      list(
        source = function(path) invisible(NULL),
        eval = function(code) "false",
        call = function(fn, request, src)
          '{"ok":false,"error":"stanli_compile: TypeError: Object.hasOwn is not a function"}'
      )
    },
    .package = "V8"
  )

  mir <- stanli:::mir_from_js("parameters { real mu; } model { mu ~ normal(0, 1); }")
  expect_true(startsWith(mir, "STANLI6:"))
  expect_identical(v8_calls, 1L)
  expect_true("V8" %in% state$unusable_engines)
  expect_null(state$compilers$V8)
  expect_identical(attr(state$compilers$QuickJSR, "engine"), "QuickJSR")

  # Malformed probe MIR is also treated as a permanent incompatibility.
  state$compilers <- list()
  state$unusable_engines <- NULL
  local_mocked_bindings(
    v8 = function(...) {
      list(
        source = function(path) invisible(NULL),
        eval = function(code) {
          if (identical(code, "__stanli_r_take_mir()")) "NOT_MIR" else "true"
        },
        call = function(fn, request, src) '{"ok":true,"warnings":[]}'
      )
    },
    .package = "V8"
  )
  mir2 <- stanli:::mir_from_js("parameters { real mu; } model { mu ~ normal(0, 1); }")
  expect_true(startsWith(mir2, "STANLI6:"))
  expect_true("V8" %in% state$unusable_engines)
  expect_null(state$compilers$V8)

  # Transient stack/memory errors fall back for this call without blacklisting V8.
  state$compilers <- list()
  state$unusable_engines <- NULL
  transient_calls <- 0L
  local_mocked_bindings(
    v8 = function(...) {
      transient_calls <<- transient_calls + 1L
      list(
        source = function(path) stop("RangeError: Maximum call stack size exceeded"),
        eval = function(code) "true"
      )
    },
    .package = "V8"
  )
  mir3 <- stanli:::mir_from_js("parameters { real mu; } model { mu ~ normal(0, 1); }")
  expect_true(startsWith(mir3, "STANLI6:"))
  expect_identical(transient_calls, 1L)
  expect_null(state$unusable_engines)
  expect_null(state$compilers$V8)
  state$compilers$QuickJSR <- NULL
  mir4 <- stanli:::mir_from_js("parameters { real mu; } model { mu ~ normal(0, 1); }")
  expect_true(startsWith(mir4, "STANLI6:"))
  expect_identical(transient_calls, 2L)
})

test_that("explicit engine = 'V8' init failure reports engine, version, and advice without fallback", {
  skip_if_not_installed("V8")
  skip_without_js_compiler()

  state <- stanli:::stanc_js_ctx
  old_compilers <- state$compilers
  old_unusable <- state$unusable_engines
  on.exit({
    state$compilers <- old_compilers
    state$unusable_engines <- old_unusable
  }, add = TRUE)
  state$compilers <- list()
  state$unusable_engines <- NULL

  local_mocked_bindings(
    v8 = function(...) list(
      source = function(path) stop("SyntaxError: Unexpected token '.'"),
      eval = function(code) "true"
    ),
    engine_info = function() list(version = "7.8.279.23"),
    .package = "V8"
  )

  err <- tryCatch(
    stanli:::mir_from_js("model {}", engine = "V8"),
    error = conditionMessage
  )
  expect_match(err, "V8", fixed = TRUE)
  expect_match(err, "7.8.279.23", fixed = TRUE)
  expect_match(err, "SyntaxError: Unexpected token '.'", fixed = TRUE)
  expect_match(err, "QuickJSR", fixed = TRUE)
  expect_null(state$compilers$V8)
  expect_null(state$compilers$QuickJSR)
  expect_null(state$unusable_engines)

  # Missing Object.hasOwn is surfaced as a diagnostic when the probe fails.
  local_mocked_bindings(
    v8 = function(...) list(
      source = function(path) invisible(NULL),
      eval = function(code) "false",
      call = function(fn, request, src)
        '{"ok":false,"error":"stanli_compile: TypeError: undefined is not a function"}'
    ),
    engine_info = function() list(version = "8.8.278.14"),
    .package = "V8"
  )
  err_diag <- tryCatch(
    stanli:::mir_from_js("model {}", engine = "V8"),
    error = conditionMessage
  )
  expect_match(err_diag, "Object.hasOwn", fixed = TRUE)
  expect_match(err_diag, "8.8.278.14", fixed = TRUE)

  # Even if V8::engine_info() itself fails, the original error stays clear.
  local_mocked_bindings(
    v8 = function(...) list(
      source = function(path) stop("SyntaxError: Unexpected token '.'"),
      eval = function(code) "true"
    ),
    engine_info = function() stop("no engine info"),
    .package = "V8"
  )
  err2 <- tryCatch(
    stanli:::mir_from_js("model {}", engine = "V8"),
    error = conditionMessage
  )
  expect_match(err2, "V8", fixed = TRUE)
  expect_match(err2, "SyntaxError: Unexpected token '.'", fixed = TRUE)
  expect_match(err2, "QuickJSR", fixed = TRUE)
})

test_that("missing stanc.js fails before any engine fallback", {
  skip_if_not_installed("V8")

  state <- stanli:::stanc_js_ctx
  old_compilers <- state$compilers
  old_unusable <- state$unusable_engines
  on.exit({
    state$compilers <- old_compilers
    state$unusable_engines <- old_unusable
  }, add = TRUE)
  state$compilers <- list()
  state$unusable_engines <- NULL

  v8_calls <- 0L
  local_mocked_bindings(stanc_js_path = function() "", .package = "stanli")
  local_mocked_bindings(
    v8 = function(...) {
      v8_calls <<- v8_calls + 1L
      stop("should not probe V8")
    },
    .package = "V8"
  )

  expect_error(stanli:::js_compiler(),
               "the bundled stanc.js is missing", fixed = TRUE)
  expect_error(stanli:::mir_from_js("model {}"),
               "the bundled stanc.js is missing", fixed = TRUE)
  expect_identical(v8_calls, 0L)
  expect_null(state$compilers$QuickJSR)
  expect_null(state$unusable_engines)
})
