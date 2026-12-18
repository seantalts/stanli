# Getting transformed MIR out of stanc3, four ways.
#
# The runtime usually embeds stanc3 -- the released library links the
# OCaml compiler in, so `stanli_model(code = ...)` hands the source
# straight to it and none of this runs.
#
# When it does not (a source build without embedding), native hosts
# first use the stanli-compile executable beside the runtime, which emits
# portable MIR through the shared OCaml pipeline. Without it, the fallback is
# the same compiler built to JavaScript and run through V8, or through
# QuickJSR when V8 is not installed. js_of_ocaml turns the OCaml into one
# 3.0 MB file with no toolchain or platform-specific binary, and the same
# artifact can execute inside webR. CI checks that this generated file comes
# from the exact configured stanc3 source revision, and the R tests compile
# both valid and invalid models through it on every supported host.
#
# Under webR there is no JavaScript package and no process to run a binary in,
# but the host already IS a JavaScript engine: the webr support
# package's eval_js() evaluates in the worker's global scope, and the
# same bundled stanc.js defines stanli_compile() there once per session.
#
# Every path reports the compiler's warnings as one R warning.

stanc_js_ctx <- new.env(parent = emptyenv())

# The directories that compilation searches: none when the code has no
# #include and the caller named none, else include_paths followed by the
# directory of `file` (or the working directory).
resolve_include_paths <- function(code, include_paths = NULL, file = NULL) {
  # "" stays valid so that the compiler can warn about an empty model.
  if (!is.character(code) || length(code) != 1L || is.na(code))
    stop("code must be a single string of Stan source", call. = FALSE)
  if (is.null(include_paths) && !grepl("#include", code, fixed = TRUE))
    return(character())
  if (is.null(include_paths)) include_paths <- character()
  if (!is.character(include_paths) || anyNA(include_paths) ||
      any(!nzchar(include_paths)))
    stop("include_paths must be a character vector of nonempty directory paths",
         call. = FALSE)
  if (any(!dir.exists(path.expand(include_paths))))
    stop("include_paths directory does not exist: ",
         paste(include_paths[!dir.exists(path.expand(include_paths))], collapse = ", "),
         call. = FALSE)
  fallback <- if (is.null(file)) getwd() else
    dirname(normalizePath(file, winslash = "/", mustWork = TRUE))
  unique(normalizePath(c(include_paths, fallback), winslash = "/", mustWork = TRUE))
}

# stanc.js accepts an in-memory filename -> source map. Discover candidate
# dependencies without expanding or rewriting source; Stan's own preprocessor
# still handles nesting, repeated includes, cycles, and source locations.
# Skip comments and string literals using the pinned Stan lexer's token forms.
# Missing files stay absent so the compiler reports the include's location.
stan_include_sources <- function(code, include_paths) {
  if (!grepl("#include", code, fixed = TRUE)) return(list())
  # OCamllex chooses the longest token. A quoted/bracketed name can beat the
  # bare form only if it contains whitespace; otherwise match the entire bare
  # token first and remove delimiters only when they enclose that whole token.
  tokens <- paste0('(?s)/\\*.*?(?:\\*/|$)|//[^\\r\\n]*|"[^"\\r\\n]*"|',
    '#include[ \\t\\f\\r\\n]+(?:"[^"\\r\\n]*[ \\t\\f][^"\\r\\n]*"|',
    '<[^>\\r\\n]*[ \\t\\f][^>\\r\\n]*>|[^ \\t\\f\\r\\n]*)')
  sources <- list()
  pending <- list(code)
  seen <- character()
  while (length(pending)) {
    text <- pending[[1L]]
    pending <- pending[-1L]
    matches <- regmatches(text, gregexpr(tokens, text, perl = TRUE))[[1L]]
    for (token in matches[startsWith(matches, "#include")]) {
      name <- sub("^#include[ \\t\\f\\r\\n]+", "", token, perl = TRUE)
      if (grepl('^("[^"\\r\\n]*"|<[^>\\r\\n]*>)$', name, perl = TRUE))
        name <- substring(name, 2L, nchar(name) - 1L)
      if (!nzchar(name) || name %in% seen) next
      seen <- c(seen, name)
      for (directory in include_paths) {
        # Concatenation matches stanc's search, including absolute-looking names.
        path <- paste0(directory, "/", name)
        if (!file.exists(path) || dir.exists(path)) next
        source <- tryCatch(read_utf8_file(path), error = function(e) NULL)
        if (is.null(source)) next
        sources[[name]] <- source
        pending[[length(pending) + 1L]] <- source
        break
      }
    }
  }
  sources
}

warn_compiler <- function(text) {
  text <- paste(text[nzchar(text)], collapse = "\n")
  if (nzchar(trimws(text))) warning(sub("\\s+$", "", text), call. = FALSE)
  invisible(NULL)
}

# Compiler messages from the runtime: list(kind, text). Warnings go out as
# one warning.
warn_compiler_messages <- function(messages) {
  if (is.null(messages)) return(invisible(NULL))
  warn_compiler(messages$text[messages$kind == "warning"])
  invisible(NULL)
}

stanc_js_path <- function() {
  system.file("js", "stanc.js", package = "stanli")
}

# The JavaScript engines that can run stanc.js, in the order they are tried.
# QuickJSR is much smaller than V8 and needs no system library, so it is in
# Imports and this fallback is always installed; V8 stays optional.
js_engines <- c("V8", "QuickJSR")

default_js_engine <- function(
    installed = function(pkg) requireNamespace(pkg, quietly = TRUE)) {
  for (engine in js_engines) if (installed(engine)) return(engine)
  stop("compiling Stan source needs either a runtime with the embedded ",
       "compiler, the stanli-compile executable beside the runtime, or the ",
       "V8 or QuickJSR package for the bundled JavaScript compiler.",
       call. = FALSE)
}

# __stanli_invoke() calls the stanli_compile() export, or stanli_compile_model()
# when modelOnly is true, looked up on every call, and returns
# {ok, result, warnings} or {ok: false, error}. It is ES5 so that every
# engine runs it; the V8/QuickJSR and webR adapters below differ only in how
# the request and the outcome travel.
js_compile_core <- "function __stanli_invoke(name, src, includes, file, modelOnly) {
  var fn = modelOnly ? 'stanli_compile_model' : 'stanli_compile';
  var g = globalThis, compile;
  var has = Object.prototype.hasOwnProperty, common;
  if (has.call(g, fn)) compile = g[fn];
  else if ((common = g.module && g.module.exports) && has.call(common, fn))
    compile = common[fn];
  else return {ok: false,
               error: 'JavaScript compiler: no ' + fn + '() export'};
  function fail(message) { return {ok: false, error: fn + ': ' + message}; }
  if (typeof compile !== 'function') return fail('export is not a function');
  try {
    var r = file === null ? compile(name, src, includes)
                          : compile(name, src, includes, file);
    if (!r || typeof r !== 'object')
      return fail('compiler returned no result object');
    if (r.errors) return fail(String(r.errors));
    if (typeof r.result === 'undefined') return fail('compiler returned no MIR');
    return {ok: true, result: String(r.result),
            warnings: (r.warnings || []).map(String)};
  } catch (e) {
    return fail(String(e));
  }
}"

# Takes the request as one JSON string and returns the outcome as one JSON
# string, so that neither engine's conversion of R values is involved.
js_compile_wrapper <- paste0("globalThis.__stanli_r_compile = (function () {
", js_compile_core, "
  return function (request) {
    var q = JSON.parse(request);
    return JSON.stringify(__stanli_invoke(q.name, q.src, q.includes,
                                          q.named ? q.file : null,
                                          q.model_only === true));
  };
})();")

# Defines the wrapper in ctx, a context of the given engine, and caches the
# function that calls it as the session's compiler for that engine.
js_compiler_init <- function(engine, ctx) {
  if (identical(engine, "V8")) ctx$eval(js_compile_wrapper)
  else ctx$source(code = js_compile_wrapper)
  compile <- function(request) ctx$call("__stanli_r_compile", request)
  if (is.null(stanc_js_ctx$compilers)) stanc_js_ctx$compilers <- list()
  stanc_js_ctx$compilers[[engine]] <- compile
  compile
}

# QuickJS runs on R's own C stack and checks its depth against a limit that
# it fixes once, when the context is created: stack_size bytes below the
# stack pointer at that moment. With stack_size = 0 there is no check, so a
# model that nests deeply enough, such as a long else-if chain, overflows the
# C stack and kills the R session. The limit is set from the free stack that
# R reports, less a reserve for the C code that runs between QuickJS's checks.
# It then lies a fixed distance above the end of the stack, wherever R calls
# the compiler from, and an overflow becomes a JavaScript error that R reports.
# When R does not know its stack size, QuickJS keeps its own 1 MB default.
quickjs_stack_reserve <- 1024 * 1024

quickjs_stack_size <- function(info = Cstack_info(),
                               reserve = quickjs_stack_reserve) {
  size <- unname(info["size"])
  used <- unname(info["current"])
  if (is.na(size) || is.na(used)) return(NULL)
  free <- size - used
  # Never 0, which means no limit at all. QuickJSR takes a C int.
  min(max(1, if (free > 2 * reserve) free - reserve else floor(free / 2)),
      .Machine$integer.max)
}

# Running out of stack reaches R as one of these: stanc3's internal-error
# report, the bare OCaml exception when it escapes that handler, or the
# engine's own error when the JavaScript wrapper itself overflows. Each one
# starts the message, after the wrapper's "stanli_compile: " or
# "stanli_compile_model: " prefix or the "JavaScript Exception:" line that
# QuickJSR puts before an engine error, so that an ordinary error that quotes
# such text from the model does not match.
js_stack_overflow_patterns <- paste0(
  "^(stanli_compile(_model)?: |JavaScript Exception:\\s*)?", c(
  "([0-9]+,)?Internal compiler error:\\s*Stack overflow",
  "[0-9]+,Stack_overflow,-?[0-9]+",
  paste0("(RangeError|InternalError): (Maximum call stack size exceeded|",
         "too much recursion|stack overflow)")))

is_js_stack_overflow <- function(message) {
  any(vapply(js_stack_overflow_patterns, grepl, logical(1), x = message,
             perl = TRUE))
}

js_stack_overflow_error <- function(engine) {
  limit <- stanc_js_ctx$stack_size[[engine]]
  paste0(
    "the JavaScript Stan compiler (", engine, ") ran out of stack space ",
    "while compiling this model",
    if (!is.null(limit)) sprintf(" (limit %.1f MB)", limit / 2^20),
    ". This happens when statements or expressions nest very deeply, such ",
    "as a long chain of else-if branches. Compile it with a stanli runtime ",
    "that embeds the compiler (see stanli_install()), or reduce the nesting, ",
    "for example by splitting the chain into separate if statements.")
}

# Raises the error for a failed JavaScript compilation. `condition` is the
# error that the engine itself raised, if any. An overflow, or any engine
# error, can leave the compiler's state half updated, so drop_compiler() is
# called and the next compilation starts from a fresh context. An ordinary
# error that the compiler reports keeps the context.
fail_js_compile <- function(message, engine, drop_compiler, condition = NULL) {
  overflow <- is_js_stack_overflow(message)
  if (overflow || !is.null(condition)) drop_compiler()
  if (overflow) stop(js_stack_overflow_error(engine), call. = FALSE)
  if (!is.null(condition)) stop(condition)
  stop(message, call. = FALSE)
}

# The path of the bundled stanc.js, or an error when it is missing.
require_stanc_js <- function() {
  js <- stanc_js_path()
  if (!nzchar(js) || !file.exists(js))
    stop("the bundled stanc.js is missing from the installed package",
         call. = FALSE)
  js
}

# The QuickJS limit stays where the context was created. If R later calls
# the compiler from deeper in its stack than the limit less this margin (or
# less half the limit, when the limit is small), the context is rebuilt
# there. A call made past the limit fails at once, and QuickJSR 1.11 then
# crashes R while it converts that error, because it copies the message
# without checking for NULL. On Linux a few nested R closures already take
# about 80 KB of C stack.
quickjs_call_margin <- 512 * 1024

# TRUE when the stack in use has passed stack_end, the deepest point from
# which a QuickJS context's compiler may still be called.
quickjs_past_limit <- function(stack_end, info = Cstack_info()) {
  used <- unname(info["current"])
  !is.null(stack_end) && !is.na(used) && used > stack_end
}

# One context per engine per session: loading 3.0 MB of JavaScript takes a
# moment and the compiler is stateless afterwards.
js_compiler <- function(engine = NULL) {
  if (is.null(engine)) engine <- default_js_engine()
  cached <- stanc_js_ctx$compilers[[engine]]
  if (!is.null(cached) && !quickjs_past_limit(attr(cached, "stack_end")))
    return(cached)
  js <- require_stanc_js()
  stack_end <- NULL
  ctx <- if (identical(engine, "V8")) V8::v8() else {
    stack_size <- quickjs_stack_size()
    if (is.null(stanc_js_ctx$stack_size)) stanc_js_ctx$stack_size <- list()
    stanc_js_ctx$stack_size[[engine]] <- stack_size
    used <- unname(Cstack_info()["current"])
    if (!is.null(stack_size) && !is.na(used))
      stack_end <- used + stack_size -
        min(quickjs_call_margin, stack_size / 2)
    QuickJSR::JSContext$new(stack_size = stack_size)
  }
  ctx$source(js)
  compile <- js_compiler_init(engine, ctx)
  if (!is.null(stack_end)) {
    attr(compile, "stack_end") <- stack_end
    stanc_js_ctx$compilers[[engine]] <- compile
  }
  compile
}

# `engine` is for tests; by default the first installed engine is used.
mir_from_js <- function(code, name = "stanli_model", include_paths = character(),
                        file = NULL, engine = NULL, model_only = FALSE) {
  if (is.null(engine)) engine <- default_js_engine()
  # V8::v8() draws from R's random number generator to name the context.
  # Compiling a model must leave .Random.seed as it was, which
  # stanli_model(seed = NULL) checks, so both steps restore it.
  compile <- preserve_random_seed(js_compiler(engine))
  includes <- stan_include_sources(code, include_paths)
  # An empty list would become a JSON array.
  if (!length(includes)) includes <- structure(list(), names = character())
  request <- jsonlite::toJSON(
    list(src = enc2utf8(code),
         name = enc2utf8(name), includes = includes, named = !is.null(file),
         file = if (is.null(file)) "" else enc2utf8(file),
         model_only = isTRUE(model_only)),
    auto_unbox = TRUE)
  drop_compiler <- function() stanc_js_ctx$compilers[[engine]] <- NULL
  out <- preserve_random_seed(tryCatch(compile(as.character(request)),
    error = function(e)
      fail_js_compile(conditionMessage(e), engine, drop_compiler, e)))
  parsed <- jsonlite::fromJSON(out, simplifyVector = TRUE)
  if (!isTRUE(parsed$ok)) fail_js_compile(parsed$error, engine, drop_compiler)
  warn_compiler(parsed$warnings)
  parsed$result
}

# The stanli-compile executable beside the runtime, or NULL. It is only
# looked for there: its output is a versioned stanli/runtime contract, so an
# unrelated stanli-compile on PATH must not pair with this library.
# docs/stanli-compile.md describes the command line that mir_from_binary()
# uses, for builds that supply their own compiler.
# Not under webR: there are no processes to run.
find_native_compiler <- function(
    sysname = Sys.info()[["sysname"]],
    runtime = runtime_file_in_use()) {
  if (identical(sysname, "Emscripten") || is.na(runtime)) return(NULL)
  suffix <- if (identical(sysname, "Windows")) ".exe" else ""
  portable <- file.path(dirname(runtime), paste0("stanli-compile", suffix))
  if (file.exists(portable) && !dir.exists(portable)) portable else NULL
}

# Read compiler output as explicit UTF-8 bytes. Captured system2 output is
# otherwise converted through the native Windows locale before R sees it.
read_compiler_output <- function(path) {
  size <- file.info(path)$size
  if (is.na(size) || size == 0) return("")
  value <- rawToChar(readBin(path, "raw", n = size))
  Encoding(value) <- "UTF-8"
  # The Windows compiler writes CRLF line endings.
  gsub("\r\n", "\n", value, fixed = TRUE)
}

write_utf8_file <- function(path, value) {
  con <- file(path, open = "wb")
  tryCatch(
    writeBin(charToRaw(enc2utf8(value)), con),
    finally = close(con))
}

js_string_literal <- function(value) {
  encodeString(enc2utf8(value), quote = "'")
}

# The compiler prints every error of its own to stderr, so a failure with
# empty stderr means that the program did not run to completion.
silent_compiler_failure <- function(compiler, status, r_warnings) {
  status <- as.integer(status)
  shown_status <- if (length(status) == 1L && !is.na(status))
    as.character(status) else "unknown"
  paste0(
    "stanc failed: the Stan compiler exited with status ", shown_status,
    " and printed no error message.\n",
    "Compiler: ", compiler, "\n",
    if (length(r_warnings))
      paste0("R reported: ", paste(r_warnings, collapse = "\n"), "\n"),
    if (identical(status, 127L))
      "Status 127 means that R could not run the program.\n",
    "The compiler prints an error for every problem that it finds, so this ",
    "means that the program did not start or was stopped before it ",
    "finished.\n",
    "To fix this:\n",
    "1. In a fresh R session, run stanli::stanli_install(overwrite = TRUE) ",
    "to download the runtime again.\n",
    "2. If it still fails, check whether security or antivirus software on ",
    "this machine blocked or removed ", compiler, ", and allow it.")
}

mir_from_binary <- function(compiler, code, run_stanc = system2,
                            include_paths = character(),
                            file = NULL, model_only = FALSE) {
  work <- tempfile("stanli-compile-")
  if (!dir.create(work))
    stop("could not create a temporary compiler directory", call. = FALSE)
  on.exit(unlink(work, recursive = TRUE, force = TRUE), add = TRUE)

  source <- file.path(work, "model.stan")
  write_utf8_file(source, code)

  stdout_file <- file.path(work, "stdout")
  stderr_file <- file.path(work, "stderr")
  messages_file <- file.path(work, "messages.json")
  include_args <- as.vector(rbind(rep("--include-path", length(include_paths)),
                                  shQuote(include_paths)))
  name_args <- if (is.null(file)) character() else c("--filename", shQuote(file))
  args <- c(if (isTRUE(model_only)) "--model-only", name_args, include_args,
            "--messages-json", shQuote(messages_file), shQuote(source))
  r_warnings <- character()
  status <- tryCatch(
    withCallingHandlers(
      run_stanc(compiler, args, stdout = stdout_file, stderr = stderr_file),
      warning = function(w) {
        r_warnings <<- c(r_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }),
    error = function(e) {
      stop("could not run the bundled Stan compiler: ", conditionMessage(e),
           call. = FALSE)
    })
  out <- read_compiler_output(stdout_file)
  diagnostics <- read_compiler_output(stderr_file)
  if (!identical(as.integer(status), 0L) || !nzchar(out)) {
    if (nzchar(diagnostics))
      stop("stanc failed:\n", diagnostics, call. = FALSE)
    stop(silent_compiler_failure(compiler, status, r_warnings), call. = FALSE)
  }
  messages <- jsonlite::fromJSON(read_compiler_output(messages_file),
                                 simplifyVector = TRUE)
  warn_compiler(as.character(messages$warnings))
  out
}

# The webR path. Source and MIR travel through the shared Emscripten
# filesystem rather than through eval_js values: the MIR of a real model
# is megabytes, a file path survives any marshalling limit, and neither
# string ever needs escaping into a JavaScript literal.
# The support package is reached by computed name and deliberately not declared
# in Suggests: the ordinary R package also named `webr` is unrelated (its
# 17-dependency install once broke the macOS and Windows check runners), while
# webR's host support package is supplied by webR itself. The sysname guard
# keeps the unrelated package from being touched on a native machine.
webr_eval_js <- function() {
  if (!identical(Sys.info()[["sysname"]], "Emscripten")) return(NULL)
  pkg <- "webr"
  if (!requireNamespace(pkg, quietly = TRUE)) return(NULL)
  f <- get0("eval_js", envir = asNamespace(pkg))
  if (is.function(f)) f else NULL
}

mir_from_webr <- function(eval_js, code, name = "stanli_model",
                          include_paths = character(),
                          file = NULL, model_only = FALSE) {
  if (is.null(stanc_js_ctx$webr_loaded)) {
    js <- require_stanc_js()
    eval_js(paste(readLines(js, warn = FALSE), collapse = "\n"))
    stanc_js_ctx$webr_loaded <- TRUE
  }
  src <- tempfile(fileext = ".stan")
  mirf <- tempfile(fileext = ".mir")
  on.exit(unlink(c(src, mirf)), add = TRUE)
  write_utf8_file(src, code)
  includes <- stan_include_sources(code, include_paths)
  # Keep the existing file transport for potentially large source mappings too.
  incfiles <- character()
  on.exit(unlink(incfiles), add = TRUE)
  include_js <- vapply(names(includes), function(name) {
    path <- tempfile(fileext = ".stan")
    incfiles <<- c(incfiles, path)
    write_utf8_file(path, includes[[name]])
    sprintf("includes[%s] = Module.FS.readFile(%s, {encoding: 'utf8'});",
            js_string_literal(name), js_string_literal(path))
  }, character(1))
  drop_compiler <- function() stanc_js_ctx$webr_loaded <- NULL
  # The script leaves __stanli_invoke()'s outcome in globalThis.__stanli_webr
  # and returns whether compilation failed; the error and each warning are
  # then read as separate values, since eval_js converts only scalars. The
  # core travels with every script, so no earlier evaluation is assumed.
  # After an overflow, or an error that eval_js() raises, the compiler is
  # loaded again before the next compilation.
  failed <- tryCatch(eval_js(sprintf("(function () {
    %s
    var src = Module.FS.readFile(%s, {encoding: 'utf8'});
    var includes = Object.create(null);
    %s
    var o = __stanli_invoke(%s, src, includes, %s, %s);
    if (o.ok) {
      try {
        Module.FS.writeFile(%s, o.result);
      } catch (e) {
        o = {ok: false, error: 'stanli_compile: could not write the MIR: ' +
                               String(e)};
      }
    }
    o.result = null;
    globalThis.__stanli_webr = o;
    return !o.ok;
  })()", js_compile_core, js_string_literal(src),
    paste(include_js, collapse = "\n"), js_string_literal(name),
    if (is.null(file)) "null" else js_string_literal(file),
    if (isTRUE(model_only)) "true" else "false",
    js_string_literal(mirf))), error = function(e)
      fail_js_compile(conditionMessage(e), "webR", drop_compiler, e))
  # V8 hands every value back as a string, webR as the R scalar.
  if (isTRUE(as.logical(failed)))
    fail_js_compile(eval_js("globalThis.__stanli_webr.error"), "webR",
                    drop_compiler)
  n <- as.integer(eval_js("globalThis.__stanli_webr.warnings.length"))
  warn_compiler(vapply(seq_len(n) - 1L, function(i)
    eval_js(sprintf("globalThis.__stanli_webr.warnings[%d]", i)),
    character(1)))
  read_compiler_output(mirf)
}

stanc_mir <- function(code, include_paths = character(),
                      file = NULL, model_only = FALSE) {
  compiler <- find_native_compiler()
  if (!is.null(compiler))
    return(mir_from_binary(compiler, code, include_paths = include_paths,
                           file = file, model_only = model_only))
  ejs <- webr_eval_js()
  if (!is.null(ejs))
    return(mir_from_webr(ejs, code, include_paths = include_paths,
                         file = file, model_only = model_only))
  mir_from_js(code, include_paths = include_paths, file = file,
              model_only = model_only)
}
