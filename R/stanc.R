# Getting transformed MIR out of stanc3, three ways.
#
# The runtime usually embeds stanc3 -- the released library links the
# OCaml compiler in, so `stanli_model(code = ...)` hands the source
# straight to it and none of this runs.
#
# When it does not (a source build without embedding), native hosts use the
# same compiler built to JavaScript and run through V8, or through QuickJSR
# when V8 is not installed. js_of_ocaml turns the OCaml into one 3.0 MB file
# with no toolchain or platform-specific binary, and the same artifact can
# execute inside webR. CI checks that this generated file comes from the exact
# configured stanc3 source revision, and the R tests compile both valid and
# invalid models through it on every supported host.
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

# Look up one #include target requested by stanc.js within include_paths.
# Matches stanc3/CmdStan relative path semantics (including "../" traversal
# relative to dirname(file) or an entry of include_paths), while continuing to
# reject absolute Unix or Windows drive/UNC paths. WebR's __stanli_webr_lookup
# keeps its stricter Emscripten VFS prefix-containment check. Returns NULL when
# absent or rejected so stanc3 reports the missing include with source location.
lookup_include_file <- function(name, include_paths) {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name))
    return(NULL)
  if (!length(include_paths)) return(NULL)
  # Reject absolute Unix or Windows drive/UNC paths.
  if (startsWith(name, "/") || grepl("^([A-Za-z]:|\\\\\\\\)", name))
    return(NULL)
  for (directory in include_paths) {
    root <- normalizePath(directory, winslash = "/", mustWork = FALSE)
    if (!nzchar(root) || !dir.exists(root)) next
    candidate <- paste0(root, "/", name)
    if (!file.exists(candidate) || dir.exists(candidate)) next
    resolved <- normalizePath(candidate, winslash = "/", mustWork = FALSE)
    source <- tryCatch(read_utf8_file(resolved), error = function(e) NULL)
    if (!is.null(source)) return(source)
  }
  NULL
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
       "compiler or the V8 or QuickJSR package for the bundled JavaScript ",
       "compiler.",
       call. = FALSE)
}

# __stanli_invoke() calls the stanli_compile() export, or stanli_compile_model()
# when modelOnly is true, looked up on every call, and returns
# {ok, result, warnings} or {ok: false, error}. When syncLookup is a function,
# it is passed straight through so stanc3 resolves all #include directives in a
# single pass; otherwise an empty map is passed. It is ES5 so that every engine
# runs it; the V8/QuickJSR and webR adapters below differ only in how they
# supply syncLookup and carry the request/outcome.
js_compile_core <- "function __stanli_invoke(name, src, file, modelOnly,
                                          syncLookup) {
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
  var includeArg = typeof syncLookup === 'function' ? syncLookup
                                                    : Object.create(null);
  try {
    var r = file === null ? compile(name, src, includeArg)
                          : compile(name, src, includeArg, file);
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

# Synchronous Module.FS-backed #include resolver installed once alongside
# js_compile_core in webR. Enforces the same non-absolute path and canonical
# prefix-containment checks as lookup_include_file() with zero temp-file copies.
js_webr_core <- paste0(js_compile_core, "
function __stanli_webr_lookup(includePaths) {
  if (!includePaths || !includePaths.length) return null;
  var roots = [];
  for (var i = 0; i < includePaths.length; i++) {
    try {
      var st = Module.FS.stat(includePaths[i]);
      if (st && Module.FS.isDir(st.mode)) {
        roots.push(Module.FS.lookupPath(includePaths[i], {follow: true}).path);
      }
    } catch (e) {}
  }
  return function (name) {
    if (typeof name !== 'string' || !name.length) return null;
    if (name.charAt(0) === '/' || /^([A-Za-z]:|\\\\\\\\)/.test(name)) return null;
    for (var i = 0; i < roots.length; i++) {
      var root = roots[i];
      var prefix = root.charAt(root.length - 1) === '/' ? root : root + '/';
      var resolved;
      try {
        resolved = Module.FS.lookupPath(prefix + name, {follow: true}).path;
        var st = Module.FS.stat(resolved);
        if (!st || Module.FS.isDir(st.mode)) continue;
      } catch (e) {
        continue;
      }
      if (resolved.indexOf(prefix) !== 0) continue;
      try {
        return Module.FS.readFile(resolved, {encoding: 'utf8'});
      } catch (e) {
        continue;
      }
    }
    return null;
  };
}")

# Passes small options metadata as JSON (avoiding engine-specific R<->JS
# conversion differences for booleans, NULLs, and vectors), while passing the
# potentially large Stan source and MIR strings directly to avoid escaping and
# JSON-parsing megabytes of text on every compile.
js_compile_wrapper <- paste0("globalThis.__stanli_r_src = null;
globalThis.__stanli_r_mir = null;
globalThis.__stanli_r_take_mir = function () {
  var s = globalThis.__stanli_r_mir;
  globalThis.__stanli_r_mir = null;
  return s;
};
globalThis.__stanli_r_compile = (function () {
", js_compile_core, "
  return function (request, srcArg) {
    var src = typeof srcArg === 'string' ? srcArg : globalThis.__stanli_r_src;
    globalThis.__stanli_r_src = null;
    globalThis.__stanli_r_mir = null;
    var q = JSON.parse(request);
    var syncLookup = null;
    if (q.sync_lookup === true) {
      if (typeof globalThis.__stanli_r_lookup === 'function') {
        syncLookup = globalThis.__stanli_r_lookup;
      } else if (q.v8_lookup_token !== undefined && q.v8_lookup_token !== null &&
                 typeof console !== 'undefined' && console.r &&
                 typeof console.r.call === 'function') {
        var token = q.v8_lookup_token;
        syncLookup = function (fname) {
          var r = console.r.call('stanli:::v8_lookup_include',
                                 {token: token, name: fname});
          return r && r.found && r.found[0] ? r.source[0] : null;
        };
      }
    }
    var out = __stanli_invoke(q.name, src,
                              q.named ? q.file : null,
                              q.model_only === true,
                              syncLookup);
    if (!out.ok) return JSON.stringify(out);
    globalThis.__stanli_r_mir = out.result;
    return JSON.stringify({ok: true, warnings: out.warnings});
  };
})();")

# Bounded in-session LRU cache for compiled MIR (no #include files only).
# Avoids re-running stanc.js when the same Stan source is compiled repeatedly
# with different data (e.g., SBC, cross-validation, sensitivity sweeps).
mir_cache_new <- function(max_entries = 16L, max_bytes = 8L * 1024L * 1024L) {
  env <- new.env(parent = emptyenv())
  env$entries <- list()
  env$bytes <- 0
  env$max_entries <- as.integer(max_entries)
  env$max_bytes <- as.numeric(max_bytes)
  env
}

mir_cache_get <- function(cache, key) {
  if (is.null(cache) || !length(cache$entries)) return(NULL)
  for (i in seq_along(cache$entries)) {
    entry <- cache$entries[[i]]
    if (identical(entry$key, key)) {
      if (i > 1L) {
        cache$entries <- c(list(entry), cache$entries[-i])
      }
      return(entry)
    }
  }
  NULL
}

mir_cache_put <- function(cache, key, mir, warnings) {
  if (is.null(cache)) return(invisible(NULL))
  bytes <- nchar(mir, type = "bytes")
  if (is.na(bytes) || bytes > cache$max_bytes) return(invisible(NULL))
  entries <- cache$entries
  for (i in seq_along(entries)) {
    if (identical(entries[[i]]$key, key)) {
      cache$bytes <- cache$bytes - entries[[i]]$bytes
      entries <- entries[-i]
      break
    }
  }
  entry <- list(key = key, mir = mir, warnings = warnings, bytes = bytes)
  entries <- c(list(entry), entries)
  total <- cache$bytes + bytes
  while (length(entries) > cache$max_entries ||
         (length(entries) > 1L && total > cache$max_bytes)) {
    n <- length(entries)
    total <- total - entries[[n]]$bytes
    entries <- entries[-n]
  }
  cache$entries <- entries
  cache$bytes <- total
  invisible(NULL)
}

# V8's console.r.call() resolves names in the global environment, so active
# per-call lookup closures are parked here under a monotonic integer token
# (never touching .Random.seed) and removed on exit.
v8_lookup_include <- function(token, name) {
  fn <- stanc_js_ctx$v8_lookups[[as.character(token)]]
  if (!is.function(fn)) return(list(found = FALSE))
  source <- fn(as.character(name))
  if (is.null(source)) list(found = FALSE)
  else list(found = TRUE, source = enc2utf8(source))
}

# Defines the wrapper in ctx, a context of the given engine, and caches the
# function that calls it as the session's compiler for that engine.
js_compiler_init <- function(engine, ctx) {
  if (identical(engine, "V8")) {
    ctx$eval(js_compile_wrapper)
    compile <- function(request, src) ctx$call("__stanli_r_compile", request, src)
    attr(compile, "take_mir") <- function() ctx$eval("__stanli_r_take_mir()")
  } else {
    ctx$source(code = js_compile_wrapper)
    compile <- function(request, src) {
      ctx$assign("__stanli_r_src", src)
      on.exit(tryCatch(ctx$assign("__stanli_r_src", NULL),
                       error = function(e) NULL), add = TRUE)
      ctx$call("__stanli_r_compile", request)
    }
    attr(compile, "take_mir") <- function() ctx$call("__stanli_r_take_mir")
    attr(compile, "set_lookup") <- function(fn) ctx$assign("__stanli_r_lookup", fn)
  }
  attr(compile, "engine") <- engine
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
    "that embeds the compiler (via STANLI_RUNTIME), or reduce the nesting, ",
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

js_engine_version <- function(engine) {
  if (!identical(engine, "V8")) return(NULL)
  ver <- tryCatch(V8::engine_info()$version, error = function(e) NULL)
  if (is.character(ver) && length(ver) == 1L && nzchar(ver) && !is.na(ver))
    ver else NULL
}

js_engine_init_error <- function(engine, message) {
  ver <- js_engine_version(engine)
  label <- if (is.null(ver)) engine else paste0(engine, " (version ", ver, ")")
  msg <- sub("\\.$", "", as.character(message)[1L])
  advice <- if (identical(engine, "V8")) {
    " Update the V8 package/system library or use QuickJSR instead."
  } else {
    ""
  }
  paste0("failed to initialize the JavaScript Stan compiler using ",
         label, ": ", msg, ".", advice)
}

# Trivial compilation run once per newly initialized engine context to confirm
# that the runtime both parses and executes stanc.js and returns valid MIR.
js_init_probe_code <- "parameters { real x; } model { x ~ normal(0, 1); }"

is_transient_js_init_error <- function(message) {
  msg <- as.character(message)[1L]
  is_js_stack_overflow(msg) ||
    grepl("out of memory|memory allocation|cannot allocate|allocation failed|interrupted|timed? out",
          msg, ignore.case = TRUE)
}

js_has_object_has_own <- function(engine, ctx) {
  expr <- 'typeof Object.hasOwn === "function"'
  ok <- tryCatch(
    if (identical(engine, "V8")) ctx$eval(expr) else ctx$call("eval", expr),
    error = function(e) NULL
  )
  isTRUE(ok) || identical(tolower(as.character(ok)), "true")
}

js_compiler_load <- function(engine, js) {
  stack_end <- NULL
  old_stack_size <- stanc_js_ctx$stack_size[[engine]]
  loaded <- FALSE
  on.exit({
    if (!loaded) {
      stanc_js_ctx$compilers[[engine]] <- NULL
      if (is.null(stanc_js_ctx$stack_size)) stanc_js_ctx$stack_size <- list()
      stanc_js_ctx$stack_size[[engine]] <- old_stack_size
    }
  }, add = TRUE)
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
  probe_req <- jsonlite::toJSON(
    list(name = "stanli_probe", named = FALSE, file = "",
         model_only = FALSE, sync_lookup = FALSE, v8_lookup_token = NULL),
    auto_unbox = TRUE
  )
  take_mir <- attr(compile, "take_mir")
  probe_err <- tryCatch({
    probe_out <- if (is.function(take_mir)) {
      compile(as.character(probe_req), js_init_probe_code)
    } else {
      compile(as.character(probe_req))
    }
    probe_parsed <- jsonlite::fromJSON(probe_out, simplifyVector = TRUE)
    if (!isTRUE(probe_parsed$ok)) stop(probe_parsed$error, call. = FALSE)
    probe_mir <- if (is.function(take_mir)) take_mir() else probe_parsed$result
    if (!is.character(probe_mir) || length(probe_mir) != 1L ||
        is.na(probe_mir) || !startsWith(probe_mir, "STANLI6:")) {
      stop("JavaScript compiler probe did not return valid MIR", call. = FALSE)
    }
    NULL
  }, error = function(e) conditionMessage(e))
  if (!is.null(probe_err)) {
    has_own <- js_has_object_has_own(engine, ctx)
    if (identical(has_own, FALSE) &&
        !grepl("Object\\.hasOwn", probe_err)) {
      probe_err <- paste0(
        probe_err, " (runtime does not support Object.hasOwn / ES2022)"
      )
    }
    stop(probe_err, call. = FALSE)
  }
  attr(compile, "engine") <- engine
  attr(compile, "mir_cache") <- mir_cache_new()
  if (!is.null(stack_end)) {
    attr(compile, "stack_end") <- stack_end
  }
  stanc_js_ctx$compilers[[engine]] <- compile
  loaded <- TRUE
  compile
}

# One context per engine per session: loading 3.0 MB of JavaScript takes a
# moment and the compiler is stateless afterwards. When engine is NULL, walk
# installed js_engines in preference order, remembering engines with permanent
# initialization incompatibilities so they are probed at most once per session
# while allowing transient stack/resource failures to be retried later.
js_compiler <- function(engine = NULL) {
  if (!is.null(engine)) {
    cached <- stanc_js_ctx$compilers[[engine]]
    if (!is.null(cached) && !quickjs_past_limit(attr(cached, "stack_end")))
      return(cached)
    js <- require_stanc_js()
    return(tryCatch(
      js_compiler_load(engine, js),
      error = function(e)
        stop(js_engine_init_error(engine, conditionMessage(e)), call. = FALSE)
    ))
  }
  installed <- Filter(function(pkg) requireNamespace(pkg, quietly = TRUE),
                      js_engines)
  unusable <- stanc_js_ctx$unusable_engines
  if (is.null(unusable)) unusable <- character()
  candidates <- setdiff(installed, unusable)
  if (length(candidates)) {
    first <- candidates[[1L]]
    cached <- stanc_js_ctx$compilers[[first]]
    if (!is.null(cached) && !quickjs_past_limit(attr(cached, "stack_end")))
      return(cached)
  }
  js <- require_stanc_js()
  if (!length(candidates)) {
    if (!length(installed)) default_js_engine()
    stop("no usable JavaScript engine is available for the bundled stanc.js ",
         "(failed earlier in this session: ",
         paste(unusable, collapse = ", "), "). ",
         "Update the V8 package/system library or use QuickJSR instead.",
         call. = FALSE)
  }
  errors <- character()
  for (i in seq_along(candidates)) {
    cand <- candidates[[i]]
    cached <- stanc_js_ctx$compilers[[cand]]
    if (!is.null(cached) && !quickjs_past_limit(attr(cached, "stack_end")))
      return(cached)
    res <- tryCatch(
      js_compiler_load(cand, js),
      error = function(e)
        structure(conditionMessage(e), class = "stanli_js_init_error")
    )
    if (!inherits(res, "stanli_js_init_error")) return(res)
    raw_msg <- unclass(res)
    errors <- c(errors, js_engine_init_error(cand, raw_msg))
    if (i < length(candidates) && !is_transient_js_init_error(raw_msg)) {
      stanc_js_ctx$unusable_engines <- unique(
        c(stanc_js_ctx$unusable_engines, cand))
    }
  }
  stop(paste(errors, collapse = "\n"), call. = FALSE)
}

# `engine` is for tests; by default the first installed usable engine is used.
mir_from_js <- function(code, name = "stanli_model", include_paths = character(),
                        file = NULL, engine = NULL, model_only = FALSE) {
  # V8::v8() draws from R's random number generator to name the context.
  # Compiling a model must leave .Random.seed as it was, which
  # stanli_model(seed = NULL) checks, so both steps restore it.
  compile <- preserve_random_seed(js_compiler(engine))
  resolved_engine <- attr(compile, "engine")
  if (is.null(resolved_engine)) {
    resolved_engine <- if (is.null(engine)) default_js_engine() else engine
  }
  src_utf8 <- enc2utf8(code)
  name_utf8 <- enc2utf8(name)
  file_utf8 <- if (is.null(file)) NULL else enc2utf8(file)
  cache <- if (length(include_paths) == 0L) attr(compile, "mir_cache") else NULL
  cache_key <- if (!is.null(cache)) {
    list(code = src_utf8, name = name_utf8, file = file_utf8,
         model_only = isTRUE(model_only))
  }
  if (!is.null(cache_key)) {
    hit <- mir_cache_get(cache, cache_key)
    if (!is.null(hit)) {
      warn_compiler(hit$warnings)
      return(hit$mir)
    }
  }
  sync_lookup <- FALSE
  v8_lookup_token <- NULL
  if (length(include_paths) > 0L) {
    lookup_fn <- function(fname) lookup_include_file(as.character(fname), include_paths)
    set_lookup <- attr(compile, "set_lookup")
    if (is.function(set_lookup)) {
      set_lookup(lookup_fn)
      on.exit(tryCatch(set_lookup(NULL), error = function(e) NULL), add = TRUE)
      sync_lookup <- TRUE
    } else if (identical(resolved_engine, "V8")) {
      if (is.null(stanc_js_ctx$v8_lookups)) stanc_js_ctx$v8_lookups <- list()
      seq_id <- if (is.null(stanc_js_ctx$v8_lookup_seq)) 1L else
        stanc_js_ctx$v8_lookup_seq + 1L
      stanc_js_ctx$v8_lookup_seq <- seq_id
      v8_lookup_token <- as.character(seq_id)
      stanc_js_ctx$v8_lookups[[v8_lookup_token]] <- lookup_fn
      on.exit(stanc_js_ctx$v8_lookups[[v8_lookup_token]] <- NULL, add = TRUE)
      sync_lookup <- TRUE
    }
  }
  drop_compiler <- function() stanc_js_ctx$compilers[[resolved_engine]] <- NULL
  take_mir <- attr(compile, "take_mir")
  req_fields <- list(name = name_utf8, named = !is.null(file_utf8),
                     file = if (is.null(file_utf8)) "" else file_utf8,
                     model_only = isTRUE(model_only),
                     sync_lookup = sync_lookup,
                     v8_lookup_token = v8_lookup_token)
  if (!is.function(take_mir)) req_fields$src <- src_utf8
  request <- jsonlite::toJSON(req_fields, auto_unbox = TRUE)
  out <- preserve_random_seed(tryCatch(
    if (is.function(take_mir)) compile(as.character(request), src_utf8)
    else compile(as.character(request)),
    error = function(e)
      fail_js_compile(conditionMessage(e), resolved_engine, drop_compiler, e)))
  parsed <- jsonlite::fromJSON(out, simplifyVector = TRUE)
  if (!isTRUE(parsed$ok))
    fail_js_compile(parsed$error, resolved_engine, drop_compiler)
  mir <- if (is.function(take_mir)) {
    preserve_random_seed(tryCatch(take_mir(),
      error = function(e)
        fail_js_compile(conditionMessage(e), resolved_engine, drop_compiler, e)))
  } else {
    parsed$result
  }
  if (!is.character(mir) || length(mir) != 1L || is.na(mir))
    fail_js_compile("JavaScript compiler returned no MIR", resolved_engine,
                    drop_compiler)
  if (!is.null(cache_key))
    mir_cache_put(cache, cache_key, mir, parsed$warnings)
  warn_compiler(parsed$warnings)
  mir
}

# Read compiler output as explicit UTF-8 bytes (used by the webR path).
read_compiler_output <- function(path) {
  size <- file.info(path)$size
  if (is.na(size) || size == 0) return("")
  value <- rawToChar(readBin(path, "raw", n = size))
  Encoding(value) <- "UTF-8"
  # Normalize CRLF line endings.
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
    eval_js(js_webr_core)
    stanc_js_ctx$webr_loaded <- TRUE
  }
  src <- tempfile(fileext = ".stan")
  mirf <- tempfile(fileext = ".mir")
  on.exit(unlink(c(src, mirf)), add = TRUE)
  write_utf8_file(src, code)
  drop_compiler <- function() stanc_js_ctx$webr_loaded <- NULL
  # The script leaves __stanli_invoke()'s outcome in globalThis.__stanli_webr
  # and returns whether compilation failed; the error and each warning are then
  # read as separate values, since eval_js converts only scalars. Includes are
  # resolved synchronously against Module.FS in a single compilation pass.
  # After an overflow, or an error that eval_js() raises, both stanc.js and
  # js_webr_core are loaded again before the next compilation.
  include_paths_js <- if (length(include_paths))
    paste0("[", paste(vapply(include_paths, js_string_literal, character(1)),
                      collapse = ", "), "]")
  else "[]"
  failed <- tryCatch(eval_js(sprintf("(function () {
    var src = Module.FS.readFile(%s, {encoding: 'utf8'});
    var syncLookup = __stanli_webr_lookup(%s);
    var o = __stanli_invoke(%s, src, %s, %s, syncLookup);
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
  })()", js_string_literal(src), include_paths_js, js_string_literal(name),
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
  ejs <- webr_eval_js()
  if (!is.null(ejs))
    return(mir_from_webr(ejs, code, include_paths = include_paths,
                         file = file, model_only = model_only))
  mir_from_js(code, include_paths = include_paths, file = file,
              model_only = model_only)
}
