# The JavaScript engines installed here, in the order that stanli tries them.
installed_js_engines <- function() {
  Filter(function(pkg) requireNamespace(pkg, quietly = TRUE), c("V8", "QuickJSR"))
}

# For tests that run the bundled stanc.js through whichever engine is found.
# STANLI_REQUIRE_JS=1 turns a missing engine or stanc.js into a failure.
skip_without_js_compiler <- function(
    engines = installed_js_engines(),
    js_path = stanli:::stanc_js_path()) {
  require_js <- identical(Sys.getenv("STANLI_REQUIRE_JS"), "1")
  if (!length(engines)) {
    if (require_js)
      stop("STANLI_REQUIRE_JS=1 but neither V8 nor QuickJSR is installed")
    skip("neither V8 nor QuickJSR is installed")
  }
  if (!nzchar(js_path) || !file.exists(js_path)) {
    if (require_js)
      stop("STANLI_REQUIRE_JS=1 but stanc.js is not in this installation")
    skip("stanc.js is not in this installation")
  }
  invisible()
}

# A JavaScript context with nothing loaded. eval() runs code in the global
# scope and returns the value of its last expression.
bare_js_context <- function(engine) {
  if (identical(engine, "V8")) {
    ctx <- V8::v8()
    return(list(ctx = ctx, eval = function(code) ctx$eval(code)))
  }
  ctx <- QuickJSR::JSContext$new(stack_size = stanli:::quickjs_stack_size())
  list(ctx = ctx, eval = function(code) ctx$call("eval", code))
}

# Makes ctx the session's compiler for engine. Returns the function that
# puts back the compilers that were cached before.
use_js_compiler <- function(engine, ctx) {
  state <- stanli:::stanc_js_ctx
  old <- state$compilers
  stanli:::js_compiler_init(engine, ctx)
  function() state$compilers <- old
}
