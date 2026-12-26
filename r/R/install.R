# Finding and loading the runtime.
#
# The stanli runtime is a shared library containing Stan Math and every density
# kernel. Prebuilt R-universe binaries and the CRAN source package compile the
# runtime directly into the package itself (with the native veclift JIT on
# ARM64 and x86-64 and the portable interpreter on other CPUs), so the package
# works offline with nothing downloaded.
#
# External runtimes can still be loaded explicitly via the STANLI_RUNTIME
# environment variable (used by CI and local developer builds) or from an
# inst/runtime/ bundle packaged inside the R install (e.g., webR).

runtime_filename <- function() {
  switch(Sys.info()[["sysname"]],
         Darwin = "libstanli.dylib",
         Windows = "stanli.dll",
         "libstanli.so")
}

#' @keywords internal
#' @noRd
stanli_runtime_path <- function() {
  from_env <- Sys.getenv("STANLI_RUNTIME", "")
  if (nzchar(from_env)) return(from_env)
  system.file("runtime", runtime_filename(), package = "stanli")
}

#' Is the stanli runtime available?
#' @return `TRUE` when the runtime library is present, or when this build of
#'   the package has a built-in runtime.
#' @examples
#' stanli_available()
#' @export
stanli_available <- function() {
  p <- stanli_runtime_path()
  builtin_runtime() || (nzchar(p) && file.exists(p))
}

# Whether this build compiles the runtime into the package (the CRAN source
# package and R-universe binaries do).
builtin_runtime <- function() isTRUE(.Call("stanli_bridge_info")$builtin)

#' Which stanli runtime this session uses
#'
#' Prebuilt R-universe binaries and the CRAN build of stanli compile a runtime
#' into the package, which needs nothing downloaded. On ARM64 and x86-64 its
#' JIT compiler turns models into machine code; on other CPUs it runs them on
#' stanli's portable interpreter. When `STANLI_RUNTIME` names a runtime file,
#' or when a build packages a library under `inst/runtime/`, a new R session
#' loads that file instead.
#'
#' The runtime is chosen once per session, when the package loads.
#'
#' @return A list with
#'   * `available`: whether a runtime is loaded (`mode != "none"`).
#'   * `mode`: `"builtin"` for the runtime compiled into the package,
#'     `"external"` for a runtime library loaded from `path`, or `"none"`
#'     when no runtime could be loaded.
#'   * `path`: the library that was loaded, or `NA` for the built-in runtime.
#'   * `build_id`: the runtime's build id (the string a BridgeStan client's
#'     model payload must carry; see [bridgestan_data()]), or `NA`.
#'   * `thread_safe`: whether the loaded runtime supports parallel threads,
#'     or `NA` when no runtime could be loaded.
#'   * `builtin_available`: whether this build of the package has a built-in
#'     runtime.
#'   * `note`: why a runtime file was not used, or `NA`.
#' @examples
#' stanli_runtime_info()
#' @export
stanli_runtime_info <- function() {
  failed <- tryCatch({ load_runtime(); NA_character_ },
                     error = function(e) conditionMessage(e))
  bridge <- .Call("stanli_bridge_info")
  mode <- bridge$mode
  available <- !identical(mode, "none")
  list(available = available,
       mode = mode,
       path = bridge$path,
       build_id = if (available) .Call("stanli_r_build_id") else NA_character_,
       thread_safe = if (available) isTRUE(.Call("stanli_r_thread_safe")) else NA,
       builtin_available = builtin_runtime(),
       note = if (!is.na(failed)) failed
              else if (is.null(native_state$note)) NA_character_
              else native_state$note)
}

# TRUE once this session has chosen a runtime, built-in or loaded from a file.
runtime_loaded <- function() .Call("stanli_bridge_loaded")

native_state <- new.env(parent = emptyenv())

# FNV-1a 64-bit hash of the ordered CallEntries (name, NUL, uint32le arity)
# in r/src/init.c. Verified against the live DLL and AST walker in
# tests/testthat/test-native-routines.R.
bridge_schema_id <- "37550b3c1b17cdb2"

# Updating stanli while it is loaded can leave R code from the new install
# calling compiled code from the old one, which fails with "not resolved
# from current namespace" or calls a routine with the wrong arity. Compare
# the compiled CallEntries schema hash once in O(1) instead of scanning the
# namespace.
check_native_routines <- function(
    schema_id = tryCatch(.Call("stanli_bridge_schema_id"),
                         error = function(e) NA_character_)) {
  if (identical(schema_id, bridge_schema_id)) return(invisible(TRUE))
  found <- if (is.character(schema_id) && length(schema_id) == 1L &&
               !is.na(schema_id) && nzchar(schema_id)) schema_id else "none"
  stop("stanli's R code and its compiled code come from different ",
       "installs (expected bridge schema ", bridge_schema_id, ", got ", found,
       "). This happens when stanli is updated while it is loaded. ",
       "Please restart R; if the error persists, reinstall stanli.",
       call. = FALSE)
}

# Bind the C ABI. Idempotent: the bridge returns immediately once loaded.
# A runtime file at `path` comes first. Without one, or when it does not load,
# a build with a built-in runtime uses that.
load_runtime <- function(path = stanli_runtime_path()) {
  if (!isTRUE(native_state$checked)) {
    check_native_routines()
    native_state$checked <- TRUE
  }
  if (.Call("stanli_bridge_loaded")) return(invisible(TRUE))
  builtin <- builtin_runtime()
  if (nzchar(path) && file.exists(path)) {
    err <- .Call("stanli_bridge_load", normalizePath(path))
    if (!nzchar(err)) return(invisible(TRUE))
    if (!builtin) stop("could not load the stanli runtime: ", err,
                       call. = FALSE)
    native_state$note <- paste0("could not load the stanli runtime at ", path,
                                ": ", err)
    warning(native_state$note, "\nUsing the built-in runtime instead.",
            call. = FALSE)
  } else if (!builtin) {
    stop("the stanli runtime is not available. Set STANLI_RUNTIME to a ",
         "locally built library, or install stanli from CRAN or R-universe.",
         call. = FALSE)
  } else if (nzchar(Sys.getenv("STANLI_RUNTIME"))) {
    native_state$note <- paste0("STANLI_RUNTIME names ", path,
                                ", which does not exist")
  }
  err <- .Call("stanli_bridge_load_builtin")
  if (nzchar(err)) stop("could not load the stanli runtime: ", err,
                        call. = FALSE)
  invisible(TRUE)
}

.onLoad <- function(libname, pkgname) {
  register_shinystan_hook()
  register_stanfit_hook()
  # Load the runtime now, quietly, when a runtime file happens to be there or
  # one is built in. Code that reads a fit, such as summary(), calls into the
  # runtime without loading it first.
  p <- stanli_runtime_path()
  if ((nzchar(p) && file.exists(p)) || builtin_runtime()) {
    try(load_runtime(p), silent = TRUE)
  }
}

#' @keywords internal
#' @noRd
stanli_thread_safe <- function() {
  load_runtime()
  .Call("stanli_r_thread_safe")
}
