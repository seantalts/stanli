# Finding and loading the runtime.
#
# The stanli runtime is a shared library containing stan-math and every density
# kernel. It is released separately so installing the small R bridge never
# rebuilds that C++ stack. The library is downloaded once into the user's cache
# directory, the way torch fetches libtorch.
#
# The CRAN source package also compiles the runtime into the package itself,
# with the native veclift JIT on ARM64 and x86-64 and the interpreter alone on
# other CPUs. That built-in runtime is used when no runtime file is found, so
# the package works offline with nothing downloaded. stanli_install() then
# fetches the prebuilt runtime as an optional upgrade, which the next session
# loads instead: it embeds the native stanc3 compiler and, on Apple silicon
# Macs, uses Apple Accelerate for BLAS.
#
# Nothing is downloaded without being asked. stanli_install() is
# explicit. In a build without a built-in runtime, everything else fails
# with a message telling the user to run it.

# The release this package was built against. NOT the package version:
# a package-only fix can bump the package without cutting a runtime release,
# and a default of "latest" would silently pair a pinned binding with a runtime
# that has moved. The release workflow asserts this equals the tag being cut,
# so bumping one without the other fails there rather than at a user's install.
stanli_runtime_release <- "v0.45.0"

runtime_filename <- function() {
  switch(Sys.info()[["sysname"]],
         Darwin = "libstanli.dylib",
         Windows = "stanli.dll",
         "libstanli.so")
}

# The asset name is built from R's own architecture, not the kernel's.
# The library is dlopen'd into the R process, so it has to match that
# process: an x86_64 R under Rosetta on an arm64 Mac needs the x86_64
# dylib. Both names are normalized because the same machine is spelled
# three ways across platforms -- "x86-64" on Windows, "aarch64" on Linux
# arm, "arm64" on macOS arm.
runtime_os <- function() tolower(Sys.info()[["sysname"]])

runtime_arch <- function() {
  a <- tolower(R.version$arch)
  if (grepl("^(x86[-_]64|amd64)$", a)) return("x86_64")
  if (grepl("^(aarch64|arm64)$", a)) return("arm64")
  a
}

runtime_asset <- function(os = runtime_os(), arch = runtime_arch()) {
  sprintf("stanli-runtime-%s-%s.tar.gz", os, arch)
}

# The cache is keyed by release so a package upgrade cannot keep loading
# the runtime a previous version downloaded (#220): the new pin names a
# directory that does not exist yet, stanli_available() turns FALSE, and
# every entry point already answers that with "run stanli_install()".
runtime_cache_dir <- function(version = stanli_runtime_release) {
  file.path(tools::R_user_dir("stanli", "cache"), version)
}

#' @keywords internal
#' @noRd
stanli_runtime_path <- function() {
  from_env <- Sys.getenv("STANLI_RUNTIME", "")
  if (nzchar(from_env)) return(from_env)
  bundled <- system.file("runtime", runtime_filename(), package = "stanli")
  if (nzchar(bundled)) return(bundled)
  pinned <- file.path(runtime_cache_dir(), runtime_filename())
  pinned
}

#' Is the stanli runtime available?
#' @return `TRUE` when the runtime library is present, or when this build of
#'   the package has a built-in runtime.
#' @examples
#' stanli_available()
#' @export
stanli_available <- function() {
  builtin_runtime() || file.exists(stanli_runtime_path())
}

# Whether this build compiles the runtime into the package (the CRAN source
# package does).
builtin_runtime <- function() isTRUE(.Call("stanli_bridge_info")$builtin)

#' Which stanli runtime this session uses
#'
#' The CRAN build of stanli compiles a runtime into the package, which needs
#' nothing downloaded. On ARM64 and x86-64 its JIT compiler turns models into
#' machine code; on other CPUs it runs them on stanli's portable interpreter.
#' [stanli_install()] downloads the prebuilt runtime; when it is installed, or
#' when `STANLI_RUNTIME` names a runtime file, a new R session loads that file
#' instead. Other builds have no built-in runtime and always load a file.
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

#' Download the stanli runtime
#'
#' Optionally fetches the standalone prebuilt runtime for this platform into
#' the user cache directory. Not needed for CRAN or R-universe installations,
#' which already compile the runtime into the package. The download is a
#' compressed archive of about 7 to 9 MB, which unpacks to a library of
#' about 17 to 23 MB, depending on the platform.
#'
#' The CRAN build of stanli compiles a runtime into the package, with the
#' native `veclift` JIT on ARM64 and x86-64, so it works offline without this
#' step. There the download is an optional upgrade: the prebuilt runtime
#' also embeds the native `stanc3` compiler, whereas the CRAN build compiles
#' models with the bundled JavaScript `stanc3` (`inst/js/stanc.js`), and on
#' Apple silicon Macs it uses Apple Accelerate for BLAS. R sessions started after the
#' download use it. [stanli_runtime_info()] tells which runtime is in use.
#'
#' @param version Release tag to fetch. Defaults to the release this
#'   version of the package was built against, which is the pairing its
#'   ABI check will accept. Only that release's runtime is loaded by
#'   default; to run a different build, set `STANLI_RUNTIME`.
#' @param quiet Passed to [utils::download.file()].
#' @param overwrite Re-download even if the runtime is already present.
#' @return The path it was installed to, invisibly.
#' @export
stanli_install <- function(version = stanli_runtime_release, quiet = FALSE,
                           overwrite = FALSE) {
  bundled <- system.file("runtime", runtime_filename(), package = "stanli")
  if (nzchar(bundled)) {
    if (!quiet) message("this build bundles its runtime at ", bundled)
    return(invisible(bundled))
  }
  if (identical(version, "latest"))
    stop("this package pairs with the ", stanli_runtime_release,
         " runtime and looks for no other; pass a release tag to fetch ",
         "one anyway, and point STANLI_RUNTIME at it to use it.",
         call. = FALSE)
  if (identical(version, "dev"))
    stop("stanli_install(\"dev\") has been retired. Install development ",
         "binaries from https://seantalts.r-universe.dev instead, or build ",
         "from source and point STANLI_RUNTIME at the result.", call. = FALSE)
  dest_dir <- runtime_cache_dir(version)
  dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  dest <- file.path(dest_dir, runtime_filename())
  if (file.exists(dest) && !overwrite) {
    if (!quiet) message("stanli runtime already at ", dest)
    return(invisible(dest))
  }
  asset <- runtime_asset()
  base <- "https://github.com/seantalts/stanli/releases"
  url <- file.path(base, "download", version, asset)
  tmp <- tempfile(fileext = ".tar.gz")
  on.exit(unlink(tmp), add = TRUE)
  tryCatch(
    download_runtime(url, tmp, quiet),
    error = function(e) {
      stop("could not download the stanli runtime from ", url, ": ",
           conditionMessage(e),
           "\nCheck the network connection and try again. If release ",
           version, " is unpublished or has no ", asset,
           " for this platform, build the runtime from source and point ",
           "STANLI_RUNTIME at the result.", call. = FALSE)
    })
  # download.file() reports some failures through a non-zero status
  # rather than a condition, and a proxy or an error page can arrive as
  # a small file with status 0. Both would reach untar() as garbage.
  if (!file.exists(tmp) || file.size(tmp) < 1e6)
    stop("the download from ", url, " is not a runtime archive (",
         if (file.exists(tmp)) file.size(tmp) else 0, " bytes). ",
         "If this platform has no release asset, build from source and ",
         "point STANLI_RUNTIME at the result.", call. = FALSE)
  utils::untar(tmp, exdir = dest_dir)
  if (!file.exists(dest))
    stop("the downloaded archive did not contain ", runtime_filename(),
         call. = FALSE)
  # Runtimes for other releases are tens of MB each of cache that nothing
  # looks for now.
  root <- tools::R_user_dir("stanli", "cache")
  stale <- setdiff(list.dirs(root, recursive = FALSE),
                   c(dest_dir, runtime_cache_dir()))
  unlink(stale, recursive = TRUE)
  if (!quiet) message("stanli runtime installed to ", dest)
  if (identical(dest, stanli_runtime_path())) {
    # A runtime that is already loaded, or the built-in one once a model
    # has used it, stays in use until R restarts.
    if (runtime_loaded()) {
      if (!quiet) message("a stanli runtime is already loaded in this ",
                          "session; restart R to use the one just installed")
    } else {
      load_runtime()
    }
  } else if (!quiet) {
    message("this package loads the ", stanli_runtime_release,
            " runtime; set STANLI_RUNTIME to use the one just installed")
  }
  invisible(dest)
}

download_runtime <- function(url, dest, quiet) {
  utils::download.file(url, dest, mode = "wb", quiet = quiet)
}

# TRUE once this session has chosen a runtime, built-in or loaded from a file.
runtime_loaded <- function() .Call("stanli_bridge_loaded")

native_state <- new.env(parent = emptyenv())

# FNV-1a 64-bit hash of the ordered CallEntries (name, NUL, uint32le arity)
# in r/src/init.c. Verified against the live DLL and AST walker in
# tests/testthat/test-native-routines.R.
bridge_schema_id <- "2adf244764b5596c"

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
  if (file.exists(path)) {
    err <- .Call("stanli_bridge_load", normalizePath(path))
    if (!nzchar(err)) return(invisible(TRUE))
    if (!builtin) stop("could not load the stanli runtime: ", err,
                       call. = FALSE)
    native_state$note <- paste0("could not load the stanli runtime at ", path,
                                ": ", err)
    warning(native_state$note, "\nUsing the built-in runtime instead.",
            call. = FALSE)
  } else if (!builtin) {
    stop("the stanli runtime is not installed. Run stanli_install() once, ",
         "or set STANLI_RUNTIME to a locally built library.", call. = FALSE)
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
  register_ecosystem_methods()
  register_stanfit_hook()
  # Load the runtime now, quietly, when a runtime file happens to be there or
  # one is built in; never download. Code that reads a fit, such as summary(),
  # calls into the runtime without loading it first.
  p <- stanli_runtime_path()
  if (file.exists(p) || builtin_runtime()) try(load_runtime(p), silent = TRUE)
}

#' @keywords internal
#' @noRd
stanli_exact_lp <- function() {
  load_runtime()
  .Call("stanli_r_exact_lp")
}

#' @keywords internal
#' @noRd
stanli_thread_safe <- function() {
  load_runtime()
  .Call("stanli_r_thread_safe")
}
