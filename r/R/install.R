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
stanli_runtime_release <- "v0.40.0"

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

#' Where the stanli runtime lives
#'
#' The path is taken from `STANLI_RUNTIME` when that is set (which is how
#' a local build is used), then from a runtime bundled into the
#' package (wasm builds bundle one at build time, since a browser cannot
#' download it), and from the user cache directory otherwise. The cache
#' path includes the release the package pins, so a runtime downloaded by
#' an older version of the package is never picked up by a newer one.
#' When that release's runtime is not in the cache but one installed by
#' `stanli_install("dev")` is, the dev runtime is used.
#'
#' @return A file path, which may not exist yet.
#' @export
stanli_runtime_path <- function() {
  from_env <- Sys.getenv("STANLI_RUNTIME", "")
  if (nzchar(from_env)) return(from_env)
  bundled <- system.file("runtime", runtime_filename(), package = "stanli")
  if (nzchar(bundled)) return(bundled)
  pinned <- file.path(runtime_cache_dir(), runtime_filename())
  dev <- file.path(runtime_cache_dir("dev"), runtime_filename())
  if (!file.exists(pinned) && file.exists(dev)) dev else pinned
}

#' Is the stanli runtime available?
#' @return `TRUE` when the runtime library is present, or when this build of
#'   the package has a built-in runtime.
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
#' The runtime is chosen once per session, when the package loads. When the
#' built-in runtime is in use, attaching the package at an interactive prompt
#' prints a note about [stanli_install()] once per session;
#' `options(stanli.quiet_runtime_hint = TRUE)` hides it.
#'
#' @return A list with
#'   * `mode`: `"builtin"` for the runtime compiled into the package,
#'     `"external"` for a runtime library loaded from `path`, or `"none"`
#'     when no runtime could be loaded.
#'   * `path`: the library that was loaded, or `NA` for the built-in runtime.
#'   * `build_id`: the runtime's build id (see [stanli_build_id()]), or `NA`.
#'   * `builtin_available`: whether this build of the package has a built-in
#'     runtime.
#'   * `note`: why a runtime file was not used, or `NA`.
#' @export
stanli_runtime_info <- function() {
  failed <- tryCatch({ load_runtime(); NA_character_ },
                     error = function(e) conditionMessage(e))
  bridge <- .Call("stanli_bridge_info")
  mode <- bridge$mode
  list(mode = mode,
       path = bridge$path,
       build_id = if (identical(mode, "none")) NA_character_
                  else .Call("stanli_r_build_id"),
       builtin_available = builtin_runtime(),
       note = if (!is.na(failed)) failed
              else if (is.null(native_state$note)) NA_character_
              else native_state$note)
}

#' Download the stanli runtime
#'
#' Fetches the prebuilt runtime for this platform into the user cache
#' directory. This is a one-time step for each release. The download is a
#' compressed archive of about 10 to 20 MB, which unpacks to a library of
#' about 25 to 50 MB, depending on the platform.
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
#'   ABI check will accept. Only that release's runtime is found by
#'   [stanli_runtime_path()]; to run a different build, set
#'   `STANLI_RUNTIME`. `"dev"` fetches the runtime built from the commit
#'   that the package was installed from, for a package installed from
#'   the main branch on GitHub. A package without a recorded commit gets
#'   the newest dev runtime. The runtime for a commit appears about an
#'   hour after the commit lands on main, and only the newest one is
#'   kept. Installing the dev runtime removes the release runtime from
#'   the cache, and installing a release removes the dev runtime, so the
#'   one installed last is used.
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
  dev <- identical(version, "dev")
  # Every dev runtime shares one directory, and the tag file in it says
  # which commit's runtime is there.
  tag <- if (dev) dev_release_tag(quiet = quiet) else version
  dest_dir <- runtime_cache_dir(version)
  dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  dest <- file.path(dest_dir, runtime_filename())
  tag_file <- file.path(dest_dir, "tag")
  pinned <- file.path(runtime_cache_dir(), runtime_filename())
  if (file.exists(dest) && !overwrite &&
      (!dev || (identical(installed_dev_tag(), tag) && !file.exists(pinned)))) {
    if (!quiet) message("stanli runtime already at ", dest)
    return(invisible(dest))
  }
  # Windows cannot delete or replace a DLL that this session has loaded,
  # and loading stanli loads the cached runtime, so clearing the cache has
  # to happen before stanli is loaded.
  if (dev && on_windows() && external_runtime_loaded() &&
      !nzchar(Sys.getenv("STANLI_RUNTIME")) &&
      (file.exists(pinned) || file.exists(dest)))
    stop("this R session has loaded a stanli runtime, which Windows does ",
         "not let stanli_install() replace. Restart R and, before loading ",
         "stanli, run\n  unlink(tools::R_user_dir(\"stanli\", \"cache\"), ",
         "recursive = TRUE)\n  stanli::stanli_install(\"dev\")", call. = FALSE)
  asset <- runtime_asset()
  base <- "https://github.com/seantalts/stanli/releases"
  url <- file.path(base, "download", tag, asset)
  tmp <- tempfile(fileext = ".tar.gz")
  on.exit(unlink(tmp), add = TRUE)
  tryCatch(
    download_runtime(url, tmp, quiet),
    error = function(e) {
      stop(download_failure_message(url, tag, asset, conditionMessage(e),
                                    release_published(base, tag)),
           call. = FALSE)
    })
  # download.file() reports some failures through a non-zero status
  # rather than a condition, and a proxy or an error page can arrive as
  # a small file with status 0. Both would reach untar() as garbage.
  if (!file.exists(tmp) || file.size(tmp) < 1e6)
    stop("the download from ", url, " is not a runtime archive (",
         if (file.exists(tmp)) file.size(tmp) else 0, " bytes). ",
         "If this platform has no release asset, build from source and ",
         "point STANLI_RUNTIME at the result.", call. = FALSE)
  # The dev directory holds an older commit's files, which a new archive
  # may not overwrite.
  if (dev) {
    unlink(dest_dir, recursive = TRUE)
    dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  }
  utils::untar(tmp, exdir = dest_dir)
  if (!file.exists(dest))
    stop("the downloaded archive did not contain ", runtime_filename(),
         call. = FALSE)
  if (dev) writeLines(tag, tag_file)
  # Runtimes for other releases, and the unversioned file that packages
  # before 0.9.3 wrote, are tens of MB each of cache that nothing looks
  # for now.
  # The pinned release's runtime goes too once dev is installed, since
  # stanli_runtime_path() would prefer it.
  root <- tools::R_user_dir("stanli", "cache")
  unlink(file.path(root, runtime_filename()))
  stale <- setdiff(list.dirs(root, recursive = FALSE),
                   c(dest_dir, if (!dev) runtime_cache_dir()))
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
      note <- commit_mismatch_note()
      if (!quiet && !is.null(note)) message(note)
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

# TRUE when this session loaded a runtime file, which Windows then locks.
external_runtime_loaded <- function()
  identical(.Call("stanli_bridge_info")$mode, "external")

# The runtime file this session uses or will load: NA once the built-in
# runtime is in use, so that nothing beside a file that was passed over, such
# as its stanli-compile, is used either.
runtime_file_in_use <- function() {
  bridge <- .Call("stanli_bridge_info")
  switch(bridge$mode,
         external = bridge$path,
         builtin = NA_character_,
         stanli_runtime_path())
}

on_windows <- function() .Platform$OS.type == "windows"

installed_dev_tag <- function() {
  path <- file.path(runtime_cache_dir("dev"), "tag")
  if (file.exists(path)) readLines(path, n = 1, warn = FALSE) else NA_character_
}

github_releases_json <- function() {
  api <- "https://api.github.com/repos/seantalts/stanli/releases?per_page=100"
  paste(readLines(api, warn = FALSE), collapse = "\n")
}

# The dev release for the commit the package was installed from. Without a
# recorded commit, the newest one: GitHub lists releases newest first, and
# lists drafts only to the repository's owners.
dev_release_tag <- function(sha = installed_commit(), quiet = FALSE) {
  if (!is.na(sha)) return(paste0("dev-", substr(sha, 1, 12)))
  json <- tryCatch(github_releases_json(), error = function(e)
    stop("could not list stanli's releases on GitHub to find a development ",
         "runtime: ", conditionMessage(e), call. = FALSE))
  tag <- first_dev_tag(json)
  if (is.na(tag))
    stop("GitHub lists no development runtime for stanli. Install a release ",
         "with stanli_install() instead.", call. = FALSE)
  if (!quiet)
    message("this package does not record the commit it was installed from; ",
            "using the newest development runtime, ", tag)
  tag
}

first_dev_tag <- function(json) {
  found <- regmatches(json, regexec('"tag_name"\\s*:\\s*"(dev-[0-9a-f]{12})"',
                                    json))[[1]]
  if (length(found) == 2) found[2] else NA_character_
}

# The newest published dev release, or NA when GitHub cannot be asked.
newest_dev_tag <- function() {
  tryCatch(first_dev_tag(github_releases_json()),
           error = function(e) NA_character_)
}

# TRUE when the release page exists, FALSE when GitHub answers 404 for it,
# NA when that cannot be told (offline, a proxy, an old R).
release_published <- function(base, version) {
  status <- tryCatch(
    attr(curlGetHeaders(paste0(base, "/tag/", version)), "status"),
    error = function(e) NA_integer_)
  if (identical(status, 200L)) TRUE else if (identical(status, 404L)) FALSE else NA
}

download_failure_message <- function(url, version, asset, reason,
                                     release_found,
                                     paired = identical(version,
                                                        stanli_runtime_release),
                                     newest_dev = newest_dev_tag()) {
  if (isFALSE(release_found) && startsWith(version, "dev-")) {
    newest <- if (is.na(newest_dev)) NA_character_ else substring(newest_dev, 5)
    return(paste0(
      "the stanli runtime for commit ", substring(version, 5), " is not ",
      "published. Only the newest commit on main that has a runtime keeps ",
      "it, and a commit's runtime appears about an hour after the commit ",
      "lands on main.\n",
      if (!is.na(newest)) paste0(
        "The newest runtime is for commit ", newest, ". To use it, install ",
        "the package from that commit and run stanli_install(\"dev\") again:\n",
        "  remotes::install_github(\"seantalts/stanli@", newest,
        "\", subdir = \"r\")\n")
      else paste0(
        "Reinstall the package from main and run stanli_install(\"dev\") ",
        "again once that commit's runtime is published:\n",
        "  remotes::install_github(\"seantalts/stanli\", subdir = \"r\")\n"),
      "Or install the latest release instead:\n",
      "  remotes::install_github(\"seantalts/stanli@*release\", subdir = \"r\")\n",
      "  stanli::stanli_install()"))
  }
  if (isFALSE(release_found))
    return(paste0(
      "stanli release ", version, " is not published on GitHub, so its ",
      "runtime cannot be downloaded. ",
      if (paired) paste0(
        "This R package pairs with it, which happens when the package was ",
        "installed from a commit while that release was being built. "),
      "Install the latest published release with ",
      "remotes::install_github(\"seantalts/stanli@*release\", subdir = \"r\") ",
      "and run stanli_install() again, or wait until ", version,
      " is published."))
  if (isTRUE(release_found))
    return(paste0(
      "stanli release ", version, " has no ", asset, " for this platform. ",
      "Build the runtime from source and point STANLI_RUNTIME at the result."))
  paste0("could not download the stanli runtime from ", url, ": ", reason,
         "\nCheck the network connection and try again. If this platform ",
         "has no release asset, build the runtime from source and point ",
         "STANLI_RUNTIME at the result.")
}

# remotes and pak record the commit that install_github() installed.
installed_commit <- function() {
  sha <- utils::packageDescription("stanli", fields = "RemoteSha")
  if (is.character(sha) && grepl("^[0-9a-f]{40}$", sha)) sha else NA_character_
}

runtime_commit <- function(build_id = tryCatch(stanli_build_id(),
                                               error = function(e) "")) {
  m <- regmatches(build_id, regexec("^abi[0-9]+-([0-9a-f]{12})-", build_id))[[1]]
  if (length(m) == 2) m[2] else NA_character_
}

# The runtime compiles the model as well as running it. A package installed
# from a commit after a release still gets that release's runtime, which
# lacks anything merged since.
commit_mismatch_note <- function(package = installed_commit(),
                                 runtime = runtime_commit()) {
  if (is.na(package) || is.na(runtime) || startsWith(package, runtime))
    return(NULL)
  paste0("This R package was installed from commit ", substr(package, 1, 12),
         ", but the runtime, which compiles and runs the model, was built ",
         "from commit ", runtime, ". Changes merged after that runtime are ",
         "not in it. To get a package and runtime from the same release, run ",
         "remotes::install_github(\"seantalts/stanli@*release\", ",
         "subdir = \"r\") and then stanli_install(overwrite = TRUE).")
}

with_commit_note <- function(expr, note = commit_mismatch_note()) {
  if (is.null(note)) return(expr)
  tryCatch(expr, error = function(e)
    stop(conditionMessage(e), "\n", note, call. = FALSE))
}

native_state <- new.env(parent = emptyenv())

# FNV-1a 64-bit hash of the ordered CallEntries (name, NUL, uint32le arity)
# in r/src/init.c. Verified against the live DLL and AST walker in
# tests/testthat/test-native-routines.R.
bridge_schema_id <- "179197e49e4ce524"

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

# When the package is attached at an interactive prompt and uses the built-in
# runtime, once per session, so that scripts and R CMD check never see it.
runtime_hint <- function(interactive = base::interactive(),
                         mode = .Call("stanli_bridge_info")$mode) {
  if (!interactive || !identical(mode, "builtin") ||
      isTRUE(native_state$hinted) ||
      isTRUE(getOption("stanli.quiet_runtime_hint")))
    return(invisible(FALSE))
  native_state$hinted <- TRUE
  packageStartupMessage(
    "stanli is using the runtime built into the package. ",
    "stanli_install() downloads the prebuilt runtime, which is used from the ",
    "next session on. Set options(stanli.quiet_runtime_hint = TRUE) to hide ",
    "this note.")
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

.onAttach <- function(libname, pkgname) {
  runtime_hint()
}

#' Does this build report CmdStan's `lp__` exactly?
#' @return Always `TRUE`: every build reproduces CmdStan's `lp__` exactly.
#' @export
stanli_exact_lp <- function() {
  load_runtime()
  .Call("stanli_r_exact_lp")
}

#' Can this build run chains in parallel threads?
#' @return `TRUE` when the runtime was built with thread support.
#' @export
stanli_thread_safe <- function() {
  load_runtime()
  .Call("stanli_r_thread_safe")
}
