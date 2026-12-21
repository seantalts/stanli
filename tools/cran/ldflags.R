# Prints the libraries that stanli.so links: SUNDIALS from StanHeaders, then
# RcppParallel's TBB. SUNDIALS comes from StanHeaders rather than from objects
# compiled here so that its printing (stderr, sprintf) is not among this
# package's symbols.
#
# On Unix, StanHeaders installs SUNDIALS as the static lib/libStanHeaders.a.
# On Windows it installs only libs/<arch>/StanHeaders.dll, which exports
# SUNDIALS, and stanli.dll links to that DLL as rstan's models do (-L...
# -lStanHeaders). NAMESPACE imports StanHeaders, so R loads StanHeaders.dll
# before stanli.dll, and Windows resolves stanli.dll's imports from it.
#
# On Unix, configure substitutes the output into src/Makevars, so a path is
# quoted and may contain spaces. On Windows, src/Makevars.win runs this in
# backticks, where the shell would keep quotes literally, so a path is
# printed unquoted in its short form, which has no spaces.
windows <- .Platform[["OS.type"]] == "windows"
arch <- .Platform[["r_arch"]]
build_path <- function(path) {
  if (windows) chartr("\\", "/", utils::shortPathName(path)) else shQuote(path)
}
lib <- ""
if (nzchar(arch)) {
  lib <- system.file("lib", arch, "libStanHeaders.a", package = "StanHeaders")
}
if (!nzchar(lib)) {
  lib <- system.file("lib", "libStanHeaders.a", package = "StanHeaders")
}
if (nzchar(lib)) {
  cat(build_path(lib), "")
} else if (windows && nzchar(dll <- system.file("libs", arch, "StanHeaders.dll",
                                                package = "StanHeaders"))) {
  cat(paste0("-L", build_path(dirname(dll))), "-lStanHeaders ")
} else {
  stop("StanHeaders provides neither lib/libStanHeaders.a nor, on Windows, ",
       "libs/StanHeaders.dll", call. = FALSE)
}
# On Linux this prints nothing: RcppParallel's .onLoad loads its libtbb with
# local = FALSE, and NAMESPACE imports RcppParallel, so TBB's symbols are
# global before R loads stanli.so. Emscripten (webR) builds single-threaded
# without TBB (configure undefines STAN_THREADS).
if (!grepl("emscripten", R.version[["os"]], fixed = TRUE)) {
  RcppParallel::RcppParallelLibs()
}
