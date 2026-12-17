# Prints the libraries that src/Makevars links into stanli.so: SUNDIALS from
# StanHeaders' prebuilt static library, then RcppParallel's TBB. SUNDIALS
# comes from StanHeaders rather than from objects compiled here so that its
# printing (stderr, sprintf) is not among this package's symbols.
lib <- ""
if (nzchar(.Platform[["r_arch"]])) {
  lib <- system.file("lib", .Platform[["r_arch"]], "libStanHeaders.a",
                     package = "StanHeaders")
}
if (!nzchar(lib)) {
  lib <- system.file("lib", "libStanHeaders.a", package = "StanHeaders")
}
if (!nzchar(lib)) {
  stop("StanHeaders does not provide lib/libStanHeaders.a", call. = FALSE)
}
# Unquoted: Makevars runs this in backticks, and the shell does not remove
# quotes from the output of a command substitution. On Windows the short
# form of the path has no spaces.
if (.Platform[["OS.type"]] == "windows") lib <- utils::shortPathName(lib)
cat(lib, "")
# On Linux this prints nothing: RcppParallel's .onLoad loads its libtbb with
# local = FALSE, and NAMESPACE imports RcppParallel, so TBB's symbols are
# global before R loads stanli.so.
RcppParallel::RcppParallelLibs()
