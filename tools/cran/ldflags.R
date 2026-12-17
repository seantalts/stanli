# Prints the libraries that stanli.so links: SUNDIALS from StanHeaders'
# prebuilt static library, then RcppParallel's TBB. SUNDIALS comes from
# StanHeaders rather than from objects compiled here so that its printing
# (stderr, sprintf) is not among this package's symbols.
#
# On Unix, configure substitutes the output into src/Makevars, so the path is
# quoted and may contain spaces. On Windows, src/Makevars.win runs this in
# backticks, where the shell would keep quotes literally, so the path is
# printed unquoted in its short form, which has no spaces.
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
if (.Platform[["OS.type"]] == "windows") {
  lib <- utils::shortPathName(lib)
} else {
  lib <- shQuote(lib)
}
cat(lib, "")
# On Linux this prints nothing: RcppParallel's .onLoad loads its libtbb with
# local = FALSE, and NAMESPACE imports RcppParallel, so TBB's symbols are
# global before R loads stanli.so.
RcppParallel::RcppParallelLibs()
