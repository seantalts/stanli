<!-- DRAFT for maintainer review. Nothing has been submitted. The numbers
come from checks of one tarball built by tools/build_cran_tarball.py; check
them again on the tarball that is actually submitted. -->

## Submission

This is a new submission.

stanli compiles and samples Stan models without a C++ toolchain. The source
package builds the Stan Math runtime into `stanli.so`, so the package works
offline after installation. The bundled `inst/js/stanc.js` (the stanc3 Stan
compiler) compiles models in QuickJSR, or in V8 when V8 is installed.

## Test environments

* macOS 26 (arm64), R 4.6.1, Apple clang 21: `R CMD check --as-cran`.
* Ubuntu 24.04 (x86_64), R 4.3.3, GCC 13.3: `R CMD check --as-cran`.
* Not yet run: win-builder (R-release and R-devel), the macOS builder, and
  the package's own GitHub Actions check of this tarball on Windows.

## R CMD check results

macOS: 0 errors | 0 warnings | 1 note. Linux: 0 errors | 0 warnings | 5 notes.

* New submission. `Additional_repositories` lists the r-universe repositories
  of two suggested packages, cmdstanr and nutpieR. The tests use them only
  when they are installed.
* Installed size (Linux only). With R's default `-g -O2`, `libs/stanli.so` is
  859 MB, almost all of it debug information; on macOS the installed package
  is 25.6 MB. The library holds Stan Math's compiled functions and their
  gradients. `R CMD INSTALL --strip` (`strip --strip-unneeded`) reduces the
  Linux library to about 20 MB.
* The other three Linux notes come from the test machine, not the package:
  suggested packages that were not installed there, "unable to verify current
  time", and `-mno-omit-leaf-frame-pointer`, which is in Ubuntu's own R
  compile flags.

## Notes on the package

* Build cost. A serial install on Linux with GCC 13.3 and `-g -O2` took
  1,191 s on a 32-core x86_64 machine; rstanarm 2.32.2 took 721 s on the
  same machine with the same flags. The package compiles 114 C++ and 6 C
  sources. The largest compiler process used 3.12 GiB, less than rstanarm's
  largest (3.38 GiB), and the link 1.88 GiB with GNU ld. With `make -j12`
  the install took 145 s.
* Bundled headers. The package needs a newer Stan Math than StanHeaders
  ships, so `src/include/` holds the pinned Stan Math and Stan headers that its
  sources include. It also holds the Eigen headers from the copy that Stan
  Math pins, not RcppEigen's: in the Eigen 5.0.1 release, `setZero()` fills
  matrices of Stan's autodiff type with `memset`, which leaves them invalid,
  and Stan Math's copy of Eigen has a patch for this. The staged copy of
  Eigen's `DisableStupidWarnings.h` has its diagnostic-suppressing pragmas
  commented out, as RcppEigen's has. As with RcppEigen, GCC prints
  `-Wignored-attributes` warnings from Eigen's SSE headers during the
  install.
* Licenses of bundled code. The package's own code is BSD 3-Clause, and
  `License: BSD_3_clause + file LICENSE` covers it. As in RcppEigen, a
  `Copyright` field points to `inst/COPYRIGHTS`. That file lists, for each
  bundled library, its copyright holders, license and license text in
  `inst/licenses/`. The Eigen headers are under the MPL 2.0, which applies to
  each file and allows them in a larger work under other terms. A few of
  them carry third-party code under Apache 2.0, BSD, MINPACK and other
  permissive notices, and `inst/COPYRIGHTS` names each of these files. It
  also names the Eigen files that Stan Math's copy and this package change.
  `Authors@R` lists Eigen's two main authors, Gael Guennebaud and Benoit
  Jacob, as copyright holders, and one entry for the other Eigen
  contributors, whom `inst/COPYRIGHTS` names.
* `inst/js/stanc.js` is JavaScript that js_of_ocaml generated from the OCaml
  source of stanc3, the Stan compiler, as StanHeaders' `stanc.js` is.
  `inst/js/stanc.js.src` records the stanc3 repository and revision, the
  OCaml, dune and js_of_ocaml versions, and the file's SHA-256. The README
  section "Bundled compiler" describes how to rebuild it.
* Nothing is downloaded at installation or at load. `stanli_install()`
  downloads an optional faster runtime (a compiled library from the package's
  GitHub releases) only when the user calls it.
* Linking. SUNDIALS comes from StanHeaders (`lib/libStanHeaders.a`, or
  `StanHeaders.dll` on Windows, as rstan's models link it), TBB from
  RcppParallel and Boost from BH.
* `SystemRequirements: C++20`: one bundled header library (walnutpie) uses
  concepts.
