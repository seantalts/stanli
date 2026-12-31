## Submission

This is a new submission.

stanli compiles and samples Stan models without a C++ toolchain. The source
package builds the Stan Math runtime — including the native `veclift` JIT on
ARM64 and x86-64 (falling back to the direct IR walker on other CPUs) —
into `stanli.so`, so the package works completely offline after installation.
The bundled `inst/js/stanc.js` (the stanc3 Stan compiler) compiles models in
QuickJSR, or in V8 when V8 is installed.

## Test environments

* macOS 26 (arm64), R 4.6.1, Apple clang 21.0.0: `R CMD check --as-cran
  --no-manual --no-vignettes` (with examples), `testthat.R` `46.7 s` wall
  (`3417` PASS) under CRAN's 2-core cap, 0 errors | 0 warnings | 1 note
  (`New submission`).
* Ubuntu 24.04 (x86_64), R 4.3.3, GCC 13.3.0: serial `R CMD INSTALL`
  (`MAKEFLAGS=-j1`, R's default `-g -O2`) measured directly on the staged
  tarball (`10m 37.2s` / `637.2 s`, peak RSS `1.80 GiB` / `1,845.0 MiB`,
  `0` warnings from `stanli`), and `R CMD check --as-cran` (`testthat.R`
  `3298` PASS, CPU:elapsed `1.03`).
* 3-OS GitHub Actions `R CMD check --as-cran` (`ubuntu-latest` release/devel,
  `macos-latest`, `windows-latest` Rtools45), win-builder (R-release and
  R-devel), and mac-builder: run on the final `0.46.0` tarball prior to
  submission.

## R CMD check results

macOS (arm64, `--as-cran --no-manual --no-vignettes`): 0 errors |
0 warnings | 1 note.

* New submission. `Additional_repositories` lists the r-universe repository
  of the suggested package cmdstanr. The tests use it only when installed.
* Installed size. On macOS arm64 the installed package is ~18.6 MB
  (`libs/` 15.5 MB, `js/` 2.6 MB). On Linux with R's default `-g -O2`,
  `R CMD INSTALL --strip` (`strip --strip-unneeded`) reduces `libs/stanli.so`
  to `12.82 MiB` (including the built-in native `veclift` JIT).

## Notes on the package

* Source package size. The staged tarball is `2.87 MiB` (`967` files,
  longest path 75 characters), including the native `veclift` JIT library
  and bundled `inst/js/stanc.js` (2.69 MB).
* Zero bundled Eigen and zero `stan/math/rev/` includes. The package links
  directly to CRAN's `RcppEigen` (`>= 0.3.4.0.0`) with 0 bundled Eigen
  headers (only Stan Math's single wrapper header
  `src/include/stan/math/prim/fun/Eigen.hpp`). None of the runtime translation
  units include `stan/math/rev/`.
* Build cost. On Linux x86_64 (GCC 13.3.0, R's default `-g -O2`), a
  serial install (`MAKEFLAGS=-j1`) of this staged tarball took `10m 37.2s`
  (`637.2 s`) with peak RSS `1.80 GiB` (`1,845.0 MiB`) and `0` warnings from
  `stanli` — faster and smaller in memory than rstanarm 2.32.2 (`721 s`,
  `3.38 GiB`) on the same flags. The staged package compiles 76 C++
  (unity-bundled) and 13 C sources (89 total: 4 fixed-length N_Vector wrappers
  plus the minimal 9-file SUNDIALS ARKODE ERKStep subset).
* Warnings. Under `-O2 -Wall -Wpedantic -Wsign-compare`, staged C/C++ sources
  compile with 0 errors and 0 warnings on Apple clang 21.0.0 and GCC (under
  `-Wall -Wextra`, the no-op `STAN_SUNDIALS_FPRINTF` macro in staged ARKODE
  copies can emit benign `-Wunused-*` notices).
* Bundled headers. The package needs a newer Stan Math than StanHeaders
  ships, so `src/include/` holds the pinned Stan Math (`438` files, trimmed
  from 946), Stan (36 files), and RapidJSON (24 files) headers that its
  sources include.
* Licenses of bundled code. The package's own code is BSD 3-Clause, and
  `License: BSD_3_clause + file LICENSE` covers it. A `Copyright` field points
  to `inst/COPYRIGHTS`, which lists the copyright holders, licenses, and
  license texts in `inst/licenses/` for the bundled Stan Math, Stan,
  RapidJSON, SUNDIALS, FDLIBM, and walnutpie code.
* `inst/js/stanc.js` (2.69 MB) is JavaScript that js_of_ocaml generated from
  the OCaml source of stanc3, the Stan compiler, as StanHeaders' `stanc.js`
  is. `inst/js/stanc.js.src` records the stanc3 repository and revision, the
  OCaml, dune and js_of_ocaml versions, and the file's SHA-256. The README
  section "Bundled compiler" describes how to rebuild it.
* Zero download code. The package contains no runtime download code at all;
  nothing is downloaded at installation, at load, or by any exported function.
* Linking. `LinkingTo: BH (>= 1.87.0-1), RcppEigen (>= 0.3.4.0.0),
  RcppParallel (>= 6.2.0), StanHeaders (>= 2.32.5)`. CVODES, IDAS, KINSOL, and
  core SUNDIALS come from StanHeaders (`lib/libStanHeaders.a`, or
  `StanHeaders.dll` on Windows, as rstan's models link them); the minimal ARKODE
  ERKStep headers and 9 C sources (absent from StanHeaders 2.39.2) are staged
  under `src/sundials/` with CRAN-forbidden stdio neutralized and compiled with
  `$(C_VISIBILITY)`. Eigen comes from RcppEigen, TBB from RcppParallel, and
  Boost from BH.
* `SystemRequirements: C++20`: one bundled header library (walnutpie) uses
  concepts.
