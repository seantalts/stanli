<!-- DRAFT for maintainer review. Nothing has been submitted. The numbers
come from checks of one tarball built by tools/build_cran_tarball.py; check
them again on the tarball that is actually submitted. -->

## Submission

This is a new submission.

stanli compiles and samples Stan models without a C++ toolchain. The source
package builds the Stan Math runtime — including the native `veclift` JIT on
ARM64 and x86-64 (falling back to the bytecode interpreter on other CPUs) —
into `stanli.so`, so the package works offline after installation. The bundled
`inst/js/stanc.js` (the stanc3 Stan compiler) compiles models in QuickJSR, or
in V8 when V8 is installed.

## Test environments

* macOS 26 (arm64), R 4.6.1, Apple clang 21.0.0: `R CMD check --as-cran
  --no-manual` with `STANLI_REQUIRE_RUNTIME=1` (local Mac lacks `pdflatex`),
  plus strict `-Wall -Wpedantic -Wsign-compare` audit across all 68 staged
  sources on Apple clang 21.0.0 and Homebrew GCC 16.1.0 (0 errors, 0 warnings).
* Ubuntu 24.04 (x86_64), R 4.3.3, GCC 13.3.0: serial `R CMD INSTALL`
  (`MAKEFLAGS=-j1`, R's default `-g -O2`) measured directly on this staged
  tarball (`709.3 s` / `11:49`, peak RSS **`1.84 GiB`** / `1,927,672 kB`,
  down `30%` from `2.62 GiB` in `0.40.0`).
* Not yet run on this tarball: 3-OS GitHub Actions `R CMD check --as-cran`
  (`ubuntu-latest` release/devel, `macos-latest`, `windows-latest` Rtools45),
  win-builder (R-release and R-devel), and mac-builder.

## R CMD check results

macOS (arm64, `--no-manual`, `STANLI_REQUIRE_RUNTIME=1`): 0 errors | 0 warnings
| 1 note.

* New submission. `Additional_repositories` lists the r-universe repositories
  of two suggested packages, cmdstanr and nutpieR. The tests use them only
  when they are installed.
* Installed size. On macOS arm64 the installed package is 16.9 MB
  (`libs/` 13.7 MB, `js/` 2.6 MB). On Linux with R's default `-g -O2`,
  unstripped `libs/stanli.so` is 546 MiB (572 MB, almost all debug information
  from `-g`; down from 859 MB previously), and `R CMD INSTALL --strip`
  (`strip --strip-unneeded`) reduces `libs/stanli.so` to 13.4 MiB (14.0 MB,
  including the built-in native `veclift` JIT).

## Notes on the package

* Source package size. The staged tarball is 2.84 MiB (2,973,408 bytes, 1,531
  files, longest path 88 characters), including the 25-file native `veclift`
  JIT library and bundled `inst/js/stanc.js` (2.77 MB).
* Zero bundled Eigen and zero `stan/math/rev/` includes. The package links
  directly to CRAN's `RcppEigen` (`>= 0.3.4.0.0`) with 0 bundled Eigen
  headers (only Stan Math's single wrapper header
  `src/include/stan/math/prim/fun/Eigen.hpp`). None of the runtime translation
  units include `stan/math/rev/`.
* Build cost. On Linux x86_64 (32-core, GCC 13.3.0, R's default `-g -O2`), a
  serial install (`MAKEFLAGS=-j1`) of this staged tarball took 709.3 s (11:49)
  — faster than rstanarm 2.32.2 (721 s) on the same machine with the same
  flags. Peak compiler/linker RSS across the entire install was **1.84 GiB**
  (`1,927,672 kB`, well below `2.0 GiB` and nearly half of rstanarm's
  `3.38 GiB`; link RSS `1.44 GiB`). The staged package compiles 69 C++
  (unity-bundled) and 4 C sources (73 total). On macOS arm64 (Apple clang
  21.0.0), `R CMD check` installed the package in 37 s wall time at `-j12`.
* Warnings. Under `-O2 -Wall -Wpedantic -Wsign-compare`, all 68 staged C/C++
  sources compile with 0 errors and 0 warnings on both Apple clang 21.0.0 and
  GCC 16.1.0 (and all `veclift` and `jit_*` sources also pass
  `-Wall -Wextra -Wpedantic` cleanly on arm64 with `-flto` and on x86-64).
* Bundled headers. The package needs a newer Stan Math than StanHeaders
  ships, so `src/include/` holds the pinned Stan Math (946 files), Stan (41
  files), and RapidJSON (24 files) headers that its sources include.
* Licenses of bundled code. The package's own code is BSD 3-Clause, and
  `License: BSD_3_clause + file LICENSE` covers it. A `Copyright` field points
  to `inst/COPYRIGHTS`, which lists the copyright holders, licenses, and
  license texts in `inst/licenses/` for the bundled Stan Math, Stan,
  RapidJSON, SUNDIALS, and walnutpie code.
* `inst/js/stanc.js` (2.77 MB) is JavaScript that js_of_ocaml generated from
  the OCaml source of stanc3, the Stan compiler, as StanHeaders' `stanc.js`
  is. `inst/js/stanc.js.src` records the stanc3 repository and revision, the
  OCaml, dune and js_of_ocaml versions, and the file's SHA-256. The README
  section "Bundled compiler" describes how to rebuild it.
* Nothing is downloaded at installation or at load. Because the CRAN build
  already includes the full native `veclift` JIT offline, `stanli_install()`
  is only an optional upgrade (triggered explicitly by the user) to the
  prebuilt runtime with embedded native `stanc3` and, on Apple silicon Macs,
  Apple Accelerate BLAS.
* Linking. `LinkingTo: BH (>= 1.87.0-1), RcppEigen (>= 0.3.4.0.0),
  RcppParallel (>= 6.2.0), StanHeaders (>= 2.32.5)`. SUNDIALS comes from
  StanHeaders (`lib/libStanHeaders.a`, or `StanHeaders.dll` on Windows, as
  rstan's models link it), Eigen from RcppEigen, TBB from RcppParallel, and
  Boost from BH.
* `SystemRequirements: C++20`: one bundled header library (walnutpie) uses
  concepts.
