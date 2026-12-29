# Releasing

`.github/workflows/wheels.yml` builds five wheels: macOS arm64 and x86_64,
manylinux_2_28 x86_64 and aarch64, and Windows x86_64. Pull requests with
source changes run the manylinux x86_64 build, the Windows x86_64 build, and
the shared Linux native/JavaScript compiler parity check.
Prose-only changes and the generated browser page take a static check
path. The allowlist fails closed, so an unfamiliar path gets the full
build. All five platform builds run after merge to `main` and on demand.
All five wheels link the embedded compiler. The Windows wheel links an embed
archive that the `stanc-embed-windows` job builds natively (MSYS2 CLANG64 and
a native opam switch), so it ships no `stanli-compile.exe`. Every wheel
runs the test suite, checks its platform contract, and samples eight
schools from a clean installed environment.

## Cutting a release

Bump the version in `python/stanli/__init__.py`, `js/package.json`,
`r/DESCRIPTION` and `runtime/src/version.hpp` in one commit (`version.hpp` names
the release in the build id of a runtime built without CMake), add a
`CHANGELOG.md` entry, merge to `main`, then tag. Pull requests do not touch `CHANGELOG.md`; write the entry from the
pull requests merged since the previous tag (`gh pr list --state merged --search "merged:>DATE"`), grouped as
Performance, Features, Fixes, then Docs and Internal:

```
git tag -a v0.21.0 -m "stanli 0.21.0" && git push origin v0.21.0
```

A `v*` tag publishes every channel: PyPI, npm, and the GitHub release
with the runtime that the R package installs. An `npm-v*` tag republishes
npm alone, and an `r-v*` tag publishes the R package alone (see
[R-only releases](#r-only-releases)). Rather than rebuilding every platform,
the `release-source` job locates the green `main` run of `wheels.yml` for the
exact tagged commit (waiting for it if it is still in flight after a merge)
and promotes its verified wheels, runtime tarballs, and browser artifacts to
the publish jobs. The publish jobs assert the tag
matches each manifest, so a forgotten bump fails the release rather than
shipping channels that disagree. Uploads go through PyPI and npm trusted
publishing; no API token exists in the repo, and the `pypi` and `npm`
deployment environments are restricted to release tags.

No sdist is published. Building from source needs a 30-minute OCaml
toolchain step, so an sdist would only turn "no wheel for your platform"
into a confusing build failure.

## Updating the pinned stanc3

When advancing `STANC3_SRC_SHA` in `deps/pins.env`, check out the new commit in
`deps/stanc3-src` and run the unified update script:

```
python3 tools/update_stanc3.py
```

It verifies the `deps/stanc3-src` checkout, runs `stanc3`'s `src/stanc_embed`
and `test/integration/bad` tests in a clean temporary `dune subst` worktree,
rebuilds the embedded compiler, regenerates `runtime/stdlib/gen/stdlib_mir.inc`
and the signature manifests (when `--build-dir` contains
`dump_function_specs`), checks `tests/stanc3_good/data.json.gz`, rebuilds and
verifies `r/inst/js/stanc.js` and `r/inst/js/stanc.js.src`, and runs
`test_stanc3_bad`. Pass `--check` to verify without modifying tracked files,
or `--skip-js` to skip the JavaScript compiler rebuild.

## R

Prebuilt R-universe binaries and the CRAN source package compile the runtime
directly into the package, so users need no separate runtime download.
`remotes::install_github("seantalts/stanli", subdir = "r")` is a developer-only
shortcut that builds the lightweight bridge alone and expects `STANLI_RUNTIME`
to point at a locally built runtime matching `STANLI_ABI_VERSION`.

The `runtime-release` job attaches `stanli-runtime-emscripten-wasm32.tar.gz`
(which `r/configure` fetches for webR cross-builds), the R source package,
the five CLI archives with `SHA256SUMS`, and the portable compiler
`stanli-compiler.js` with its `.stamp` provenance file to the GitHub Release.
Desktop `stanli-runtime-<os>-<arch>.tar.gz` tarballs are built only as
internal workflow artifacts for CI testing and are no longer attached to
GitHub Releases. The compiler is the js_of_ocaml build of the pinned
stanc3 fork; it turns `.stan` source into the portable MIR that this
release's runtime accepts. The same bytes are committed as
`r/inst/js/stanc.js`. It attaches them while the release is still a draft,
because a published release is immutable. After a verified `v*` or `r-v*`
release, `publish-cran-source` builds the self-contained runtime+R source
tree and force-pushes it to the orphan `cran-source` branch for R-universe.

The R package builds from `r/` alone, so it carries a copy of
`runtime/include/stanli/capi.h` in `r/src/stanli_capi.h`. Copy the header
again whenever it changes; `tools/check_r_capi_copy.sh` fails CI when the
two differ. Bumping `STANLI_ABI_VERSION` there makes the R bridge refuse
runtimes of the old version. Bump it when a C ABI struct changes layout or
a function changes signature; adding a function does not need one.

The R sampling tests run in `wheels.yml` against the Linux library that
build produced and fail if skipped; `r.yml` separately checks the package
without a runtime.

### R-only releases

Use an R-only release when a fix changes only `r/` and the package still
works with the matching `vX.Y.Z` runtime. It publishes the R source package
and nothing else.

Version it X.Y.Z.N, where vX.Y.Z is the matching runtime and N starts at 1.
Bump `Version` in `r/DESCRIPTION` only. Add a `CHANGELOG.md` entry headed for
the R package, merge to `main`, wait for the `wheels.yml` run on `main` to
finish, then tag:

```
git tag -a r-v0.33.0.1 -m "stanli R 0.33.0.1" && git push origin r-v0.33.0.1
```

The `r-release` job runs only after `release-source` finds the R jobs green
on `main` for the tagged commit. It then checks that the tag equals the
`r/DESCRIPTION` version, that the version has the X.Y.Z.N form, and that
`vX.Y.Z` is a published release. It builds and installs the package, extracts
`stanli/_bin/libstanli.so` from the matching `stanli==X.Y.Z` manylinux wheel
on PyPI, and runs the installed tests against it via `STANLI_RUNTIME`.
A package that needs a newer runtime fails here. It then publishes the
release with the lightweight source package and pinned `vX.Y.Z` CLI archives
as latest, and `publish-cran-source` updates the orphan `cran-source` branch
with the self-contained runtime+R source tree built from `HEAD`.

The next full release bumps every version to X.Y.(Z+1) or later as usual.
`tools/check_versions.sh` accepts an `r/DESCRIPTION` version equal to the
Python version or that version plus `.N`.

## Command line

The `build` and `windows` jobs strip the `stanli` executable, run it from a
fresh directory on a small model, and package it with `LICENSE` and
`THIRD_PARTY_LICENSES.md` as one of five archives:
`stanli-cli-darwin-arm64.tar.gz`, `stanli-cli-darwin-x86_64.tar.gz`,
`stanli-cli-linux-x86_64.tar.gz`, `stanli-cli-linux-aarch64.tar.gz` and
`stanli-cli-windows-x86_64.zip`. `runtime-release` fails unless all five are present. It then writes
`SHA256SUMS` (sha256sum's format, with bare file names) for the five CLI
archives and `stanli-runtime-emscripten-wasm32.tar.gz`, and attaches the
archives and `SHA256SUMS` to the draft release with the other assets.
`install.sh` reads `SHA256SUMS` from the release that it installs from and
refuses an archive whose checksum does not match.

After the release is published, write the Homebrew formula from the same
checksums and commit it to the tap repository's `Formula/stanli.rb`:

```
gh release download v0.21.0 --pattern SHA256SUMS
python3 tools/gen_homebrew_formula.py --version 0.21.0 \
  --checksums SHA256SUMS --output Formula/stanli.rb
```

The Python wheels need nothing extra: their `stanli` console script runs
the same command line through the shared library.

## npm

`@seantalts/stanli` rides the same `v*` tag. An `npm-vX.Y.Z` tag republishes
npm alone. Use it when npm fails on a release that already went out
everywhere else. Three quirks: a trusted publisher attaches only to a
package that already exists, so a package's first version goes out by hand with
`npm publish`, and the publisher is configured on npmjs.com (Settings,
Trusted publisher: GitHub Actions, `seantalts` / `stanli` / `wheels.yml` /
environment `npm`). The package is scoped because npm's name-similarity
filter rejects unscoped `stanli`, which is why `publishConfig.access` is
public. And the job passes `actions/setup-node` no `registry-url`: given
one it writes an `.npmrc` carrying a placeholder token, npm sees
credentials and never attempts the OIDC exchange, and the registry
answers a write it cannot authorize with 404 rather than 401.
