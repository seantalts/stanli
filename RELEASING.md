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
`r/DESCRIPTION`, `r/R/install.R` and `runtime/src/version.hpp` in one
commit (`stanli_runtime_release` in `install.R` pins the runtime the R
package downloads, and `version.hpp` names the release in the build id of a
runtime built without CMake), add a `CHANGELOG.md` entry, merge to `main`,
then tag. Pull requests do not touch `CHANGELOG.md`; write the entry from the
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
deployment environments are restricted to release tags. The downstream
stanr check (`stanr.yml`) does not run on tags; start it by hand with
workflow_dispatch when needed.

No sdist is published. Building from source needs a 30-minute OCaml
toolchain step, so an sdist would only turn "no wheel for your platform"
into a confusing build failure.

## R

The `runtime-release` job attaches six runtime tarballs
(`stanli-runtime-<os>-<arch>.tar.gz`, what `stanli_install()` downloads,
including `emscripten-wasm32` for webR), the R source package, and the
portable compiler `stanli-compiler.js` with its `.stamp` provenance file
to the GitHub Release. The compiler is the js_of_ocaml build of the pinned
stanc3 fork; it turns `.stan` source into the portable MIR that this
release's runtime accepts. The same bytes are committed as
`r/inst/js/stanc.js`. It attaches them while the release is still a draft,
because a published release is immutable. R-universe's registry
tracks `*release`, so a new release advances the package automatically,
after R-universe's own platform builds finish.
`remotes::install_github("seantalts/stanli", subdir = "r")` builds the
bridge from any commit. Both routes call `stanli_install()` to fetch the
pinned runtime. A commit that bumped the ABI since the last release has no
released runtime to pin, so the bridge refuses to load (#570) until the next
release; the R README points GitHub installs at `@*release` for this reason.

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
works with the runtime that it pins. It publishes the R source package and
nothing else.

Version it X.Y.Z.N, where vX.Y.Z is the pinned runtime and N starts at 1.
Bump `Version` in `r/DESCRIPTION` only; `stanli_runtime_release` in
`r/R/install.R` keeps pinning vX.Y.Z. Add a `CHANGELOG.md` entry headed for
the R package, merge to `main`, wait for the `wheels.yml` run on `main` to
finish, then tag:

```
git tag -a r-v0.33.0.1 -m "stanli R 0.33.0.1" && git push origin r-v0.33.0.1
```

The `r-release` job runs only after `release-source` finds the R jobs green
on `main` for the tagged commit. It then checks that the tag equals the
`r/DESCRIPTION` version, that the version has the X.Y.Z.N form, that
`install.R` pins vX.Y.Z, and that vX.Y.Z is a published release. It builds
and installs the package, downloads the pinned runtime with
`stanli_install()` as a user would, and runs the installed tests against it.
A package that needs a newer runtime fails here. Last, it publishes the
release with the source package and marks it latest, which moves R-universe
and `@*release` installs.

The next full release bumps every version to X.Y.(Z+1) or later as usual.
`tools/check_versions.sh` accepts an `r/DESCRIPTION` version equal to the
Python version or that version plus `.N`.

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
