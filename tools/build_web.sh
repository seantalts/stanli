#!/usr/bin/env bash
# Assemble the browser demo in web/: build stanli.wasm (emsdk), build the
# stanli compiler (opam switch with js_of_ocaml), and copy them next to
# index.html.
# Serve with: python3 -m http.server -d web
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/stanc_embed/provenance.sh
source tools/build_jobs.sh
BUILD_JOBS=$(stanli_detect_build_jobs)

STANC3_SRC_REPO=$(stanc_embed_read_setup STANC3_SRC_REPO)
STANC3_SRC_SHA=$(stanc_embed_read_setup STANC3_SRC_SHA)
OPAM_SWITCH=$(stanc_embed_read_setup OPAM_SWITCH)
if [[ -z "$STANC3_SRC_REPO" || ! "$STANC3_SRC_SHA" =~ ^[0-9a-f]{40}$ ||
      -z "$OPAM_SWITCH" ]]; then
  echo "could not read the stanc3 repository, revision, and switch from deps/pins.env" >&2
  exit 1
fi

source deps/emsdk/emsdk_env.sh >/dev/null 2>&1
emcmake cmake -B build-wasm -DCMAKE_BUILD_TYPE=Release \
  -DSTANLI_DEBUG_SWITCHES=OFF >/dev/null
cmake --build build-wasm --parallel "$BUILD_JOBS" --target stanli_wasm

# Keep the browser compiler in a separately stamped artifact. Build it in a
# temporary worktree so dune subst never modifies the source checkout shared
# with the native embedded compiler.
STANC3_SRC=deps/stanc3-src
if ! git -C "$STANC3_SRC" rev-parse --git-dir >/dev/null 2>&1; then
  [ ! -e "$STANC3_SRC" ] || {
    echo "$STANC3_SRC exists but is not a git checkout" >&2
    exit 1
  }
  tools/with_retry.sh git clone --no-checkout "$STANC3_SRC_REPO" "$STANC3_SRC"
elif git -C "$STANC3_SRC" remote get-url origin >/dev/null 2>&1; then
  git -C "$STANC3_SRC" remote set-url origin "$STANC3_SRC_REPO"
else
  git -C "$STANC3_SRC" remote add origin "$STANC3_SRC_REPO"
fi
# dune subst derives the embedded stanc version from release tags.  A checkout
# that was originally cloned without them produces different JavaScript even
# at the same commit, so refresh the version tags before building.
tools/with_retry.sh git -C "$STANC3_SRC" fetch -q --force origin \
  'refs/tags/v*:refs/tags/v*'
tools/with_retry.sh git -C "$STANC3_SRC" fetch -q origin "$STANC3_SRC_SHA"
git -C "$STANC3_SRC" cat-file -e "${STANC3_SRC_SHA}^{commit}"

PORTABLE_STANCJS=deps/stanc3/stanli-compiler.js
PORTABLE_CLI=$(stanc_embed_dir)/stanli-compile
if [ ! -x "$PORTABLE_CLI" ] ||
   ! stanc_embed_artifact_matches "$PORTABLE_CLI" \
       "$STANC3_SRC_SHA" "$OPAM_SWITCH"; then
  echo "building native stanli-compile from $STANC3_SRC_SHA"
  bash tools/stanc_embed/build.sh "$STANC3_SRC" "$OPAM_SWITCH"
  PORTABLE_CLI=$(stanc_embed_dir)/stanli-compile
fi
if stanli_stancjs_artifact_matches "$PORTABLE_STANCJS" \
     "$STANC3_SRC_REPO" "$STANC3_SRC_SHA" "$OPAM_SWITCH"; then
  echo "browser compiler artifact matches the configured sources"
else
  echo "building the browser compiler from $STANC3_SRC_SHA"
  bash tools/stanc_embed/build_js.sh \
    --out "$PORTABLE_STANCJS" \
    --stamp "${PORTABLE_STANCJS}.stamp" \
    --src "$STANC3_SRC" \
    --switch "$OPAM_SWITCH" \
    --jobs "$BUILD_JOBS"
fi

# js/ is the npm package: wrapper + worker + three artifacts.
cp build-wasm/stanli.js build-wasm/stanli.wasm js/
rm -f js/stancjs.bc.js js/stanli-compiler.js
cp "$PORTABLE_STANCJS" js/
chmod +w js/stanli-compiler.js

node tests/test_portable_stancjs.cjs "$PORTABLE_STANCJS" "$PORTABLE_CLI"

# web/ is the demo page, assembled as a consumer of the package.
cp js/index.mjs web/stanli.mjs
rm -f web/stancjs.bc.js
cp js/worker.js js/stanli.js js/stanli.wasm js/stanli-compiler.js web/

# The model catalog the page searches, written from the posteriordb
# checkout rather than committed.
python3 tools/gen_web_models.py

ls -la web/
