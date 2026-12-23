#!/usr/bin/env bash
# Build the embeddable stanc object: runs `dune subst` and installs the shim in
# a temporary detached git worktree (without mutating the caller's stanc3
# checkout), builds with dune (-output-complete-obj), and installs
# stanc_embed.o into deps/stanc3/embed/<key>/, where <key> comes from
# stanc_embed_key. The OCaml headers and C link libraries the object was built
# against go beside it, so a build that links it needs no opam switch.
# Usage: tools/stanc_embed/build.sh /path/to/stanc3-src [opam-switch]
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/stanc_embed/provenance.sh
source tools/build_jobs.sh
BUILD_JOBS=$(stanli_detect_build_jobs)
SRC=${1:?stanc3 source dir}
SWITCH=${2:-stanc3-552}
STANC3_SRC_SHA=$(stanc_embed_read_setup STANC3_SRC_SHA)
if [[ ! "$STANC3_SRC_SHA" =~ ^[0-9a-f]{40}$ ]]; then
  echo "could not read an exact STANC3_SRC_SHA from deps/pins.env" >&2
  exit 1
fi
ACTUAL_SRC_SHA=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)
if [ "$ACTUAL_SRC_SHA" != "$STANC3_SRC_SHA" ]; then
  echo "stanc3 source is at ${ACTUAL_SRC_SHA:-an unknown revision}; expected $STANC3_SRC_SHA" >&2
  exit 1
fi
OUT_DIR=$(stanc_embed_dir)
mkdir -p "$OUT_DIR"

OUT=$OUT_DIR/stanc_embed.o
CLI_OUT=$OUT_DIR/stanli-compile
TMP_OBJECT="${OUT}.tmp.$$"
TMP_STAMP="${OUT}.stamp.tmp.$$"
TMP_CLI="${CLI_OUT}.tmp.$$"
TMP_CLI_STAMP="${CLI_OUT}.stamp.tmp.$$"
TMP_INCLUDE="$OUT_DIR/include.tmp.$$"
WORKTREE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/stanli-stanc-embed.XXXXXX")
WORKTREE="$WORKTREE_ROOT/source"
cleanup() {
  rm -f "$TMP_OBJECT" "$TMP_STAMP" "$TMP_CLI" "$TMP_CLI_STAMP"
  rm -rf "$TMP_INCLUDE"
  git -C "$SRC" worktree remove --force "$WORKTREE" >/dev/null 2>&1 || true
  rm -rf "$WORKTREE_ROOT"
  git -C "$SRC" worktree prune >/dev/null 2>&1 || true
}
trap cleanup EXIT

git -C "$SRC" worktree add -q --detach "$WORKTREE" "$STANC3_SRC_SHA"
[ "$(git -C "$WORKTREE" rev-parse HEAD)" = "$STANC3_SRC_SHA" ]

eval "$(opam env --switch="$SWITCH")"

OCAML_OS_TYPE=$(ocamlc -config-var os_type | tr -d '\r')
if [ "$OCAML_OS_TYPE" = Win32 ]; then
  export STANLI_OCAML_RUNTIME_VARIANT=
fi

# Substitute %%NAME%%/%%VERSION%% placeholders in the clean worktree before
# installing stanli's compiler overlay so the caller's checkout stays untouched.
(cd "$WORKTREE" && dune subst)
tools/stanc_embed/install_overlay.sh native "$WORKTREE"

# OCaml's complete-object mode calls `ld -r` directly. The manylinux toolchain
# does not give that partial linker the system archive directory that `cc`
# normally supplies, so locate the static librt archive through the compiler
# and pass its directory through dune's link flags.
if [ "$(uname -s)" = Linux ]; then
  LIBRT_PATH=$(cc -print-file-name=librt.a)
  if [ "$LIBRT_PATH" = librt.a ] || [ ! -f "$LIBRT_PATH" ]; then
    echo "could not locate the static librt.a needed by OCaml's partial linker" >&2
    exit 1
  fi
  STANLI_OCAML_SYSTEM_LIBDIR=$(dirname "$LIBRT_PATH")
  export STANLI_OCAML_SYSTEM_LIBDIR
fi

# Release profile: dune's dev profile links the inline-test and expect-test
# runners into every library, which ride into the shipped binary for no
# reason. Worth 364 KB of the final shared library.
# Also run stanc3's bad-model expect tests on Unix (skip on Win32 where
# text-mode CRLF diffs can diverge; tools/update_stanc3.py runs them
# unconditionally).
if [ "$OCAML_OS_TYPE" = Win32 ]; then
  (cd "$WORKTREE" && dune runtest -j "$BUILD_JOBS" --profile release \
     src/stanc_embed)
  WORKTREE_PY=$WORKTREE
  if command -v cygpath >/dev/null 2>&1; then
    WORKTREE_PY=$(cygpath -m "$WORKTREE")
  fi
  "${PYTHON:-python}" tools/stanc_embed/build_windows.py "$WORKTREE_PY" "$BUILD_JOBS"
  # Windows keeps the original C objects in an archive under the established
  # artifact name; partial linking would corrupt their PE unwind records.
  OBJ="$WORKTREE/_build/stanc_embed.static.o"
else
  (cd "$WORKTREE" && dune runtest -j "$BUILD_JOBS" --profile release \
     src/stanc_embed test/integration/bad)
  if ! (cd "$WORKTREE" && dune build -j "$BUILD_JOBS" --profile release \
      src/stanc_embed/stanc_embed.exe.o); then
    (cd "$WORKTREE" && dune build -j "$BUILD_JOBS" --profile release \
      src/stanc_embed)
  fi
  OBJ=$(find "$WORKTREE/_build" -path '*/src/stanc_embed/stanc_embed*.o' | head -1)
fi
(cd "$WORKTREE" &&
 dune build -j "$BUILD_JOBS" --profile release \
   src/stanc_embed/stanli_compiler_cli.exe)
[ -n "$OBJ" ] && [ -f "$OBJ" ] || {
  echo "dune did not produce the embedded stanc object" >&2
  exit 1
}
CLI=$(find "$WORKTREE/_build" \
  -path '*/src/stanc_embed/stanli_compiler_cli.exe' | head -1)
[ -n "$CLI" ] && [ -f "$CLI" ] || {
  echo "dune did not produce stanli-compile" >&2
  exit 1
}

# Publish each artifact with an adjacent provenance record. The record is
# recomputed from the source pin and every local producer input, so callers can
# reject a cache entry left behind by an earlier encoder or build recipe. Each
# stamp moves last and therefore commits the artifact beside it.
cp -f "$OBJ" "$TMP_OBJECT"
chmod u+w "$TMP_OBJECT"
cp -f "$CLI" "$TMP_CLI"
chmod 755 "$TMP_CLI"
mkdir -p "$TMP_INCLUDE"
OCAML_WHERE=$(ocamlc -where | tr -d '\r')
cp -R "$OCAML_WHERE/caml" "$TMP_INCLUDE/"
ocamlopt -config-var native_c_libraries | tr -d '\r' > "$TMP_INCLUDE/native_c_libraries"
stanc_embed_expected_stamp "$STANC3_SRC_SHA" "$SWITCH" > "$TMP_STAMP"
cp -f "$TMP_STAMP" "$TMP_CLI_STAMP"
rm -rf "$OUT_DIR/include"
mv "$TMP_INCLUDE" "$OUT_DIR/include"
mv -f "$TMP_OBJECT" "$OUT"
mv -f "$TMP_STAMP" "${OUT}.stamp"
mv -f "$TMP_CLI" "$CLI_OUT"
mv -f "$TMP_CLI_STAMP" "${CLI_OUT}.stamp"
echo "embedded stanc object: $OUT ($(du -h "$OUT" | cut -f1))"
echo "native compiler CLI: $CLI_OUT"
