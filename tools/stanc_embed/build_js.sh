#!/usr/bin/env bash
# Build the portable JavaScript compiler (stanli_stancjs.bc.js) in a clean
# detached git worktree (without mutating the caller's stanc3 checkout), apply
# the Safari 17 static-newline fix before atomic publication, and write a
# uniform provenance stamp including artifact_sha256.
#
# Usage:
#   tools/stanc_embed/build_js.sh --out PATH --stamp PATH \
#     [--src DIR] [--switch NAME] [--worktree DIR] [--jobs N] \
#     [--cli-out PATH --cli-stamp PATH]
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/stanc_embed/provenance.sh
source tools/build_jobs.sh

OUT=""
STAMP=""
SRC="deps/stanc3-src"
SWITCH=""
WORKTREE=""
BUILD_JOBS=""
CLI_OUT=""
CLI_STAMP=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT=${2:?--out requires a path}
      shift 2
      ;;
    --stamp)
      STAMP=${2:?--stamp requires a path}
      shift 2
      ;;
    --src)
      SRC=${2:?--src requires a path}
      shift 2
      ;;
    --switch)
      SWITCH=${2:?--switch requires an opam switch name}
      shift 2
      ;;
    --worktree)
      WORKTREE=${2:?--worktree requires a path}
      shift 2
      ;;
    --jobs)
      BUILD_JOBS=${2:?--jobs requires a count}
      shift 2
      ;;
    --cli-out)
      CLI_OUT=${2:?--cli-out requires a path}
      shift 2
      ;;
    --cli-stamp)
      CLI_STAMP=${2:?--cli-stamp requires a path}
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$OUT" || -z "$STAMP" ]]; then
  echo "usage: tools/stanc_embed/build_js.sh --out PATH --stamp PATH [--src DIR] [--switch NAME] [--worktree DIR] [--jobs N] [--cli-out PATH --cli-stamp PATH]" >&2
  exit 2
fi
if [[ -n "$CLI_OUT" && -z "$CLI_STAMP" ]] || [[ -z "$CLI_OUT" && -n "$CLI_STAMP" ]]; then
  echo "--cli-out and --cli-stamp must be provided together" >&2
  exit 2
fi

STANC3_SRC_REPO=$(stanc_embed_read_setup STANC3_SRC_REPO)
STANC3_SRC_SHA=$(stanc_embed_read_setup STANC3_SRC_SHA)
if [[ -z "$SWITCH" ]]; then
  SWITCH=$(stanc_embed_read_setup OPAM_SWITCH)
fi
if [[ -z "$BUILD_JOBS" ]]; then
  BUILD_JOBS=$(stanli_detect_build_jobs)
fi
if [[ -z "$STANC3_SRC_REPO" || ! "$STANC3_SRC_SHA" =~ ^[0-9a-f]{40}$ ||
      -z "$SWITCH" ]]; then
  echo "could not read STANC3_SRC_REPO, STANC3_SRC_SHA, and OPAM_SWITCH from deps/pins.env" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")" "$(dirname "$STAMP")"
TMP_OUT="${OUT}.tmp.$$"
TMP_ES2018="${OUT}.es2018.$$"
TMP_STAMP="${STAMP}.tmp.$$"
TMP_CLI=""
TMP_CLI_STAMP=""
if [[ -n "$CLI_OUT" ]]; then
  mkdir -p "$(dirname "$CLI_OUT")" "$(dirname "$CLI_STAMP")"
  TMP_CLI="${CLI_OUT}.tmp.$$"
  TMP_CLI_STAMP="${CLI_STAMP}.tmp.$$"
fi

OWN_WORKTREE=0
WORKTREE_ROOT=""
cleanup() {
  rm -f "$TMP_OUT" "$TMP_ES2018" "$TMP_STAMP"
  if [[ -n "$TMP_CLI" ]]; then
    rm -f "$TMP_CLI" "$TMP_CLI_STAMP"
  fi
  if [[ "$OWN_WORKTREE" -eq 1 && -n "$WORKTREE_ROOT" ]]; then
    git -C "$SRC" worktree remove --force "$WORKTREE" >/dev/null 2>&1 || true
    rm -rf "$WORKTREE_ROOT"
    git -C "$SRC" worktree prune >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [[ -n "$WORKTREE" ]]; then
  if [[ ! -d "$WORKTREE" ]]; then
    echo "worktree directory does not exist: $WORKTREE" >&2
    exit 1
  fi
  if git -C "$WORKTREE" rev-parse --git-dir >/dev/null 2>&1; then
    ACTUAL_WT_SHA=$(git -C "$WORKTREE" rev-parse HEAD 2>/dev/null || true)
    if [[ "$ACTUAL_WT_SHA" != "$STANC3_SRC_SHA" ]]; then
      echo "stanc3 worktree is at ${ACTUAL_WT_SHA:-an unknown revision}; expected $STANC3_SRC_SHA" >&2
      exit 1
    fi
  fi
else
  if ! git -C "$SRC" cat-file -e "${STANC3_SRC_SHA}^{commit}" 2>/dev/null; then
    echo "stanc3 source $SRC does not contain commit $STANC3_SRC_SHA" >&2
    exit 1
  fi
  OWN_WORKTREE=1
  WORKTREE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/stanli-stancjs.XXXXXX")
  WORKTREE="$WORKTREE_ROOT/source"
  git -C "$SRC" worktree add -q --detach "$WORKTREE" "$STANC3_SRC_SHA"
  [ "$(git -C "$WORKTREE" rev-parse HEAD)" = "$STANC3_SRC_SHA" ]
fi

eval "$(opam env --switch="$SWITCH")"

if [[ "$OWN_WORKTREE" -eq 1 ]]; then
  # Substitute %%NAME%%/%%VERSION%% placeholders in the clean worktree so the
  # caller's stanc3 checkout stays untouched.
  (cd "$WORKTREE" && dune subst)
fi

tools/stanc_embed/install_overlay.sh js "$WORKTREE"
DUNE_TARGETS=(src/stanli_stancjs/stanli_stancjs.bc.js)
if [[ -n "$CLI_OUT" ]]; then
  tools/stanc_embed/install_overlay.sh native "$WORKTREE"
  DUNE_TARGETS+=(src/stanc_embed/stanli_compiler_cli.exe)
fi

(cd "$WORKTREE" &&
 dune build -j "$BUILD_JOBS" --profile release "${DUNE_TARGETS[@]}")

BUILT_JS="$WORKTREE/_build/default/src/stanli_stancjs/stanli_stancjs.bc.js"
if [[ ! -f "$BUILT_JS" ]]; then
  echo "dune did not produce $BUILT_JS" >&2
  exit 1
fi

cp -f "$BUILT_JS" "$TMP_OUT"
chmod 644 "$TMP_OUT"
# Apply Safari 17 workaround on the staging copy before lowering and hashing.
tools/stanc_embed/fix_static_newline.sh "$TMP_OUT"
# Lower post-ES2018 syntax emitted by js_of_ocaml 6.4.1 (?. / ||= / ?? /
# static class fields / optional catch binding) with the exact pinned esbuild
# version so older V8 runtimes execute stanc.js directly while preserving
# BigInt support and deterministic CI/R byte identity.
ESBUILD_VERSION=$(stanc_embed_read_setup ESBUILD_VERSION)
if [[ -z "$ESBUILD_VERSION" ]]; then
  echo "could not read ESBUILD_VERSION from deps/pins.env" >&2
  exit 1
fi
if command -v esbuild >/dev/null 2>&1 &&
   [[ "$(esbuild --version)" == "$ESBUILD_VERSION" ]]; then
  ESBUILD_CMD=(esbuild)
elif command -v npx >/dev/null 2>&1; then
  ESBUILD_CMD=(npx --yes "esbuild@${ESBUILD_VERSION}")
else
  echo "esbuild ${ESBUILD_VERSION} (or npx) is required to lower stanc.js to ES2018" >&2
  exit 1
fi
ACTUAL_ESBUILD_VERSION=$("${ESBUILD_CMD[@]}" --version)
if [[ "$ACTUAL_ESBUILD_VERSION" != "$ESBUILD_VERSION" ]]; then
  echo "esbuild version mismatch: got ${ACTUAL_ESBUILD_VERSION}, expected ${ESBUILD_VERSION}" >&2
  exit 1
fi
"${ESBUILD_CMD[@]}" --loader=js --target=es2018 --supported:bigint=true \
  --minify-whitespace --log-level=warning \
  < "$TMP_OUT" > "$TMP_ES2018"
# Polyfill Object.hasOwn (ES2022) for pre-ES2022 V8 runtimes.
{
  printf '%s\n' 'if(!Object.hasOwn)Object.hasOwn=function(o,k){return Object.prototype.hasOwnProperty.call(o,k)};'
  cat "$TMP_ES2018"
} > "$TMP_OUT"
rm -f "$TMP_ES2018"
ARTIFACT_SHA=$(_stanc_embed_sha256_file "$TMP_OUT")
stanli_stancjs_expected_stamp "$STANC3_SRC_REPO" "$STANC3_SRC_SHA" \
  "$SWITCH" "$ARTIFACT_SHA" > "$TMP_STAMP"

if [[ -n "$CLI_OUT" ]]; then
  BUILT_CLI="$WORKTREE/_build/default/src/stanc_embed/stanli_compiler_cli.exe"
  if [[ ! -f "$BUILT_CLI" ]]; then
    echo "dune did not produce $BUILT_CLI" >&2
    exit 1
  fi
  cp -f "$BUILT_CLI" "$TMP_CLI"
  chmod 755 "$TMP_CLI"
  stanc_embed_expected_stamp "$STANC3_SRC_SHA" "$SWITCH" > "$TMP_CLI_STAMP"
fi

# Commit each artifact by moving its stamp last.
mv -f "$TMP_OUT" "$OUT"
mv -f "$TMP_STAMP" "$STAMP"
if [[ -n "$CLI_OUT" ]]; then
  mv -f "$TMP_CLI" "$CLI_OUT"
  mv -f "$TMP_CLI_STAMP" "$CLI_STAMP"
fi
echo "portable JS compiler: $OUT ($(du -h "$OUT" | cut -f1))"
if [[ -n "$CLI_OUT" ]]; then
  echo "native compiler CLI: $CLI_OUT"
fi
