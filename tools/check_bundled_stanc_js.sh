#!/usr/bin/env bash
# Checks the provenance record of the stanc.js bundled in the R package
# against the pinned toolchain and this checkout's producer inputs. With a
# freshly built stamp it also requires the same producer and toolchain
# identity as that build.
#
#   tools/check_bundled_stanc_js.sh [fresh-build.stamp]
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/stanc_embed/provenance.sh

bundle=r/inst/js/stanc.js
record=r/inst/js/stanc.js.src
built=${1:-}
recorded() { _stanc_embed_stamp_value "$record" "$1"; }
require_eq() {
  local label=$1 got=$2 want=$3
  if [ "$got" != "$want" ]; then
    echo "$record: $label=$got, expected $want" >&2
    exit 1
  fi
}

expected_repo=$(stanc_embed_read_setup STANC3_SRC_REPO)
expected_revision=$(stanc_embed_read_setup STANC3_SRC_SHA)
actual_sha=$(_stanc_embed_sha256_file "$bundle")

[ -n "$expected_repo" ]
[ -n "$expected_revision" ]
require_eq format "$(recorded format)" stanli-portable-stancjs-v4
require_eq stanli_src_sha "$(recorded stanli_src_sha)" ""
require_eq stanli_src_repo "$(recorded stanli_src_repo)" ""
require_eq stanc3_src_repo "$(recorded stanc3_src_repo)" "$expected_repo"
require_eq stanc3_src_sha "$(recorded stanc3_src_sha)" "$expected_revision"
for key in opam_switch ocaml_target dune_version; do
  if [ -z "$(recorded "$key")" ]; then
    echo "$record: missing $key" >&2
    exit 1
  fi
done
require_eq ocaml_version "$(recorded ocaml_version)" \
  "$(stanc_embed_read_setup OCAML_VERSION)"
require_eq js_of_ocaml_version "$(recorded js_of_ocaml_version)" 6.4.1
require_eq esbuild_version "$(recorded esbuild_version)" \
  "$(stanc_embed_read_setup ESBUILD_VERSION)"
require_eq producer_inputs_sha256 "$(recorded producer_inputs_sha256)" \
  "$(stanli_stancjs_inputs_sha256)"
require_eq dune_profile "$(recorded dune_profile)" release
require_eq dune_subst "$(recorded dune_subst)" 1
require_eq artifact_sha256 "$(recorded artifact_sha256)" "$actual_sha"
if grep -a -F -q -e '%%NAME%%' -e '%%VERSION%%' "$bundle"; then
  echo "$bundle has unsubstituted version metadata" >&2
  exit 1
fi

# Require the exact Object.hasOwn polyfill line at line 1 (not inside a string
# literal or after any Object.hasOwn call).
EXPECTED_POLYFILL='if(!Object.hasOwn)Object.hasOwn=function(o,k){return Object.prototype.hasOwnProperty.call(o,k)};'
ACTUAL_LINE1=$(head -n 1 "$bundle")
if [ "$ACTUAL_LINE1" != "$EXPECTED_POLYFILL" ]; then
  echo "$bundle: missing leading Object.hasOwn polyfill on line 1" >&2
  exit 1
fi

# Require pure printable ASCII + LF (zero 0x1A Ctrl-Z, zero raw control bytes,
# zero non-ASCII). R's text-mode readLines() on Windows stops at 0x1A, causing
# V8$source() to fail with SyntaxError: Unexpected end of input.
python3 - "$bundle" <<'EOF'
import sys
path = sys.argv[1]
data = open(path, "rb").read()
bad = [(i, b) for i, b in enumerate(data) if b != 0x0a and not (0x20 <= b <= 0x7e)]
if bad:
    pos, byte = bad[0]
    print(f"{path}: found {len(bad)} non-printable-ASCII bytes (first 0x{byte:02x} at offset {pos})", file=sys.stderr)
    sys.exit(1)
if b"\x1a" in data:
    print(f"{path}: contains 0x1A (Ctrl-Z), which truncates Windows R readLines()", file=sys.stderr)
    sys.exit(1)
EOF

# Mandatory parser-based ES2018+BigInt compatibility gate using pinned acorn
# (zero constant folding, zero regex false positives). Rejects optional
# chaining (incl. null?.x and template literals), nullish coalescing (incl.
# 1 ?? 2), logical assignment, optional catch binding, and class fields /
# static blocks while allowing BigInt literals and regexes like /a??/.
ACORN_VERSION=8.14.1
if ! command -v npx >/dev/null 2>&1; then
  echo "$bundle: npx is required for mandatory ES2018 AST validation" >&2
  exit 1
fi
npx --yes --package="acorn@${ACORN_VERSION}" -- node -e '
  const fs = require("fs"), path = require("path");
  let acornPath = null;
  for (const d of (process.env.PATH || "").split(path.delimiter)) {
    const p = path.join(d, "acorn");
    if (fs.existsSync(p)) {
      acornPath = path.resolve(path.dirname(fs.realpathSync(p)), "..");
      break;
    }
  }
  if (!acornPath) {
    console.error("acorn not found via npx");
    process.exit(1);
  }
  const acorn = require(acornPath);
  const file = process.argv[1];
  const src = fs.readFileSync(file, "utf8");
  const ast = acorn.parse(src, {
    ecmaVersion: 2020,
    sourceType: "script",
    allowHashBang: false,
  });
  const stack = [ast];
  while (stack.length) {
    const node = stack.pop();
    if (!node || typeof node !== "object") continue;
    let err = null;
    if (node.type === "ChainExpression")
      err = "optional chaining (?.) at " + node.start;
    else if (node.type === "LogicalExpression" && node.operator === "??")
      err = "nullish coalescing (??) at " + node.start;
    else if (node.type === "AssignmentExpression" &&
             (node.operator === "||=" || node.operator === "&&=" ||
              node.operator === "??="))
      err = "logical assignment (" + node.operator + ") at " + node.start;
    else if (node.type === "CatchClause" && node.param === null)
      err = "optional catch binding (catch {}) at " + node.start;
    else if (node.type === "PropertyDefinition" || node.type === "StaticBlock")
      err = "class field/static block (" + node.type + ") at " + node.start;
    if (err) {
      console.error(file + ": ES2018 compatibility failure: " + err);
      process.exit(1);
    }
    for (const k of Object.keys(node)) {
      const v = node[k];
      if (Array.isArray(v)) {
        for (let i = 0; i < v.length; ++i)
          if (v[i] && typeof v[i].type === "string") stack.push(v[i]);
      } else if (v && typeof v.type === "string") {
        stack.push(v);
      }
    }
  }
' "$bundle"

if [ -n "$built" ]; then
  for key in format stanc3_src_repo stanc3_src_sha ocaml_version \
             js_of_ocaml_version esbuild_version producer_inputs_sha256 \
             dune_profile dune_subst; do
    if [ -z "$(recorded "$key")" ]; then
      echo "$record: missing $key" >&2
      exit 1
    fi
    require_eq "$key" "$(recorded "$key")" \
      "$(_stanc_embed_stamp_value "$built" "$key")"
  done
fi
