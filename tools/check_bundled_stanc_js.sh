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
require_eq producer_inputs_sha256 "$(recorded producer_inputs_sha256)" \
  "$(stanli_stancjs_inputs_sha256)"
require_eq dune_profile "$(recorded dune_profile)" release
require_eq dune_subst "$(recorded dune_subst)" 1
require_eq artifact_sha256 "$(recorded artifact_sha256)" "$actual_sha"
if grep -a -F -q -e '%%NAME%%' -e '%%VERSION%%' "$bundle"; then
  echo "$bundle has unsubstituted version metadata" >&2
  exit 1
fi

# Self-contained ES2018 compatibility gate (works offline without extra helper
# files or node). Rejects post-ES2018 syntax that breaks older V8 runtimes and
# requires the Object.hasOwn polyfill guard before any Object.hasOwn usage.
python3 - "$bundle" <<'PY'
import re, sys

path = sys.argv[1]
src = open(path, "r", encoding="utf-8").read()
polyfill = "if(!Object.hasOwn)Object.hasOwn="
polyfill_pos = src.find(polyfill)

def strip_strings_and_comments(text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
        elif ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                i += 1
            out.append('""')
        else:
            out.append(ch)
            i += 1
    return "".join(out)

code = strip_strings_and_comments(src)
checks = [
    ("optional chaining (?.)", r"\?\.(?!\d)"),
    ("logical OR assignment (||=)", r"\|\|="),
    ("logical AND assignment (&&=)", r"&&="),
    ("nullish assignment (??=)", r"\?\?="),
    ("nullish coalescing (??)", r"\?\?"),
    ("optional catch binding (catch {})", r"\bcatch\s*\{"),
    ("static class field (static x =)", r"\bstatic\s+[A-Za-z_$][A-Za-z0-9_$]*\s*="),
]
errors = []
for label, pat in checks:
    m = re.search(pat, code)
    if m:
        errors.append(f"{label} near offset {m.start()}: {code[max(0, m.start()-20):m.end()+20]!r}")

has_own_pos = code.find("Object.hasOwn")
if has_own_pos != -1 and (polyfill_pos == -1 or polyfill_pos > src.find("Object.hasOwn")):
    errors.append("unguarded Object.hasOwn (missing leading polyfill)")

if errors:
    for e in errors:
        print(f"{path}: ES2018 compatibility failure: {e}", file=sys.stderr)
    sys.exit(1)
PY

if [ -n "$built" ]; then
  for key in format stanc3_src_repo stanc3_src_sha ocaml_version \
             js_of_ocaml_version producer_inputs_sha256 \
             dune_profile dune_subst; do
    if [ -z "$(recorded "$key")" ]; then
      echo "$record: missing $key" >&2
      exit 1
    fi
    require_eq "$key" "$(recorded "$key")" \
      "$(_stanc_embed_stamp_value "$built" "$key")"
  done
fi
