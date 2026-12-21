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

expected_stanli_repo=https://github.com/seantalts/stanli.git
expected_repo=$(stanc_embed_read_setup STANC3_SRC_REPO)
expected_revision=$(stanc_embed_read_setup STANC3_SRC_SHA)
actual_sha=$(_stanc_embed_sha256_file "$bundle")
stanli_src_sha=$(recorded stanli_src_sha)

[ -n "$expected_repo" ]
[ -n "$expected_revision" ]
[ "$(recorded format)" = stanli-portable-stancjs-v3 ]
[ "$(recorded stanli_src_repo)" = "$expected_stanli_repo" ]
[[ "$stanli_src_sha" =~ ^[0-9a-f]{40}$ ]]
[ "$(recorded stanc3_src_repo)" = "$expected_repo" ]
[ "$(recorded stanc3_src_sha)" = "$expected_revision" ]
if ! git cat-file -e "${stanli_src_sha}^{commit}" 2>/dev/null; then
  if git remote get-url origin >/dev/null 2>&1; then
    if ! git fetch --no-tags --depth=1 origin "$stanli_src_sha"; then
      echo "$record: stanli_src_sha=$stanli_src_sha could not be fetched from origin" >&2
      exit 1
    fi
  elif [ "${STANLI_ALLOW_OFFLINE_STANC_CHECK:-0}" != 1 ]; then
    echo "$record: stanli_src_sha=$stanli_src_sha is not present locally and no origin remote is configured" >&2
    exit 1
  fi
fi
if git cat-file -e "${stanli_src_sha}^{commit}" 2>/dev/null; then
  recorded_inputs_sha=$(
    while IFS= read -r input; do
      blob_sha=$(git show "${stanli_src_sha}:${input}" |
        _stanc_embed_sha256_stream)
      printf '%s\n%s\n' "$input" "$blob_sha"
    done < <(
      {
        git ls-tree "${stanli_src_sha}" compiler/js/ compiler/ocaml/ |
          awk '$2 == "blob" {print $4}'
        printf '%s\n' \
          tools/stanc_embed/fix_static_newline.sh \
          tools/stanc_embed/install_overlay.sh \
          tools/stanc_embed/provenance.sh
      } | LC_ALL=C sort
    ) | _stanc_embed_sha256_stream
  )
  [ "$(recorded producer_inputs_sha256)" = "$recorded_inputs_sha" ]
  recorded_pins=$(git show "${stanli_src_sha}:deps/pins.env")
  [ "$(printf '%s\n' "$recorded_pins" |
       sed -n 's/^STANC3_SRC_REPO=\([^ ]*\).*/\1/p')" = \
    "$(recorded stanc3_src_repo)" ]
  [ "$(printf '%s\n' "$recorded_pins" |
       sed -n 's/^STANC3_SRC_SHA=\([^ ]*\).*/\1/p')" = \
    "$(recorded stanc3_src_sha)" ]
elif [ "${STANLI_ALLOW_OFFLINE_STANC_CHECK:-0}" != 1 ]; then
  echo "$record: stanli_src_sha=$stanli_src_sha is not a valid commit" >&2
  exit 1
fi
for key in opam_switch ocaml_target dune_version; do
  [ -n "$(recorded "$key")" ]
done
[ "$(recorded ocaml_version)" = "$(stanc_embed_read_setup OCAML_VERSION)" ]
[ "$(recorded js_of_ocaml_version)" = 6.4.1 ]
[ "$(recorded producer_inputs_sha256)" = "$(stanli_stancjs_inputs_sha256)" ]
[ "$(recorded dune_profile)" = release ]
[ "$(recorded dune_subst)" = 1 ]
[ "$(recorded artifact_sha256)" = "$actual_sha" ]
if grep -a -F -q -e '%%NAME%%' -e '%%VERSION%%' "$bundle"; then
  echo "$bundle has unsubstituted version metadata" >&2
  exit 1
fi

if [ -n "$built" ]; then
  for key in format stanc3_src_repo stanc3_src_sha ocaml_version \
             js_of_ocaml_version producer_inputs_sha256 \
             dune_profile dune_subst; do
    [ -n "$(recorded "$key")" ]
    [ "$(recorded "$key")" = "$(_stanc_embed_stamp_value "$built" "$key")" ]
  done
fi
