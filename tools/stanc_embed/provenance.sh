#!/usr/bin/env bash
# Shared provenance helpers for the native and browser stanc artifacts.
# This file is sourced by build scripts; it is not intended to be run.

_stanli_embed_repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

stanc_embed_read_setup() {
  local key=${1:?setup key}
  sed -n "s/^${key}=\\([^ ]*\\).*/\\1/p" \
    "$_stanli_embed_repo_root/deps/pins.env"
}

_stanc_embed_sha256_stream() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
  fi
}

_stanc_embed_sha256_file() {
  local path=${1:?file to hash}
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    python3 -c \
      'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' \
      "$path"
  fi
}

_stanc_embed_switch_exists() {
  local opam_switch=${1:?opam switch}
  command -v opam >/dev/null 2>&1 &&
    opam switch list --color=never --short 2>/dev/null |
      tr -d '\r' |
      grep -Fqx "$opam_switch"
}

_stanc_embed_ocaml_version() {
  local opam_switch=${1:?opam switch}
  local version
  version=$(opam exec --switch="$opam_switch" -- ocamlc -version) || return $?
  printf '%s\n' "$version" | tr -d '\r'
}

_stanc_embed_ocaml_target() {
  local opam_switch=${1:?opam switch}
  opam exec --switch="$opam_switch" -- ocamlc -config-var target | tr -d '\r'
}

_stanc_embed_package_version() {
  local opam_switch=${1:?opam switch}
  local package=${2:?opam package}
  opam list --color=never --switch="$opam_switch" --installed --short \
    --columns=version "$package" 2>/dev/null | tr -d '\r'
}

_stanc_embed_stamp_value() {
  local stamp=${1:?provenance stamp}
  local key=${2:?provenance key}
  sed -n "s/^${key}=//p" "$stamp"
}

# Hash both the sorted relative names and contents of every producer input.
# A newly added encoder module or a change to the build recipe therefore
# invalidates an old complete object without another manually maintained list.
stanc_embed_inputs_sha256() {
  (
    cd "$_stanli_embed_repo_root"
    while IFS= read -r input; do
      printf '%s\n%s\n' "$input" "$(_stanc_embed_sha256_file "$input")"
    done < <(
      find compiler/native compiler/ocaml tools/stanc_embed \
        -maxdepth 1 -type f -print |
        LC_ALL=C sort
    )
  ) | _stanc_embed_sha256_stream
}

# Names the directory holding one build of the embedded compiler. Only
# source-derived inputs go in, so the key is known without an opam switch.
stanc_embed_key() {
  printf '%s\n' \
    "stanc3_src_sha=$(stanc_embed_read_setup STANC3_SRC_SHA)" \
    "producer_inputs_sha256=$(stanc_embed_inputs_sha256)" \
    "ocaml_version=$(stanc_embed_read_setup OCAML_VERSION)" |
    _stanc_embed_sha256_stream | cut -c1-16
}

stanc_embed_dir() {
  printf '%s/deps/stanc3/embed/%s\n' "$_stanli_embed_repo_root" \
    "$(stanc_embed_key)"
}

stanc_embed_expected_stamp() {
  local src_sha=${1:-$(stanc_embed_read_setup STANC3_SRC_SHA)}
  local opam_switch=${2:-$(stanc_embed_read_setup OPAM_SWITCH)}
  printf '%s\n' \
    'format=stanli-stanc-embed-v3' \
    "stanc3_src_sha=$src_sha" \
    "producer_inputs_sha256=$(stanc_embed_inputs_sha256)" \
    "ocaml_version=$(_stanc_embed_ocaml_version "$opam_switch")" \
    "ocaml_target=$(_stanc_embed_ocaml_target "$opam_switch")" \
    "dune_version=$(_stanc_embed_package_version "$opam_switch" dune)"
}

stanc_embed_artifact_matches() {
  local object=${1:?embedded object}
  local src_sha=${2:-$(stanc_embed_read_setup STANC3_SRC_SHA)}
  local opam_switch=${3:-$(stanc_embed_read_setup OPAM_SWITCH)}
  local stamp="${object}.stamp"
  [[ -f "$object" && -f "$stamp" ]] || return 1
  if _stanc_embed_switch_exists "$opam_switch"; then
    [[ "$(cat "$stamp")" == \
       "$(stanc_embed_expected_stamp "$src_sha" "$opam_switch")" ]]
    return
  fi

  # A CI cache hit deliberately skips the entire opam installation. In that
  # case validate every source-derived field and the configured OCaml version,
  # while requiring the producing target and Dune version to be recorded.
  [[ "$(_stanc_embed_stamp_value "$stamp" format)" == \
       'stanli-stanc-embed-v3' ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" stanc3_src_sha)" == "$src_sha" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" producer_inputs_sha256)" == \
       "$(stanc_embed_inputs_sha256)" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" ocaml_version)" == \
       "$(stanc_embed_read_setup OCAML_VERSION)" ]] &&
    [[ -n "$(_stanc_embed_stamp_value "$stamp" ocaml_target)" ]] &&
    [[ -n "$(_stanc_embed_stamp_value "$stamp" dune_version)" ]]
}

# What the portable JavaScript compiler is built from: the overlay sources
# and the scripts build_js.sh runs. The native embed's build scripts live
# in the same directory but never feed this artifact, so they are listed
# out explicitly: editing the native build must not invalidate a JS artifact
# it never touched. A new script build_js.sh starts running belongs in this
# list.
stanli_stancjs_inputs() {
  (
    cd "$_stanli_embed_repo_root"
    {
      find compiler/js compiler/ocaml -maxdepth 1 -type f -print
      printf '%s\n' \
        tools/stanc_embed/build_js.sh \
        tools/stanc_embed/fix_static_newline.sh \
        tools/stanc_embed/install_overlay.sh \
        tools/stanc_embed/provenance.sh
    } | LC_ALL=C sort
  )
}

stanli_stancjs_inputs_sha256() {
  (
    cd "$_stanli_embed_repo_root"
    while IFS= read -r input; do
      printf '%s\n%s\n' "$input" "$(_stanc_embed_sha256_file "$input")"
    done < <(stanli_stancjs_inputs)
  ) | _stanc_embed_sha256_stream
}

stanli_stancjs_expected_stamp() {
  local src_repo=${1:?stanc3 source repository}
  local src_sha=${2:?stanc3 source revision}
  local opam_switch=${3:?opam switch}
  local artifact_sha=${4:-}
  local jsoo_version esbuild_version
  jsoo_version=$(_stanc_embed_package_version "$opam_switch" js_of_ocaml)
  esbuild_version=$(stanc_embed_read_setup ESBUILD_VERSION)
  printf '%s\n' \
    'format=stanli-portable-stancjs-v4' \
    "stanc3_src_repo=$src_repo" \
    "stanc3_src_sha=$src_sha" \
    "opam_switch=$opam_switch" \
    "ocaml_version=$(_stanc_embed_ocaml_version "$opam_switch")" \
    "ocaml_target=$(_stanc_embed_ocaml_target "$opam_switch")" \
    "dune_version=$(_stanc_embed_package_version "$opam_switch" dune)" \
    "js_of_ocaml_version=$jsoo_version" \
    "esbuild_version=$esbuild_version" \
    "producer_inputs_sha256=$(stanli_stancjs_inputs_sha256)" \
    'dune_profile=release' \
    'dune_subst=1'
  if [[ -n "$artifact_sha" ]]; then
    printf 'artifact_sha256=%s\n' "$artifact_sha"
  fi
}

stanli_stancjs_artifact_matches() {
  local artifact=${1:?portable stancjs artifact}
  local src_repo=${2:?stanc3 source repository}
  local src_sha=${3:?stanc3 source revision}
  local opam_switch=${4:?opam switch}
  local stamp="${artifact}.stamp"
  [[ -f "$artifact" && -f "$stamp" ]] || return 1
  local actual_sha
  actual_sha=$(_stanc_embed_sha256_file "$artifact")
  if _stanc_embed_switch_exists "$opam_switch"; then
    [[ "$(cat "$stamp")" == \
       "$(stanli_stancjs_expected_stamp \
          "$src_repo" "$src_sha" "$opam_switch" "$actual_sha")" ]]
    return
  fi

  [[ "$(_stanc_embed_stamp_value "$stamp" format)" == \
       'stanli-portable-stancjs-v4' ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" stanc3_src_repo)" == \
       "$src_repo" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" stanc3_src_sha)" == \
       "$src_sha" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" opam_switch)" == \
       "$opam_switch" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" ocaml_version)" == \
       "$(stanc_embed_read_setup OCAML_VERSION)" ]] &&
    [[ -n "$(_stanc_embed_stamp_value "$stamp" ocaml_target)" ]] &&
    [[ -n "$(_stanc_embed_stamp_value "$stamp" dune_version)" ]] &&
    [[ -n "$(_stanc_embed_stamp_value "$stamp" js_of_ocaml_version)" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" esbuild_version)" == \
       "$(stanc_embed_read_setup ESBUILD_VERSION)" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" producer_inputs_sha256)" == \
       "$(stanli_stancjs_inputs_sha256)" ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" dune_profile)" == release ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" dune_subst)" == 1 ]] &&
    [[ "$(_stanc_embed_stamp_value "$stamp" artifact_sha256)" == "$actual_sha" ]]
}
