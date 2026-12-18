#!/bin/sh
# Installs the stanli command line from a GitHub release.
#
#   curl -fsSL https://raw.githubusercontent.com/seantalts/stanli/main/install.sh | sh
#
# Environment:
#   STANLI_VERSION      the release to install, as 0.38.0 or v0.38.0
#                       (default: the latest release)
#   STANLI_INSTALL_DIR  where to put the executable (default: ~/.local/bin)
#   STANLI_DOWNLOAD_URL the directory that holds the release assets, which
#                       replaces the GitHub release URL (for mirrors and tests)
#
# The script downloads stanli-cli-<os>-<arch>.tar.gz and the release's
# SHA256SUMS, checks the archive against its checksum, and only then
# replaces the installed executable. It supports macOS (arm64, x86_64) and
# Linux (x86_64, aarch64). On Windows, download stanli-cli-windows-x86_64.zip
# from the release page instead (see docs/cli.md).
set -eu

REPO_URL="https://github.com/seantalts/stanli"

say() {
  printf 'stanli install: %s\n' "$*"
}

fail() {
  printf 'stanli install: error: %s\n' "$*" >&2
  exit 1
}

# The platform part of the archive name, as uname spells it on each OS.
platform() {
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Darwin) os=darwin ;;
    Linux) os=linux ;;
    MINGW* | MSYS* | CYGWIN* | Windows*)
      fail "this script is for macOS and Linux; on Windows, download" \
        "stanli-cli-windows-x86_64.zip from $REPO_URL/releases" \
        "(docs/cli.md has a PowerShell one-liner)" ;;
    *) fail "unsupported operating system: $os" ;;
  esac
  case "$arch" in
    x86_64 | amd64) arch=x86_64 ;;
    arm64 | aarch64)
      if [ "$os" = darwin ]; then arch=arm64; else arch=aarch64; fi ;;
    *) fail "unsupported architecture: $arch" ;;
  esac
  printf '%s-%s\n' "$os" "$arch"
}

# The URL of the directory that holds the release assets.
release_url() {
  if [ -n "${STANLI_DOWNLOAD_URL:-}" ]; then
    printf '%s\n' "${STANLI_DOWNLOAD_URL%/}"
  elif [ -n "${STANLI_VERSION:-}" ]; then
    printf '%s/releases/download/v%s\n' "$REPO_URL" "${STANLI_VERSION#v}"
  else
    printf '%s/releases/latest/download\n' "$REPO_URL"
  fi
}

download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    fail "neither curl nor wget is installed"
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d ' ' -f 1
  else
    fail "neither sha256sum nor shasum is installed"
  fi
}

# The checksum that SHA256SUMS lists for file name $2. sha256sum writes
# "<hex>  <name>", or "<hex> *<name>" in binary mode.
listed_sha256() {
  awk -v name="$2" '{
    file = $2
    sub(/^\*/, "", file)
    if (file == name) { print $1; exit }
  }' "$1"
}

on_path() {
  case ":${PATH}:" in
    *":$1:"*) return 0 ;;
    *) return 1 ;;
  esac
}

main() {
  plat=$(platform)
  archive="stanli-cli-$plat.tar.gz"
  base=$(release_url)
  dir="${STANLI_INSTALL_DIR:-$HOME/.local/bin}"

  tmp=$(mktemp -d 2>/dev/null || mktemp -d -t stanli-install)
  staged=""
  trap 'rm -rf "$tmp"; [ -z "$staged" ] || rm -f "$staged"' EXIT
  trap 'exit 1' HUP INT TERM

  say "downloading $base/$archive"
  download "$base/$archive" "$tmp/$archive" ||
    fail "could not download $base/$archive"
  download "$base/SHA256SUMS" "$tmp/SHA256SUMS" ||
    fail "could not download $base/SHA256SUMS"

  want=$(listed_sha256 "$tmp/SHA256SUMS" "$archive")
  [ -n "$want" ] || fail "SHA256SUMS does not list $archive"
  got=$(sha256_of "$tmp/$archive")
  [ "$got" = "$want" ] ||
    fail "checksum mismatch for $archive: expected $want, got $got"
  say "checksum verified"

  mkdir "$tmp/unpacked"
  tar xzf "$tmp/$archive" -C "$tmp/unpacked"
  [ -f "$tmp/unpacked/stanli" ] || fail "$archive holds no stanli executable"

  # Copy next to the target first, so the final rename stays on one file
  # system and replaces the old executable in a single step.
  mkdir -p "$dir"
  staged="$dir/.stanli.tmp.$$"
  cp "$tmp/unpacked/stanli" "$staged"
  chmod 755 "$staged"
  mv -f "$staged" "$dir/stanli"

  version=$("$dir/stanli" --version) ||
    fail "installed $dir/stanli, but it does not run on this machine"
  say "installed $version to $dir/stanli"
  if ! on_path "$dir"; then
    say "$dir is not on your PATH; add it with:"
    # shellcheck disable=SC2016 # $PATH is for the user's shell to expand.
    printf '  export PATH="%s:$PATH"\n' "$dir"
  fi
}

main "$@"
