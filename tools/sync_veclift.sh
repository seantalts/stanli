#!/usr/bin/env bash
# Keeps libs/veclift and a checkout of the veclift repository in step.
#
#   tools/sync_veclift.sh --hygiene
#   tools/sync_veclift.sh --check  PATH_TO_VECLIFT_CHECKOUT
#   tools/sync_veclift.sh --export PATH_TO_VECLIFT_CHECKOUT
#   tools/sync_veclift.sh --record PATH_TO_VECLIFT_CHECKOUT
#   tools/sync_veclift.sh [--pull] PATH_TO_VECLIFT_CHECKOUT
#
# Stanli changes veclift first (see libs/veclift/UPSTREAM.md): a stanli PR
# edits libs/veclift together with its users, and after it merges,
# --export copies libs/veclift out to the veclift checkout. Commit there,
# then --record writes that commit into UPSTREAM.md.
#
#   --hygiene  fails when the code in libs/veclift refers to stanli: its
#              headers, namespaces, macros or files outside libs/veclift.
#              veclift builds on its own (tests/consumer/check.sh).
#   --check    fails when libs/veclift differs from the checkout.
#   --export   runs --hygiene, then replaces the synced files in the
#              checkout with those of libs/veclift, which must have no
#              uncommitted, untracked or ignored files. It does not commit.
#   --record   checks that the checkout is committed and matches
#              libs/veclift, then writes its HEAD into UPSTREAM.md.
#   --pull     (the default) copies the checkout into libs/veclift and
#              writes its HEAD into UPSTREAM.md, for a change that was made
#              in veclift first.
#
# UPSTREAM.md exists only on this side and is never copied.
set -euo pipefail

usage() {
  sed -n '4,8p' "$0" | sed 's/^# *//' >&2
  exit 2
}

mode=pull
case "${1:-}" in
  --hygiene | --check | --export | --record | --pull)
    mode=${1#--}
    shift
    ;;
  -*) usage ;;
esac

root="$(cd "$(dirname "$0")/.." && pwd)"
lib="$root/libs/veclift"

# Everything that the veclift repository has, except its CI, editor and
# git configuration.
dirs=(cmake examples include src tests)
files=(CMakeLists.txt LICENSE README.md)

hygiene() {
  # Code only: the README may say that stanli uses veclift.
  local pattern='\b(stanli|stan|stanlir)(::|/)|\bSTANLI_|\bstanli_|StanLIR|jit_veclift|\.\./\.\./'
  local hits
  hits=$(grep -rnIE "$pattern" "$lib" \
    --include='*.cpp' --include='*.hpp' --include='*.h' --include='*.cjs' \
    --include='*.js' --include='*.sh' --include='*.cmake' --include='*.in' \
    --include='CMakeLists.txt' || true)
  if [ -n "$hits" ]; then
    echo "libs/veclift refers to stanli; veclift must build on its own:" >&2
    echo "${hits//"$root"\//}" >&2
    return 1
  fi
  echo "libs/veclift has no stanli headers, symbols or paths"
}

if [ "$mode" = hygiene ]; then
  [ $# -eq 0 ] || usage
  hygiene
  exit
fi

if [ $# -ne 1 ] || [ ! -f "$1/include/veclift/ir.hpp" ]; then
  usage
fi
src=$(cd "$1" && pwd)

# Differences between libs/veclift and the checkout, as diff prints them.
compare() {
  local status=0
  for d in "${dirs[@]}"; do
    diff -r "$src/$d" "$lib/$d" || status=1
  done
  for f in "${files[@]}"; do
    diff "$src/$f" "$lib/$f" || status=1
  done
  for entry in "$lib"/*; do
    name=$(basename "$entry")
    case " ${dirs[*]} ${files[*]} UPSTREAM.md " in
      *" $name "*) ;;
      *) echo "libs/veclift/$name is not in the veclift repository"; status=1 ;;
    esac
  done
  return "$status"
}

require_clean() {
  if [ -n "$(git -C "$src" status --porcelain)" ]; then
    echo "$src has uncommitted changes; $1" >&2
    exit 1
  fi
}

# Replaces the synced files of directory $2 with those of directory $1.
copy_tree() {
  for d in "${dirs[@]}"; do
    rm -rf "${2:?}/$d"
    cp -R "$1/$d" "$2/$d"
  done
  for f in "${files[@]}"; do
    cp "$1/$f" "$2/$f"
  done
}

record() {
  sed -i.bak "s/^Commit: .*/Commit: $1/" "$lib/UPSTREAM.md"
  rm -f "$lib/UPSTREAM.md.bak"
}

case "$mode" in
  check)
    compare && echo "libs/veclift matches $src"
    ;;
  export)
    hygiene
    # Only what stanli tracks goes out: no untracked or ignored files.
    if [ -n "$(git -C "$root" status --porcelain --ignored -- libs/veclift)" ]; then
      git -C "$root" status --short --ignored -- libs/veclift >&2
      echo "libs/veclift has uncommitted, untracked or ignored files; commit or remove them first" >&2
      exit 1
    fi
    require_clean "commit or stash them before exporting into it"
    copy_tree "$lib" "$src"
    if [ -z "$(git -C "$src" status --porcelain)" ]; then
      echo "$src already matches libs/veclift"
    else
      git -C "$src" status --short
      echo "Exported libs/veclift into $src. Review and commit there, then"
      echo "run: tools/sync_veclift.sh --record $src"
    fi
    ;;
  record)
    require_clean "commit the export first"
    compare >/dev/null || {
      echo "libs/veclift differs from $src (run --check to see how)" >&2
      exit 1
    }
    commit=$(git -C "$src" rev-parse HEAD)
    record "$commit"
    echo "UPSTREAM.md now records veclift $commit"
    ;;
  pull)
    require_clean "commit them in veclift first"
    commit=$(git -C "$src" rev-parse HEAD)
    copy_tree "$src" "$lib"
    record "$commit"
    echo "libs/veclift now matches veclift $commit"
    ;;
esac
