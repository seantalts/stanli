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

die() {
  echo "$*" >&2
  exit 1
}

mode=pull
case "${1:-}" in
  --hygiene | --check | --export | --record | --pull)
    mode=${1#--}
    shift
    ;;
  -*) usage ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd -P)
lib="$root/libs/veclift"
if [ -d "$lib" ]; then
  lib=$(cd "$lib" && pwd -P)
fi

# Everything that the veclift repository has, except its CI, editor and
# git configuration.
dirs=(cmake examples include src tests)
files=(CMakeLists.txt LICENSE README.md)

hygiene() {
  # Code only: the README may say that stanli uses veclift.
  local pattern='\b(stanli|stan|stanlir)(::|/)|\bSTANLI_|\bstanli_|StanLIR|jit_veclift|\.\./\.\./'
  local hits rc=0
  hits=$(grep -rnIE "$pattern" "$lib" \
    --include='*.cpp' --include='*.hpp' --include='*.h' --include='*.cjs' \
    --include='*.js' --include='*.sh' --include='*.cmake' --include='*.in' \
    --include='CMakeLists.txt') || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "libs/veclift refers to stanli; veclift must build on its own:" >&2
    echo "${hits//"$root"\//}" >&2
    return 1
  elif [ "$rc" -ne 1 ]; then
    echo "hygiene check failed (grep exited with status $rc)" >&2
    return "$rc"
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
src=$(cd "$1" && pwd -P)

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

paths_overlap() {
  local a="$1" b="$2"
  [ "$a" = "$b" ] || [[ "$a/" == "$b/"* ]] || [[ "$b/" == "$a/"* ]]
}

require_separate_checkout() {
  local dest_top root_top
  dest_top=$(git -C "$src" rev-parse --show-toplevel) ||
    die "$src is not a git repository"
  dest_top=$(cd "$dest_top" && pwd -P)
  if [ "$dest_top" != "$src" ]; then
    die "$src is not the root of a git checkout (repository root is $dest_top)"
  fi
  root_top=$(git -C "$root" rev-parse --show-toplevel) ||
    die "$root is not a git repository"
  root_top=$(cd "$root_top" && pwd -P)
  if paths_overlap "$src" "$root_top" || paths_overlap "$src" "$lib"; then
    die "$src overlaps with this repository ($root_top); refusing to proceed"
  fi
}

require_clean() {
  local status_out
  status_out=$(git -C "$src" status --porcelain) ||
    die "failed to inspect git status of $src"
  if [ -n "$status_out" ]; then
    die "$src has uncommitted changes; $1"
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
    require_separate_checkout
    hygiene
    # Only what stanli tracks goes out: no untracked or ignored files.
    lib_status=$(git -C "$root" status --porcelain --ignored -- libs/veclift) ||
      die "failed to inspect git status of libs/veclift"
    if [ -n "$lib_status" ]; then
      printf '%s\n' "$lib_status" >&2
      die "libs/veclift has uncommitted, untracked or ignored files; commit or remove them first"
    fi
    require_clean "commit or stash them before exporting into it"
    dest_ignored=$(git -C "$src" status --porcelain --ignored=matching -- "${dirs[@]}" "${files[@]}") ||
      die "failed to inspect ignored files in $src"
    if [ -n "$dest_ignored" ]; then
      printf '%s\n' "$dest_ignored" >&2
      die "$src has ignored files in synced paths; remove them before exporting into it"
    fi
    copy_tree "$lib" "$src"
    post_status=$(git -C "$src" status --porcelain) ||
      die "failed to inspect git status of $src after export"
    if [ -z "$post_status" ]; then
      echo "$src already matches libs/veclift"
    else
      printf '%s\n' "$post_status"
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
    commit=$(git -C "$src" rev-parse HEAD) ||
      die "failed to resolve HEAD in $src"
    record "$commit"
    echo "UPSTREAM.md now records veclift $commit"
    ;;
  pull)
    require_separate_checkout
    require_clean "commit them in veclift first"
    commit=$(git -C "$src" rev-parse HEAD) ||
      die "failed to resolve HEAD in $src"
    copy_tree "$src" "$lib"
    record "$commit"
    echo "libs/veclift now matches veclift $commit"
    ;;
esac
