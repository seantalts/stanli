#!/usr/bin/env bash
# Copies veclift from a checkout of its repository into libs/veclift, or
# with --check, fails when libs/veclift differs from that checkout.
#
#   tools/sync_veclift.sh [--check] PATH_TO_VECLIFT_CHECKOUT
#
# libs/veclift is a verbatim copy of the files below. Change veclift in its
# own repository first, then sync, so the two never diverge. The commit
# that was copied goes into libs/veclift/UPSTREAM.md, the one file that
# exists only on this side.
set -euo pipefail

check=0
if [ "${1:-}" = "--check" ]; then
  check=1
  shift
fi
if [ $# -ne 1 ] || [ ! -f "$1/include/veclift/ir.hpp" ]; then
  echo "usage: $0 [--check] PATH_TO_VECLIFT_CHECKOUT" >&2
  exit 2
fi
src=$(cd "$1" && pwd)
dst="$(cd "$(dirname "$0")/.." && pwd)/libs/veclift"

# Everything that the veclift repository has, except its CI, editor and
# git configuration.
dirs=(cmake examples include src tests)
files=(CMakeLists.txt LICENSE README.md)

if [ "$check" = 1 ]; then
  status=0
  for d in "${dirs[@]}"; do
    diff -r "$src/$d" "$dst/$d" || status=1
  done
  for f in "${files[@]}"; do
    diff "$src/$f" "$dst/$f" || status=1
  done
  for entry in "$dst"/*; do
    name=$(basename "$entry")
    case " ${dirs[*]} ${files[*]} UPSTREAM.md " in
      *" $name "*) ;;
      *) echo "libs/veclift/$name is not in the veclift repository"; status=1 ;;
    esac
  done
  [ "$status" = 0 ] && echo "libs/veclift matches $src"
  exit "$status"
fi

if [ -n "$(git -C "$src" status --porcelain)" ]; then
  echo "$src has uncommitted changes; commit them in veclift first" >&2
  exit 1
fi
commit=$(git -C "$src" rev-parse HEAD)
for d in "${dirs[@]}"; do
  rm -rf "${dst:?}/$d"
  cp -R "$src/$d" "$dst/$d"
done
for f in "${files[@]}"; do
  cp "$src/$f" "$dst/$f"
done
sed -i.bak "s/^Commit: .*/Commit: $commit/" "$dst/UPSTREAM.md"
rm -f "$dst/UPSTREAM.md.bak"
echo "libs/veclift now matches veclift $commit"
