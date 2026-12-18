#!/usr/bin/env bash
# Installs veclift from an existing build and builds tests/consumer three
# ways: from the install (find_package), as a subdirectory, and through
# FetchContent from this git checkout at its HEAD commit. Each one runs the
# example against veclift::veclift. A copy of veclift inside another
# repository is not a git repository of its own, so there the FetchContent
# step does not run, and the script says so.
#
#   tests/consumer/check.sh BUILD_DIR WORK_DIR [CONFIG] [-- CMAKE_ARGS...]
set -euo pipefail

build=$1 work=$2
config=${3:-Release}
shift $(($# < 3 ? $# : 3))
[ "${1:-}" = "--" ] && shift
# CMake on Windows needs C:/ paths, not the /c/ paths of an MSYS shell.
native() { (cd "$1" && (pwd -W 2>/dev/null || pwd -P)); }
root=$(native "$(dirname "$0")/../..")
mkdir -p "$work"
work=$(native "$work")

cmake --install "$build" --config "$config" --prefix "$work/install"
modes="package subdirectory"
if [ "$(native "$(git -C "$root" rev-parse --show-toplevel 2>/dev/null || echo /)")" = "$root" ]; then
  modes="$modes fetch"
  commit=$(git -C "$root" rev-parse HEAD)
else
  echo "== not a veclift git checkout: FetchContent is not tested"
fi
for mode in $modes; do
  echo "== veclift consumed as: $mode"
  case $mode in
    package) extra=(-DCMAKE_PREFIX_PATH="$work/install") ;;
    subdirectory) extra=() ;;
    fetch) extra=(-DVECLIFT_GIT_TAG="$commit") ;;
  esac
  cmake -S "$root/tests/consumer" -B "$work/$mode" "$@" \
    -DCMAKE_BUILD_TYPE="$config" -DVECLIFT_CONSUME="$mode" ${extra[@]+"${extra[@]}"}
  cmake --build "$work/$mode" --config "$config"
  (cd "$work/$mode" && ctest -C "$config" --output-on-failure)
done
