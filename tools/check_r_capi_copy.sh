#!/usr/bin/env bash
# The R package builds from r/ alone, so it carries its own copy of the C ABI
# header in r/src/stanli_capi.h. This checks that the copy matches
# runtime/include/stanli/capi.h and that bridge.c takes the type of every
# runtime function from it. Given the compiled bridge (bridge.o or the
# package's shared library), it also checks that the bridge calls no stanli_
# function directly. The runtime is loaded with dlopen, so a direct call
# would not link.
#
#   tools/check_r_capi_copy.sh [bridge.o | stanli.so]
set -euo pipefail
built=${1:-}
if [ -n "$built" ]; then
  built=$(cd "$(dirname "$built")" && pwd)/$(basename "$built")
fi
cd "$(dirname "$0")/.."

if ! cmp runtime/include/stanli/capi.h r/src/stanli_capi.h; then
  echo "r/src/stanli_capi.h must be a copy of runtime/include/stanli/capi.h:" >&2
  echo "  cp runtime/include/stanli/capi.h r/src/stanli_capi.h" >&2
  exit 1
fi

if grep -nE '^static [^=;]*\(\*p_[a-z0-9_]+\)' r/src/bridge.c; then
  echo "r/src/bridge.c declares the function pointers above by hand." >&2
  echo "Declare each as static __typeof__(stanli_name)* p_name;" >&2
  exit 1
fi

if [ -n "$built" ]; then
  undefined=$(nm -u "$built" | awk '{print $NF}' | sed 's/^_//')
  # The bridge calls R and libc, so an empty list means nm read nothing.
  if [ -z "$undefined" ]; then
    echo "nm found no undefined symbols in $built" >&2
    exit 1
  fi
  direct=$(grep -E '^stanli_' <<< "$undefined" || true)
  if [ -n "$direct" ]; then
    echo "$built calls the runtime directly instead of through dl_sym:" >&2
    echo "$direct" >&2
    exit 1
  fi
fi
echo "r/src/stanli_capi.h matches capi.h and bridge.c uses its types"
