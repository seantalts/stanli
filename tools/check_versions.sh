#!/usr/bin/env bash
# Builds that do not go through CMake take the runtime's version from
# runtime/src/version.hpp. The release commit bumps it with the packages,
# and this checks that it agrees with the Python package's version.
#
# The R package has the same version, or that version plus ".N" for an
# R-only release, and it pins the runtime of that same release.
set -euo pipefail
cd "$(dirname "$0")/.."

python=$(sed -n 's/^__version__ = "\([^"]*\)"$/\1/p' python/stanli/__init__.py)
runtime=$(sed -n 's/^#define STANLI_VERSION "\([^"]*\)"$/\1/p' \
          runtime/src/version.hpp)
js=$(python3 -c 'import json; print(json.load(open("js/package.json"))["version"])' 2>/dev/null || true)
r=$(sed -n 's/^Version: *\([^ ]*\) *$/\1/p' r/DESCRIPTION)
pin=$(sed -n 's/^stanli_runtime_release <- "\(.*\)"$/\1/p' r/R/install.R)
echo "python/stanli/__init__.py ${python:-<none>}," \
     "runtime/src/version.hpp ${runtime:-<none>}," \
     "js/package.json ${js:-<none>}," \
     "r/DESCRIPTION ${r:-<none>}, r/R/install.R pins ${pin:-<none>}"
[ -n "$python" ]
[ "$python" = "$runtime" ]
[ "$python" = "$js" ]
case "$r" in
  "$python") ;;
  "$python".*[!0-9]*|"$python".0*) exit 1 ;;
  "$python".[1-9]*) ;;
  *) exit 1 ;;
esac
[ "$pin" = "v$python" ]
