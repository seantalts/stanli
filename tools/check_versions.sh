#!/usr/bin/env bash
# Builds that do not go through CMake take the runtime's version from
# runtime/src/version.hpp. The release commit bumps it with the packages,
# and this checks that it agrees with the Python package's version.
set -euo pipefail
cd "$(dirname "$0")/.."

python=$(sed -n 's/^__version__ = "\([^"]*\)"$/\1/p' python/stanli/__init__.py)
runtime=$(sed -n 's/^#define STANLI_VERSION "\([^"]*\)"$/\1/p' \
          runtime/src/version.hpp)
echo "python/stanli/__init__.py ${python:-<none>}," \
     "runtime/src/version.hpp ${runtime:-<none>}"
[ -n "$python" ] && [ "$python" = "$runtime" ]
