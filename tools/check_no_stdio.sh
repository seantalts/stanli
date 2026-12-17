#!/usr/bin/env bash
# Builds the runtime objects with STANLI_NO_STDIO defined and fails if any
# of them references an entry point R CMD check forbids in compiled code:
# the standard streams, abort/exit, the assert failure path, sprintf, or the
# C rand family. The objects are stanli_ir_objects, stanli_runtime_objects
# and the sources that only the shared library compiles (capi.cpp,
# function.cpp, build_id.cpp), plus the microjit library (libs/microjit);
# no file among them is exempt. On macOS it also links those objects into a
# scratch library and checks that, because the linker adds code from
# compiler-rt (an availability check there calls __assert_rtn). Not covered:
# stanc_embed_c.cpp (built only with the embedded compiler), and on Linux the
# code that the linker adds from libgcc and a static libstdc++.
#
#   tools/check_no_stdio.sh [build-dir]     (default build-dir: build-no-stdio)
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_DIR=${1:-build-no-stdio}

# The C entry points R CMD check rejects in compiled code, for Linux and
# macOS (so_symbol_names_table in R's src/library/tools/R/sotools.R): the
# stdout/stderr objects and the functions that imply them, sprintf and the
# fortified forms, process exit, the assert failure path, and the C rand
# family. Writes to a FILE* the code opened itself are allowed.
FORBIDDEN=(
  stdout stderr __stdoutp __stderrp printf vprintf puts putchar
  __printf_chk __vprintf_chk sprintf vsprintf __sprintf_chk __vsprintf_chk
  abort exit _exit _Exit
  __assert_fail __assert_fail_base __assert_rtn __assert __assert_c99
  rand srand random srandom srandom_r rand_r srand48
)

EXTRA_FLAGS=()
if command -v ccache >/dev/null 2>&1; then
  EXTRA_FLAGS+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi
# Configuration insists on the pinned compiler, but the runtime objects never
# run it; a stub keeps this check independent of the OCaml build.
if [ ! -x deps/stanc3/stanc ]; then
  EXTRA_FLAGS+=(-DSTANLI_STANC_EXECUTABLE=/usr/bin/true)
fi

# Unix Makefiles provides a target per object file, which builds the shared
# library's own sources without linking it (and so without the embedded
# compiler).
cmake -B "$BUILD_DIR" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-DSTANLI_NO_STDIO -DNDEBUG" \
  "${EXTRA_FLAGS[@]}"
jobs=$(tools/build_jobs.sh)
cmake --build "$BUILD_DIR" --target stanli_ir_objects stanli_runtime_objects \
  microjit --parallel "$jobs"
cmake --build "$BUILD_DIR" --target runtime/src/capi.cpp.o \
  runtime/src/function.cpp.o runtime/src/build_id.cpp.o --parallel "$jobs"

# A symbol is forbidden if either the raw nm name or that name with one
# leading underscore stripped (the Mach-O C-symbol prefix; Linux ELF adds
# none) equals an entry verbatim, or if it demangles to std::cout/std::cerr
# (with or without libc++'s inline ABI namespace).
is_forbidden_symbol() {
  local raw=$1 demangled=$2 stripped f
  raw=${raw%%@@*}
  stripped=${raw#_}
  for f in "${FORBIDDEN[@]}"; do
    [ "$raw" = "$f" ] && return 0
    [ "$stripped" = "$f" ] && return 0
  done
  case "$demangled" in
    std::cout | std::__*::cout | std::cerr | std::__*::cerr) return 0 ;;
  esac
  return 1
}

found=0
# Reports every forbidden symbol that the object or library $1 imports.
check_imports() {
  local file=$1 raw_file demangled_file raw demangled
  raw_file=$(mktemp)
  demangled_file=$(mktemp)
  nm -uP "$file" 2>/dev/null | awk '{print $1}' > "$raw_file"
  c++filt < "$raw_file" > "$demangled_file"

  while IFS=$'\t' read -r raw demangled; do
    [ -z "$raw" ] && continue
    if is_forbidden_symbol "$raw" "$demangled"; then
      echo "forbidden symbol in $file: $demangled ($raw)" >&2
      found=1
    fi
  done < <(paste "$raw_file" "$demangled_file")
  rm -f "$raw_file" "$demangled_file"
}

objects=()
while IFS= read -r -d '' obj; do
  objects+=("$obj")
  check_imports "$obj"
done < <(find "$BUILD_DIR/CMakeFiles/stanli_ir_objects.dir" \
              "$BUILD_DIR/CMakeFiles/stanli_runtime_objects.dir" \
              "$BUILD_DIR/CMakeFiles/stanli_shared.dir" \
              "$BUILD_DIR/libs/microjit/CMakeFiles/microjit.dir" \
              -name '*.o' -print0)

# On macOS the C++ runtime is a system library, so compiler-rt is the only
# toolchain archive that the linker draws code from. The objects leave the
# embedded compiler and the frameworks undefined, so the library resolves
# them at load time; it is never loaded. The shipped library links
# libstdc++ statically on Linux, and the code that brings in is not
# project code, so the step runs only on macOS.
if [ "$(uname -s)" = Darwin ]; then
  linked="$BUILD_DIR/check_no_stdio_linked.dylib"
  cache_value() {
    sed -n "s/^$1:[A-Z]*=//p" "$BUILD_DIR/CMakeCache.txt"
  }
  # The link targets what the objects were compiled for: the same
  # architectures, SDK and deployment target.
  link_flags=(-dynamiclib -Wl,-undefined,dynamic_lookup)
  target=$(cache_value CMAKE_OSX_DEPLOYMENT_TARGET)
  [ -z "$target" ] || link_flags+=(-mmacosx-version-min="$target")
  # CMAKE_OSX_SYSROOT may name an SDK ("macosx") instead of giving its path.
  sysroot=$(cache_value CMAKE_OSX_SYSROOT)
  if [ -n "$sysroot" ] && [ ! -d "$sysroot" ]; then
    sysroot=$(xcrun --sdk "$sysroot" --show-sdk-path)
  fi
  [ -z "$sysroot" ] || link_flags+=(-isysroot "$sysroot")
  IFS=';' read -r -a archs <<< "$(cache_value CMAKE_OSX_ARCHITECTURES)"
  for arch in "${archs[@]+"${archs[@]}"}"; do
    link_flags+=(-arch "$arch")
  done
  cxx=$(cache_value CMAKE_CXX_COMPILER)
  "${cxx:-c++}" "${link_flags[@]}" -o "$linked" "${objects[@]}"
  check_imports "$linked"
fi

if [ "$found" -ne 0 ]; then
  echo "check_no_stdio: forbidden symbols found under STANLI_NO_STDIO" >&2
  exit 1
fi
echo "check_no_stdio: no runtime object or linked library references a" \
  "forbidden symbol"
