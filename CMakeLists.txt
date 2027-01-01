cmake_minimum_required(VERSION 3.16)

# Before project(): the deployment target is baked in at compiler-probe
# time. Left alone it defaults to whatever the build machine runs, so the
# wheel would claim a floor it does not honor. Must agree with the
# platform tags in tools/build_wheel.sh. MACOSX_DEPLOYMENT_TARGET in the
# environment still wins.
execute_process(COMMAND uname -s OUTPUT_VARIABLE _host_os
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(_host_os STREQUAL "Darwin" AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET}
                             AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  execute_process(COMMAND uname -m OUTPUT_VARIABLE _host_arch
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_host_arch STREQUAL "arm64")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "" FORCE)
  else()
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "" FORCE)
  endif()
endif()

project(stanli C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The one exception: walnuts.cpp wraps the vendored walnutpie headers,
# which are written against C++20 concepts. It includes no stan-math --
# just the executor interface and Eigen -- so the newer standard stays
# contained to that translation unit.
set_source_files_properties(runtime/src/walnuts.cpp PROPERTIES
  COMPILE_OPTIONS "-std=c++20"
  INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/runtime/ext)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Sanitizers, for running the test suite under. Empty by default and never
# a shipped flavour: this is a way to run ctest, not a build anyone
# installs, so it deliberately does not touch the build id.
#
# Global rather than an option on the stanmath interface target, because
# the bugs worth catching do not respect target boundaries -- the vendored
# SUNDIALS C and the C++20 walnuts translation unit have to be
# instrumented on the same terms as the kernels.
#
# Address is what the two memory bugs that reached main in August wanted:
# both produced WRONG NUMBERS rather than a crash in the common case (a
# GLM outcome mapped `rows` integers out of a 3-integer group; the island
# register file handed out a var from an already-recovered nested tape),
# and only the first of those is a heap overflow ASan can see. The second
# is invisible to any sanitizer, because stan-math's arena recovers by
# rewinding a bump pointer (stack_alloc.hpp recover_nested) and never
# returns the bytes to the allocator.
#
# `address,undefined` works too, and is clean: all 51 tests pass with zero
# runtime errors on Apple clang 17, arm64, with -fno-sanitize-recover
# below in force. CI runs `address,signed-integer-overflow` rather than the
# whole `undefined` group because the group has not been tried on the
# Linux toolchain, whose UBSan differs. The one check covers size arithmetic
# on untrusted input: an `n * k` that wraps lets short arrays pass a length
# check, which is how the low-rank whitening entry points read out of bounds
# (#693).
set(STANLI_SANITIZE "" CACHE STRING
    "Sanitizers to build the tests with, e.g. `address` (empty: none)")
if(STANLI_SANITIZE)
  # -g even in Release: a sanitizer report without a symbolized stack is a
  # bug number nobody can act on. Respect an explicit -g* flag (such as -g1)
  # so we do not upgrade line tables to full debug info.
  set(_stanli_san_g_flag)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _stanli_bt_upper)
  set(_stanli_cxx_flags_eff "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_stanli_bt_upper}}")
  if(NOT _stanli_cxx_flags_eff MATCHES "(^| )-g($| |[0-3]|gdb|line-tables-only)")
    list(APPEND _stanli_san_g_flag -g)
  endif()
  add_compile_options(-fsanitize=${STANLI_SANITIZE} -fno-omit-frame-pointer ${_stanli_san_g_flag})
  add_link_options(-fsanitize=${STANLI_SANITIZE})
  # UndefinedBehaviorSanitizer prints and CARRIES ON by default, so a
  # suite that trips it still exits 0 and CI still goes green. Trap it
  # instead: a check nobody's exit code depends on is the failure this
  # whole job exists to close. `all` covers a single check named on its
  # own, such as signed-integer-overflow, as well as the `undefined`
  # group; ASan and TSan do not recover either way.
  add_compile_options(-fno-sanitize-recover=all)
endif()

# libFuzzer executables for the parsers that read untrusted bytes (the
# fuzz_* targets below). Every build replays their seed corpora as tests;
# this option builds the fuzzers themselves and gives the whole runtime
# libFuzzer's coverage instrumentation. libFuzzer ships with LLVM's Clang
# only: Apple's Clang and GCC have no runtime for it.
option(STANLI_FUZZ "Build the libFuzzer targets (LLVM Clang only)" OFF)
if(STANLI_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "STANLI_FUZZ needs LLVM's Clang, not "
            "${CMAKE_CXX_COMPILER_ID}")
  endif()
  if(NOT STANLI_SANITIZE MATCHES "address")
    message(FATAL_ERROR "STANLI_FUZZ needs AddressSanitizer: configure with "
            "-DSTANLI_SANITIZE=address,signed-integer-overflow")
  endif()
  add_compile_options(-fsanitize=fuzzer-no-link)
endif()

if(MINGW)
  # Keep source lines without duplicating full type information in every test.
  add_compile_options("$<$<CONFIG:RelWithDebInfo>:-g1>")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # GNU ld warns about differently padded COMDAT sections when Clang
    # objects link static libstdc++. Use LLVM's linker for this toolchain.
    # https://github.com/llvm/llvm-project/issues/171026
    add_link_options(-fuse-ld=lld)
  endif()
endif()

set(DEPS ${CMAKE_CURRENT_SOURCE_DIR}/deps)
file(GLOB _eigen ${DEPS}/math/lib/eigen_*)
file(GLOB _boost ${DEPS}/math/lib/boost_*)
file(GLOB _sundials ${DEPS}/math/lib/sundials_*)
file(GLOB _tbb ${DEPS}/math/lib/tbb_*)

# std::thread in nuts.cpp (parallel chains). libstdc++ needs -pthread at
# LINK time for it, and every consumer of the static library inherits the
# translation unit whether or not it ever starts a chain -- so this is
# PUBLIC on the libraries rather than added per executable. macOS hides
# the requirement (pthreads live in libSystem), which is why this only
# ever fails on Linux, and only in CI.
#
# Not under Emscripten: wasm threads need -pthread plus a
# cross-origin-isolated page, thread_safe_build() is false there, and
# emscripten's libc resolves the symbols without the flag.
if(NOT EMSCRIPTEN)
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
endif()

# Everything that includes stan-math (or stan) links this interface target.
add_library(stanmath INTERFACE)
target_include_directories(stanmath INTERFACE
  ${DEPS}/math
  ${DEPS}/stan/src
  ${DEPS}/stan/lib/rapidjson_1.1.0
  ${_eigen}
  ${_boost}
  ${_sundials}/include
  ${_tbb}/include)
target_compile_definitions(stanmath INTERFACE _REENTRANT BOOST_DISABLE_ASSERTS)
# Match Stan Math's TBB configuration on Windows ARM64 for every consumer
# of the vendored headers, including runtime, tool, test, and PCH targets.
if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^([Aa][Rr][Mm]64|[Aa][Aa][Rr][Cc][Hh]64)$")
  target_compile_definitions(stanmath INTERFACE TBB_USE_GCC_BUILTINS=1)
endif()
# Boost's default policy evaluates double in long double. On x86 that's the
# hardware 80-bit type, which is what CmdStan's reference results are
# computed with. Elsewhere long double is software binary128, whose epsilon
# sets the series length in hypergeometric_pFq and makes it slow.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$")
  target_compile_definitions(stanmath INTERFACE BOOST_MATH_PROMOTE_DOUBLE_POLICY=false)
endif()
# Pin FP contraction off: clang otherwise forms FMAs differently across
# template instantiations of the same math, which breaks bitwise parity
# between the kernels and the var-path references (measured: 2 ULP on
# eight-schools d/dmu). Cost is well inside the performance budget.
target_compile_options(stanmath INTERFACE -ffp-contract=off)

# Clang can speculate every pow() in the recorder's piecewise CDF formulas,
# evaluating unused tail approximations on ordinary inputs. Preserve libm's
# errno contract in these shards so expensive calls stay in their branches.
# This keeps the pinned formulas without fast-math. GCC already
# defaults to math-errno. Keep the browser's independent size policy below.
if(NOT EMSCRIPTEN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set_property(SOURCE
    runtime/kernels/densities_cdf_a.cpp
    APPEND PROPERTY COMPILE_OPTIONS -fmath-errno)
endif()

# The STANLI_* environment variables that turn passes off, force paths, set
# tuning limits or print diagnostics (runtime/include/stanli/debug_switch.hpp).
# Tests and investigations use them. OFF, the default and what packaging
# builds use, compiles them out, so the runtime's behavior cannot change
# through the environment. The tests that use them carry the debug_switches
# label (STANLI_DEBUG_SWITCH_TESTS below). In an OFF build a case that needs a
# switch skips itself (tests/env_helpers.hpp), and a test whose every case
# needs one is built but not registered with CTest; tools/dev_setup.sh
# configures ON. STANLI_NO_INTERPRETER is not a developer switch.
option(STANLI_DYN_TELEMETRY "Enable dynamic-container op execution counters" OFF)
if(STANLI_DYN_TELEMETRY)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _stanli_build_type_upper)
  if(_stanli_build_type_upper STREQUAL "RELEASE" OR
     _stanli_build_type_upper STREQUAL "RELWITHDEBINFO" OR
     _stanli_build_type_upper STREQUAL "MINSIZEREL")
    message(FATAL_ERROR
      "STANLI_DYN_TELEMETRY is excluded from Release builds "
      "(CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE})")
  endif()
  add_compile_definitions(
    $<$<NOT:$<CONFIG:Release,RelWithDebInfo,MinSizeRel>>:STANLI_DYN_TELEMETRY=1>)
endif()

option(STANLI_DEBUG_SWITCHES
  "Read the developer STANLI_* environment switches" OFF)
if(NOT STANLI_DEBUG_SWITCHES)
  target_compile_definitions(stanmath INTERFACE STANLI_NO_DEBUG_SWITCHES=1)
endif()
set(STANLI_DEBUG_SWITCH_TESTS)

# Chains in threads. stan-math's autodiff stack is a plain static unless
# STAN_THREADS is defined, in which case it is thread_local (__thread on
# gcc/clang). The legacy kernels and tape islands build NESTED var tapes
# on that stack, so without this two chains in two threads share one tape
# and corrupt each other -- which is why stanli_thread_safe() exists and
# why num_threads is CLAMPED rather than honoured on a build without it.
#
# On by default, because the cost was measured and is not there. The TLS
# indirection lands on every var operation, so the model to worry about
# is one dominated by the nested-tape path: a 200-step ordered_logistic
# recurrence spending 72% of its gradient inside a legacy op measured
# 44,695 ns without and 44,370 ns with, and eight schools 221.4 against
# 223.0 -- noise in both directions. Against that, 8 chains on 8 threads
# is 5.9x, and the output is byte-identical to the sequential run.
#
# Those numbers are for executables. A Linux x86-64 shared library, which
# R and Python load, defaults to global-dynamic TLS: every access calls
# __tls_get_addr. That made the brms DDM-4 gradient 1.3x slower than a
# build without threads. TLS descriptors (-mtls-dialect=gnu2) resolve to a
# constant offset when the library gets static TLS and fall back to the
# general path when it does not, so loading never fails. With them the
# library matches the build without threads. aarch64 uses descriptors
# already.
#
# Off under Emscripten: wasm threads need -pthread and a
# cross-origin-isolated page, and the browser build runs one chain per
# worker instead.
option(STANLI_THREADS
  "thread_local autodiff stack: parallel chains (measured free; see docs/benchmarks.md)"
  ON)
if(STANLI_THREADS AND NOT EMSCRIPTEN)
  target_compile_definitions(stanmath INTERFACE STAN_THREADS=1)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-mtls-dialect=gnu2 STANLI_HAVE_TLSDESC)
    if(STANLI_HAVE_TLSDESC)
      target_compile_options(stanmath INTERFACE -mtls-dialect=gnu2)
    endif()
  endif()
endif()

# Apple's Accelerate framework for stanli's large dense kernels: matrix
# products, matrix-vector products, the Cholesky factor and its adjoint, and
# the triangular inverse in multi_normal_cholesky. A pass at the end of
# lowering gives an op a separate opcode when its sizes are above that
# operation's threshold (runtime/src/dense_blas.cpp); every other op runs the
# same code as a build without the option. Eigen itself does not call BLAS.
# On by default only for Apple silicon, where the thresholds were measured.
# Intel Macs have Accelerate too and may turn it on; nothing there has been
# timed.
set(_stanli_accelerate_default OFF)
if(APPLE AND NOT EMSCRIPTEN AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"
   AND (NOT CMAKE_OSX_ARCHITECTURES OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"))
  set(_stanli_accelerate_default ON)
endif()
option(STANLI_ACCELERATE
  "Call Apple's Accelerate from the large dense kernels (macOS; default on Apple silicon)"
  ${_stanli_accelerate_default})
if(STANLI_ACCELERATE AND (NOT APPLE OR EMSCRIPTEN))
  message(FATAL_ERROR "STANLI_ACCELERATE needs a native macOS build")
endif()
if(STANLI_ACCELERATE)
  target_compile_definitions(stanmath INTERFACE STANLI_ACCELERATE=1)
  target_link_libraries(stanmath INTERFACE "-framework Accelerate")
endif()

if(EMSCRIPTEN)
  target_compile_options(stanmath INTERFACE -fwasm-exceptions)
  # SIMD128. Measured with tools/bench_wasm.cjs on this machine: geomean
  # 457 -> 449 ns/gradient over the fixtures, radon_pooled 107.9 -> 105.7
  # us, nes 29.1 -> 25.9 us (11%), for 0.03 MB gzipped. The reason it is
  # safe is the interesting part: every corpus model's gradients come out
  # BITWISE identical to the scalar build (checked through
  # tools/wasm_check.sh against the CmdStan references, and directly on
  # radon_pooled and nes at three points each). With -ffp-contract=off
  # still in force the vectorization Eigen takes here is elementwise, and
  # elementwise is order-preserving; a vectorized reduction would
  # reassociate and would have shown up immediately. Baseline support is
  # Chrome 91, Firefox 89, Safari 16.4.
  target_compile_options(stanmath INTERFACE -msimd128)
  # The density kernels instantiate every activity mask times every shape
  # times summed/elementwise: 21 MB of object at -O3. The browser build
  # trades their straight-line speed for size.
  set_source_files_properties(
    runtime/kernels/densities_cdf_a.cpp
    PROPERTIES COMPILE_OPTIONS -Oz)
  # stan-math's rev core includes TBB 2020 headers unconditionally, and
  # that TBB predates wasm: its machine layer selects by OS macro and
  # errors out on anything unknown. Steer it to the portable
  # __atomic-builtins port (machine/gcc_generic.h), which sits behind the
  # __linux__ branch. Emscripten's libc is musl, so the pretense is thin.
  target_compile_definitions(stanmath INTERFACE
    __linux__=1 TBB_USE_GCC_BUILTINS=1)
endif()

# A webR side module needs relocatable code in every object that reaches the
# final wasm dylib. Make the mode self-contained instead of relying on callers
# to remember a second CMake flag; the ordinary browser build stays non-PIC.
option(STANLI_WASM_SIDE
  "Build libstanli.so as an Emscripten side module for webR" OFF)
if(EMSCRIPTEN AND STANLI_WASM_SIDE)
  add_compile_definitions(STANLI_WASM_SIDE=1)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  # webR puts every side module in one symbol table, and the first module
  # to define a name wins. wasm-ld exports and imports every default-visibility
  # symbol of a side module whatever EXPORTED_FUNCTIONS says, so without
  # hidden visibility an rstan model from another package would use stanli's
  # Stan Math (#652). EXPORTED_FUNCTIONS still exports the C API.
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  # SUNDIALS marks its API visibility("default") unless built static.
  add_compile_definitions(SUNDIALS_STATIC_DEFINE)
endif()

# The native JIT (runtime/src/jit_veclift*.cpp over libs/veclift): plain
# C++17 that generates ARM64 or x86-64 machine code, with no toolchain beyond
# the C++ compiler. It defaults to ON for the hosts whose executable memory
# libs/veclift/src/exec.cpp can map (macOS and Linux on ARM64 or x86-64,
# Windows on x86-64) and to OFF elsewhere, where the interpreter runs every
# program. The browser builds always have the WebAssembly backend instead
# (STANLI_HAS_WASM_JIT below). At run time STANLI_DISABLE_JIT=1 turns it off.
set(_stanli_jit_possible OFF)
if(EMSCRIPTEN OR STANLI_WASM_SIDE)
  set(_stanli_jit_why "Emscripten builds use the WebAssembly backend")
else()
  # The architectures of the build: CMAKE_OSX_ARCHITECTURES when set (a
  # cross or universal macOS build), else the target processor.
  set(_stanli_jit_archs ${CMAKE_OSX_ARCHITECTURES})
  if(NOT _stanli_jit_archs)
    set(_stanli_jit_archs ${CMAKE_SYSTEM_PROCESSOR})
  endif()
  # As libs/veclift/src/exec.cpp: executable memory on macOS, Linux
  # (with Android) and Windows only.
  set(_stanli_jit_possible ON)
  if(WIN32)
    set(_stanli_jit_ok_re "^(amd64|x86_64|x64)$")
  elseif(APPLE OR CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
    set(_stanli_jit_ok_re "^(aarch64|arm64|amd64|x86_64|x64)$")
  else()
    set(_stanli_jit_ok_re "^$")
  endif()
  foreach(_arch IN LISTS _stanli_jit_archs)
    string(TOLOWER "${_arch}" _arch)
    if(NOT _arch MATCHES "${_stanli_jit_ok_re}")
      set(_stanli_jit_possible OFF)
      set(_stanli_jit_why "no native JIT for ${_arch} on ${CMAKE_SYSTEM_NAME}")
    endif()
  endforeach()
endif()
if(NOT DEFINED STANLI_ENABLE_JIT)
  set(STANLI_ENABLE_JIT ${_stanli_jit_possible} CACHE BOOL
      "Build the native JIT (ARM64 and x86-64 hosts)")
  if(NOT _stanli_jit_possible AND NOT (EMSCRIPTEN OR STANLI_WASM_SIDE))
    message(STATUS "STANLI_ENABLE_JIT: OFF (${_stanli_jit_why})")
  endif()
elseif(STANLI_ENABLE_JIT AND (EMSCRIPTEN OR STANLI_WASM_SIDE))
  message(WARNING "STANLI_ENABLE_JIT is not supported for Emscripten builds, "
                  "which use the WebAssembly backend; turning it OFF")
  set(STANLI_ENABLE_JIT OFF CACHE BOOL
      "Build the native JIT (ARM64 and x86-64 hosts)" FORCE)
elseif(STANLI_ENABLE_JIT AND NOT _stanli_jit_possible)
  message(FATAL_ERROR "-DSTANLI_ENABLE_JIT=ON: ${_stanli_jit_why}. "
                      "Configure with -DSTANLI_ENABLE_JIT=OFF.")
endif()
if(EMSCRIPTEN OR STANLI_WASM_SIDE)
  set(STANLI_ENABLE_JIT OFF)
endif()
if(STANLI_ENABLE_JIT)
  message(STATUS "STANLI_ENABLE_JIT: ON")
endif()

# Which sources make up the runtime: cmake/StanliSources.cmake, which
# tools/build_cran_tarball.py reads too.
include(cmake/StanliSources.cmake)

# The distributable shared library: C ABI + all kernels, TBB stubbed
# (single-threaded until the payload ships real TBB).
# SUNDIALS (CVODES) for the ODE integrators: the same translation units
# CmdStan compiles, minus the profiler and the Fortran shims. Built once
# into a static library and linked into both stanli targets.
file(GLOB SUNDIALS_SRC
  ${_sundials}/src/arkode/*.c
  ${_sundials}/src/cvodes/*.c
  ${_sundials}/src/idas/*.c
  ${_sundials}/src/kinsol/*.c
  ${_sundials}/src/sundials/*.c
  ${_sundials}/src/nvector/serial/*.c
  ${_sundials}/src/sunmatrix/band/*.c
  ${_sundials}/src/sunmatrix/dense/*.c
  ${_sundials}/src/sunlinsol/band/*.c
  ${_sundials}/src/sunlinsol/dense/*.c
  ${_sundials}/src/sunnonlinsol/newton/*.c
  ${_sundials}/src/sunnonlinsol/fixedpoint/*.c)
list(FILTER SUNDIALS_SRC EXCLUDE REGEX "sundials_profiler\\.c$")
list(FILTER SUNDIALS_SRC EXCLUDE REGEX "/f(nvector|sunmatrix|sunlinsol|sunnonlinsol)")
# The serial vector again at fixed lengths 1 to 4, with SUNDIALS' own flags
# (runtime/kernels/fixed_nvector_body.h).
list(APPEND SUNDIALS_SRC ${STANLI_FIXED_NVECTOR_SOURCES})
add_library(sundials STATIC ${SUNDIALS_SRC})
target_include_directories(sundials PUBLIC ${_sundials}/include
                           PRIVATE ${_sundials}/src ${_sundials}/src/sundials)
# stan-math patches sundials' logging through this header, which the
# upstream C sources expect to be force-included (as CmdStan does).
target_compile_options(sundials PRIVATE -w -ffp-contract=off
  -include ${_sundials}/include/stan_sundials_printf_override.hpp)
set_target_properties(sundials PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Identifies this runtime binary, for callers that cache artifacts next to
# the library that produced them (the BridgeStan payload carries it).
# build_id.cpp prefixes the C ABI version; this part names the source and
# the platform, plus "-threads" for a thread-safe build, the one build
# choice that changes what the same source produces. Uncommitted edits do
# not move it -- it identifies a build of the project, not a working tree.
execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=12 HEAD
                OUTPUT_VARIABLE STANLI_GIT_SHA
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT STANLI_GIT_SHA)
  set(STANLI_GIT_SHA "nogit")
endif()
set(STANLI_BUILD_SOURCE
  "${STANLI_GIT_SHA}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
if(STANLI_THREADS)
  string(APPEND STANLI_BUILD_SOURCE "-threads")
endif()

# Only this tiny translation unit reads the build id. Keeping this definition
# source-scoped is important: the id contains the git SHA, so placing it on a
# runtime target invalidates every stan-math-heavy object on every commit even
# when none of those sources or headers changed.
set_source_files_properties(runtime/src/build_id.cpp PROPERTIES
  COMPILE_DEFINITIONS STANLI_BUILD_SOURCE="${STANLI_BUILD_SOURCE}")


# The JIT needs libs/veclift, which native builds have with
# STANLI_ENABLE_JIT and the Emscripten builds always have.
if(STANLI_ENABLE_JIT OR EMSCRIPTEN)
  list(APPEND STANLI_IR_SOURCES ${STANLI_JIT_SOURCES})
endif()
if(MSVC)
  set_source_files_properties(${STANLI_IR_SOURCES}
    PROPERTIES COMPILE_OPTIONS "/we4062")
else()
  set_source_files_properties(${STANLI_IR_SOURCES}
    PROPERTIES COMPILE_OPTIONS "-Werror=switch")
  set_source_files_properties(
    runtime/src/unity_stanlir_core.cpp
    runtime/src/stanlir_stage.cpp
    PROPERTIES COMPILE_OPTIONS "-Werror=switch;-Werror=switch-enum")
endif()
if(EMSCRIPTEN)
  # One-shot MIR/StanLIR compiler passes and the fallback interpreter do not
  # run in the steady-state WASM JIT gradient loop. Compiling them at -Oz
  # shrinks stanli.wasm significantly and keeps their loop bodies compact so
  # model prep does not flood V8's background TurboFan tier-up queue ahead of
  # the JIT-emitted gradient module.
  set_property(SOURCE
    runtime/src/stanlir_ad.cpp
    runtime/src/unity_stanlir_passes.cpp
    runtime/src/jit_veclift.cpp
    runtime/src/jit_veclift_ops.cpp
    runtime/src/jit_veclift_vec.cpp
    runtime/src/jit_veclift_block.cpp
    runtime/src/stanlir_interp.cpp
    runtime/src/unity_stanlir_build.cpp
    runtime/src/unity_stanlir_core.cpp
    runtime/src/unity_mir.cpp
    runtime/src/stanlir_builder.cpp
    runtime/src/stanlir_stage.cpp
    APPEND PROPERTY COMPILE_OPTIONS -Oz)
endif()
if(NOT EMSCRIPTEN)
  list(APPEND STANLI_RUNTIME_SOURCES ${STANLI_BRIDGESTAN_SOURCES})
endif()

add_library(stanli_ir_objects OBJECT ${STANLI_IR_SOURCES})
target_include_directories(stanli_ir_objects PRIVATE runtime/include libs/veclift/include)
target_link_libraries(stanli_ir_objects PRIVATE stanmath)
# Let GCC evaluate both arms of floating-point selects in block_math.cpp
# (block_inv_logit, block_log1p_exp) so the shipped SSE2 build auto-vectorizes
# instead of leaving them scalar under -ftrapping-math. Scoped to
# block_math.cpp (not stanmath INTERFACE) so external Stan Math/Services
# callers keep their default flags. Assumes the standard masked-FP-exception
# environment; clang already defaults to -fno-trapping-math.
set_property(SOURCE runtime/src/block_math.cpp APPEND PROPERTY
             COMPILE_OPTIONS -fno-trapping-math)
# On Linux x86-64 (GCC/Clang), align functions to 64 bytes and loops to 32
# bytes across the hot matrix, elementwise, density, GLM, and block_math
# kernels to reduce front-end fetch/decode stalls from linker placement.
# Placed after the COMPILE_OPTIONS overrides above (STANLI_IR_SOURCES and
# block_math.cpp) so appending keeps those flags intact.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND
   CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-falign-functions=64 STANLI_HAVE_ALIGN_FUNCTIONS)
  check_cxx_compiler_flag(-falign-loops=32 STANLI_HAVE_ALIGN_LOOPS)
  set(_stanli_align_flags)
  if(STANLI_HAVE_ALIGN_FUNCTIONS)
    list(APPEND _stanli_align_flags -falign-functions=64)
  endif()
  if(STANLI_HAVE_ALIGN_LOOPS)
    list(APPEND _stanli_align_flags -falign-loops=32)
  endif()
  if(_stanli_align_flags)
    # The matrix_solve files were not part of matrix_fns.cpp and keep the
    # default; unity_probability.cpp is excluded because aligning it regressed
    # brms_mm and brms_mm_weights in x86-64 ABBA sweeps.
    set(_aligned ${STANLI_MATRIX_KERNEL_SOURCES}
      runtime/kernels/densities_cdf_a.cpp
      runtime/kernels/unity_kernels_misc.cpp
      runtime/kernels/fused_glm_gather.cpp
      runtime/kernels/unity_constrain.cpp
      runtime/kernels/unity_ode.cpp
      runtime/src/block_math.cpp
      runtime/src/stanlir_interp.cpp
      runtime/src/jit_helpers.cpp)
    list(FILTER _aligned EXCLUDE REGEX "matrix_solve")
    set_property(SOURCE ${_aligned}
                 APPEND PROPERTY COMPILE_OPTIONS ${_stanli_align_flags})
  endif()
endif()
if(STANLI_ENABLE_JIT)
  # veclift and veclift_blas are defined further down (libs/veclift); every
  # library built from these objects links them as well.
  target_link_libraries(stanli_ir_objects PRIVATE veclift_blas)
  target_compile_definitions(stanli_ir_objects PRIVATE STANLI_HAS_JIT=1)
elseif(EMSCRIPTEN)
  target_link_libraries(stanli_ir_objects PRIVATE veclift)
  target_compile_definitions(stanli_ir_objects PRIVATE STANLI_HAS_WASM_JIT=1)
else()
  target_compile_definitions(stanli_ir_objects PRIVATE STANLI_NO_JIT_TIER1_BUILD=1)
endif()
if(NOT EMSCRIPTEN)
  target_link_libraries(stanli_ir_objects PRIVATE Threads::Threads)
  set_target_properties(stanli_ir_objects PROPERTIES
                        POSITION_INDEPENDENT_CODE ON)
endif()

# Lightweight static library of StanLIR IR objects for pure IR unit tests that
# do not need Stan Math kernels, SUNDIALS or the full runtime.
add_library(stanli_ir STATIC
  $<TARGET_OBJECTS:stanli_ir_objects>)
target_include_directories(stanli_ir PUBLIC runtime/include libs/veclift/include)
target_link_libraries(stanli_ir PUBLIC stanmath)
if(STANLI_ENABLE_JIT)
  target_link_libraries(stanli_ir PRIVATE veclift_blas)
elseif(EMSCRIPTEN)
  target_link_libraries(stanli_ir PRIVATE veclift)
else()
  target_compile_definitions(stanli_ir PUBLIC STANLI_NO_JIT_TIER1_BUILD=1)
endif()
if(NOT EMSCRIPTEN)
  target_link_libraries(stanli_ir PUBLIC Threads::Threads)
endif()

# One runtime source inventory. The implementation is compiled once as a PIC
# object library and reused by the shared library and the test/static library.
# These targets intentionally keep separate link behavior; recompiling every
# stan-math-heavy translation unit merely to change the final archive kind
# used to make a clean native build do the expensive half of its work twice.
add_library(stanli_runtime_objects OBJECT ${STANLI_RUNTIME_SOURCES})
target_include_directories(stanli_runtime_objects PRIVATE runtime/include libs/veclift/include)
target_link_libraries(stanli_runtime_objects PRIVATE stanmath)
if(NOT STANLI_ENABLE_JIT AND NOT EMSCRIPTEN)
  target_compile_definitions(stanli_runtime_objects PRIVATE
                             STANLI_NO_JIT_TIER1_BUILD=1)
endif()
if(STANLI_ENABLE_JIT)
  target_compile_definitions(stanli_runtime_objects PRIVATE STANLI_HAS_JIT_BLAS=1)
endif()
# Selective runtime AVX2 dispatch (non-FMA): only avx2_dispatch_kernels.cpp
# compiles with -mavx2 -mno-fma; the rest of the runtime stays baseline
# x86-64 (SSE2) and preserves IEEE mul+add rounding parity.
# macOS already uses Apple Accelerate (and Intel macOS x86-64 Clang+Accelerate
# drifts past kronecker_gp's 3.3e-2 eigenvectors_sym gate under AVX2 dispatch),
# so restrict selective AVX2 dispatch to non-Apple x86-64 GCC/Clang builds.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND
   NOT APPLE AND
   NOT EMSCRIPTEN AND
   (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang") AND
   NOT STANLI_NO_AVX2_DISPATCH)
  target_sources(stanli_runtime_objects PRIVATE
    runtime/kernels/avx2_dispatch_kernels.cpp)
  set_source_files_properties(
    runtime/kernels/avx2_dispatch_kernels.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mno-fma")
  target_compile_definitions(stanli_runtime_objects PRIVATE STANLI_HAS_AVX2_DISPATCH=1)
  target_compile_definitions(stanli_ir_objects PRIVATE STANLI_HAS_AVX2_DISPATCH=1)
endif()
if(NOT EMSCRIPTEN)
  # Preserve Threads::Threads' compile requirements (notably -pthread on
  # Linux) now that these sources are compiled outside their final targets.
  target_link_libraries(stanli_runtime_objects PRIVATE Threads::Threads)
endif()
# Native objects also land in stanli_shared. Emscripten's browser build should
# remain non-PIC, while the webR configuration opts into PIC globally.
if(NOT EMSCRIPTEN)
  set_target_properties(stanli_runtime_objects PROPERTIES
                        POSITION_INDEPENDENT_CODE ON)
endif()

# This tiny compatibility definition used to be compiled into every test and
# tool separately (more than sixty times). An object library retains the
# required per-executable symbol while compiling its source only once.
add_library(stanli_tbb_stub OBJECT runtime/src/tbb_stub.cpp)
if(NOT EMSCRIPTEN)
  set_target_properties(stanli_tbb_stub PROPERTIES
                        POSITION_INDEPENDENT_CODE ON)
endif()

if(NOT EMSCRIPTEN)
# The C ABI sources on their own, for tools/check_no_stdio.sh, which checks
# them without linking the library. stanli_shared compiles them itself:
# the generators order a target's own sources and its object libraries
# differently, and the link order sets where the library's code lies.
# They compile with whatever stanli_shared compiles them with, including
# the definitions and include directories that the embedded compiler adds,
# so the check sees the same preprocessor branches that ship.
add_library(stanli_capi_objects OBJECT EXCLUDE_FROM_ALL ${STANLI_CAPI_SOURCES})
target_include_directories(stanli_capi_objects PRIVATE
  $<TARGET_PROPERTY:stanli_shared,INCLUDE_DIRECTORIES>)
target_compile_definitions(stanli_capi_objects PRIVATE
  $<TARGET_PROPERTY:stanli_shared,COMPILE_DEFINITIONS>)
target_compile_options(stanli_capi_objects PRIVATE
  $<TARGET_PROPERTY:stanli_shared,COMPILE_OPTIONS>)
set_target_properties(stanli_capi_objects PROPERTIES
                      POSITION_INDEPENDENT_CODE ON)
# The same libraries as stanli_shared, so that anything they build first
# is built first here too.
target_link_libraries(stanli_capi_objects PRIVATE stanmath sundials
                      Threads::Threads)
if(STANLI_ENABLE_JIT)
  target_link_libraries(stanli_capi_objects PRIVATE veclift)
endif()

add_library(stanli_shared SHARED
  ${STANLI_CAPI_SOURCES}
  $<TARGET_OBJECTS:stanli_runtime_objects>
  $<TARGET_OBJECTS:stanli_ir_objects>
  $<TARGET_OBJECTS:stanli_tbb_stub>)
include(GNUInstallDirs)
target_include_directories(stanli_shared
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libs/veclift/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
# ${CMAKE_DL_LIBS}: the embedded OCaml runtime uses dlopen.
target_link_libraries(stanli_shared
                      PUBLIC stanmath sundials Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(stanli_shared PROPERTIES OUTPUT_NAME stanli)

# Export only the C API. Everything else in here (stan-math, Eigen, the
# whole embedded OCaml compiler) is an implementation detail, and leaving
# 15k symbols exported costs 2.7 MB of symbol table, string table, and
# export trie in the shipped library.
if(APPLE)
  target_link_options(stanli_shared PRIVATE
    "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/tools/exported_symbols.txt")
  set_property(TARGET stanli_shared APPEND PROPERTY LINK_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/exported_symbols.txt)
elseif(WIN32)
  # PE exports come from the .def; -static folds libstdc++, libgcc, and
  # winpthread into the dll so the wheel drops one self-contained file
  # onto machines with no mingw runtime.
  target_sources(stanli_shared PRIVATE tools/exported_symbols.def)
  set_target_properties(stanli_shared PROPERTIES PREFIX "")
  target_link_options(stanli_shared PRIVATE -static)
elseif(UNIX)
  target_link_options(stanli_shared PRIVATE
    "-Wl,--version-script,${CMAKE_CURRENT_SOURCE_DIR}/tools/exported_symbols.map")
  set_property(TARGET stanli_shared APPEND PROPERTY LINK_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/exported_symbols.map)
  # The wheel is one library dropped onto an unknown machine, and a
  # dynamic libstdc++ would make it require whatever GLIBCXX version the
  # build container's toolchain happened to emit. Statically linking the
  # C++ runtime leaves glibc as the only versioned dependency, which is
  # what the manylinux tag is actually promising.
  target_link_options(stanli_shared PRIVATE
    -static-libstdc++ -static-libgcc)
endif()
target_link_libraries(stanli_shared PRIVATE veclift_blas)
if(NOT STANLI_ENABLE_JIT)
  target_compile_definitions(stanli_shared PUBLIC STANLI_NO_JIT_TIER1_BUILD=1)
endif()

# In-process stanc3: link the OCaml-compiled embed object
# (tools/stanc_embed/build.sh produces deps/stanc3/embed/<key>/stanc_embed.o,
# an archive of the original objects on Windows to preserve PE unwind
# relocations).
option(STANLI_EMBED_STANC
       "Link stanc3 into the runtime (build it with tools/dev_setup.sh --embed)" OFF)
# Build trees configured before the option named the object by path.
if(STANLI_STANC_EMBED_OBJ)
  set(STANLI_EMBED_STANC ON CACHE BOOL "" FORCE)
endif()
unset(STANLI_STANC_EMBED_OBJ CACHE)
unset(STANLI_OCAML_STDLIB CACHE)
include(cmake/StanliEmbed.cmake)
stanli_resolve_stanc_embed()
# The embed object is a whole OCaml runtime, so it can only be linked into
# one artifact at a time -- hence a function rather than adding it to the
# static library every target shares.
if(STANLI_EMBED_OBJECT)
  add_library(stanli_stanc_embed_object OBJECT runtime/src/stanc_embed_c.cpp)
  set_target_properties(stanli_stanc_embed_object PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    SKIP_PRECOMPILE_HEADERS ON)
  target_include_directories(stanli_stanc_embed_object PRIVATE ${STANLI_EMBED_INCLUDE} runtime/include)
  target_compile_definitions(stanli_stanc_embed_object PRIVATE STANLI_EMBED_STANC)
  if(WIN32)
    target_compile_definitions(stanli_stanc_embed_object PRIVATE CAMLDLLIMPORT=)
  endif()
endif()
function(stanli_embed_stanc TGT)
  get_target_property(_tgt_type ${TGT} TYPE)
  if(_tgt_type STREQUAL "OBJECT_LIBRARY")
    if(STANLI_EMBED_OBJECT)
      target_include_directories(${TGT} PRIVATE ${STANLI_EMBED_INCLUDE})
      target_compile_definitions(${TGT} PRIVATE STANLI_EMBED_STANC)
      set_property(GLOBAL PROPERTY "STANLI_SUITE_EMBED_${TGT}" TRUE)
    endif()
    return()
  endif()
  if(STANLI_EMBED_OBJECT)
    target_sources(${TGT} PRIVATE $<TARGET_OBJECTS:stanli_stanc_embed_object>)
    if(WIN32)
      # This artifact is an archive on Windows. Treating it as a source
      # nests it inside CMake's objects.a with Makefile generators, which
      # the final linker cannot consume as an object member.
      if(MINGW AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # GNU ld does not rescan the archive for __imp_ import stubs that
        # members pulled in late reference (OCaml's unix stubs); a group
        # makes it iterate until the references settle.
        target_link_libraries(${TGT} PRIVATE
          -Wl,--start-group ${STANLI_EMBED_OBJECT} -Wl,--end-group)
      else()
        target_link_libraries(${TGT} PRIVATE ${STANLI_EMBED_OBJECT})
      endif()
    else()
      target_sources(${TGT} PRIVATE ${STANLI_EMBED_OBJECT})
    endif()
    target_include_directories(${TGT} PRIVATE ${STANLI_EMBED_INCLUDE})
    target_compile_definitions(${TGT} PRIVATE STANLI_EMBED_STANC)
    target_link_libraries(${TGT} PRIVATE ${CMAKE_DL_LIBS} pthread)
    if(WIN32)
      target_link_options(${TGT} PRIVATE -static)
      target_compile_definitions(${TGT} PRIVATE CAMLDLLIMPORT=)
      file(STRINGS "${STANLI_EMBED_INCLUDE}/native_c_libraries"
           _ocaml_libraries LIMIT_COUNT 1)
      separate_arguments(_ocaml_libraries NATIVE_COMMAND "${_ocaml_libraries}")
      if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # OCaml records GCC's unwinder in its C link dependencies. Let the
        # C++ driver select the matching unwinder instead: CLANG64 uses
        # LLVM's libunwind, while UCRT64 Clang selects GCC's runtime itself.
        list(REMOVE_ITEM _ocaml_libraries "-lgcc_eh")
      endif()
      target_link_libraries(${TGT} PRIVATE ${_ocaml_libraries})
    endif()
  endif()
endfunction()

# Link embedded stanc3 when available, or fall back to shelling out to the
# cached portable `stanli-compile` binary (used by ASan/TSan jobs to run the
# high-value memory/buffer/SUNDIALS suites without linking OCaml).
function(stanli_test_stanc TGT)
  get_target_property(_tgt_type ${TGT} TYPE)
  if(_tgt_type STREQUAL "OBJECT_LIBRARY")
    if(STANLI_EMBED_OBJECT)
      stanli_embed_stanc(${TGT})
    elseif(STANLI_PORTABLE_COMPILER)
      target_compile_definitions(${TGT} PRIVATE
        STANLI_PORTABLE_COMPILER_PATH="${STANLI_PORTABLE_COMPILER}")
      set_property(GLOBAL PROPERTY "STANLI_SUITE_PORTABLE_${TGT}" TRUE)
    endif()
    return()
  endif()
  if(STANLI_EMBED_OBJECT)
    stanli_embed_stanc(${TGT})
  elseif(STANLI_PORTABLE_COMPILER)
    target_sources(${TGT} PRIVATE tests/stanc_portable_fallback.cpp)
    target_link_libraries(${TGT} PRIVATE stanli_stanc_process)
    target_compile_definitions(${TGT} PRIVATE
      STANLI_PORTABLE_COMPILER_PATH="${STANLI_PORTABLE_COMPILER}")
  endif()
endfunction()
stanli_embed_stanc(stanli_shared)
endif()  # NOT EMSCRIPTEN

# Sanitizer builds keep using a shared C++ runtime. The reason is disk, not
# elegance: 52 statically linked test binaries each carry their own
# instrumented copy of the runtime and its debug info, and under ASan that
# tree overran a disk which started with 86 GB free -- the link step died of
# "No space left on device" three runs straight. One shared object holds the
# single copy; the binaries shrink to their own test code; CMake's build-tree
# RPATH makes ctest find it with no further ceremony. Unlike stanli_shared
# this library keeps every symbol visible, which is what the tests link
# against.
if(STANLI_SANITIZE)
  set(_stanli_kind SHARED)
else()
  set(_stanli_kind STATIC)
endif()
add_library(stanli ${_stanli_kind}
  runtime/src/build_id.cpp
  $<TARGET_OBJECTS:stanli_runtime_objects>
  $<TARGET_OBJECTS:stanli_ir_objects>)
if(STANLI_SANITIZE)
  # Not libstanli: stanli_shared already owns that name -- it is the
  # file the wheel ships -- and two targets writing one .dylib means the
  # last one clobbers the first, which surfaced as test_capi failing to
  # find the C ABI it links.
  set_target_properties(stanli PROPERTIES OUTPUT_NAME stanli_core)
  # The archive let every binary satisfy the TBB symbols with its own
  # runtime/src/tbb_stub.cpp; a shared library must either resolve them at
  # link time or defer them to the executable. Defer, so the stub
  # arrangement is unchanged: macOS needs it said out loud, Linux
  # already allows undefined symbols in a shared object.
  if(APPLE)
    target_link_options(stanli PRIVATE -Wl,-undefined,dynamic_lookup)
  endif()
endif()
target_include_directories(stanli PUBLIC runtime/include libs/veclift/include)
# The BridgeStan facade is native-only: it is the BridgeStan C ABI that
# native hosts load, and nothing under wasm references a bs_ symbol, so this
# only saves compiling it.
if(NOT EMSCRIPTEN)
  # PUBLIC, so anything linking the runtime sees the same decoration the
  # definitions were compiled with. Without it the reference header's
  # BS_PUBLIC is __declspec(dllimport) on Windows, and a test linking the
  # static library asks for __imp_bs_* from a DLL that does not exist.
  # Ignored everywhere else: BS_PUBLIC is a visibility attribute there.
  target_compile_definitions(stanli PUBLIC BRIDGESTAN_EXPORT=1)
endif()
target_link_libraries(stanli PUBLIC stanmath sundials)
target_link_libraries(stanli PRIVATE veclift_blas)
if(NOT STANLI_ENABLE_JIT AND NOT EMSCRIPTEN)
  target_compile_definitions(stanli PUBLIC STANLI_NO_JIT_TIER1_BUILD=1)
endif()
if(NOT EMSCRIPTEN)
  # ${CMAKE_DL_LIBS}: the embedded OCaml runtime uses dlopen. Not under
  # Emscripten, whose libc already carries it.
  target_link_libraries(stanli PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

# Native Clang developer builds put the same C++ implementation behind one
# test-only shared library. Keep the ordinary static target as well: stanli_run
# and stanli_check are installed executables and must not acquire a runtime
# dependency on a library that is deliberately absent from the install set.
# Non-Clang and Windows builds retain their established static test linkage;
# sanitizer builds already use the shared `stanli` target above.
set(_stanli_shared_test_runtime_default OFF)
if(NOT EMSCRIPTEN AND NOT WIN32 AND
   CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
  set(_stanli_shared_test_runtime_default ON)
endif()
option(STANLI_SHARED_TEST_RUNTIME
  "Link native tests to one shared C++ runtime in Clang developer builds"
  ${_stanli_shared_test_runtime_default})

set(STANLI_TEST_RUNTIME_TARGET stanli)
if(STANLI_SHARED_TEST_RUNTIME AND NOT STANLI_SANITIZE AND
   NOT EMSCRIPTEN AND NOT WIN32)
  add_library(stanli_test_runtime SHARED
    runtime/src/build_id.cpp
    $<TARGET_OBJECTS:stanli_ir_objects>
    $<TARGET_OBJECTS:stanli_runtime_objects>)
  set_target_properties(stanli_test_runtime PROPERTIES
                        OUTPUT_NAME stanli_test_core)
  target_include_directories(stanli_test_runtime PUBLIC runtime/include libs/veclift/include)
  target_compile_definitions(stanli_test_runtime PUBLIC BRIDGESTAN_EXPORT=1)
  target_link_libraries(stanli_test_runtime
                        PUBLIC stanmath sundials Threads::Threads
                               ${CMAKE_DL_LIBS})
  # Test executables continue to provide the single-threaded TBB stub. Linux
  # permits that unresolved shared-library reference by default; Darwin needs
  # the equivalent policy stated explicitly.
  if(APPLE)
    target_link_options(stanli_test_runtime PRIVATE
                        -Wl,-undefined,dynamic_lookup)
  endif()
  target_link_libraries(stanli_test_runtime PRIVATE veclift_blas)
  if(NOT STANLI_ENABLE_JIT)
    target_compile_definitions(stanli_test_runtime PUBLIC
                               STANLI_NO_JIT_TIER1_BUILD=1)
  endif()
  set(STANLI_TEST_RUNTIME_TARGET stanli_test_runtime)
endif()

# The browser/WASM build: the same runtime and C ABI over the MIR-text
# entry point (no embedded stanc; stanc.js supplies the MIR in JS). One
# .js + .wasm pair, MODULARIZE'd so web pages and Node both load it.
if(EMSCRIPTEN)
  # veclift, library only (its default under add_subdirectory): the JIT's
  # frontend emits WebAssembly modules with it (veclift::compile_wasm). Its
  # tests run in the native build.
  set(VECLIFT_BUILD_BLAS ON CACHE BOOL "" FORCE)
  add_subdirectory(libs/veclift)
  # -Oz, as the JIT's frontend above: it runs once per program, not in the
  # gradient loop (the helpers in jit_helpers.cpp do).
  target_compile_options(veclift PRIVATE -fwasm-exceptions -Oz)
  # Relocatable only in the webR side module, like the rest of the tree.
  if(NOT STANLI_WASM_SIDE)
    set_target_properties(veclift veclift_blas PROPERTIES POSITION_INDEPENDENT_CODE OFF)
  endif()
  # The C API surface the wasm artifacts export: without an explicit list
  # wasm-ld garbage-collects the capi functions, which nothing inside the
  # module references (SIDE_MODULE=1 does not root them either). The list
  # is read out of capi.h so a new entry point exports without anyone
  # remembering this file; the R bridge resolves whatever subset it needs
  # (stanli_abi_version among it, which the hand-kept browser list missed).
  file(READ runtime/include/stanli/capi.h _capi_h)
  # Configure again when capi.h changes, so the export list follows it.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               runtime/include/stanli/capi.h)
  # Strip C block and line comments before scanning declarations so prose
  # mentions like "stanli_foo (args)" never leak into STANLI_CAPI_EXPORTS.
  string(REGEX REPLACE "/\\*([^*]|\\*+[^*/])*\\*+/" "" _capi_h "${_capi_h}")
  string(REGEX REPLACE "//[^\n]*" "" _capi_h "${_capi_h}")
  string(REGEX MATCHALL "(stanli|bs)_[a-zA-Z0-9_]+[ \t]*\\(" _capi_decls
         "${_capi_h}")
  set(_capi_names "")
  foreach(_d ${_capi_decls})
    string(REGEX REPLACE "[ \t]*\\($" "" _d "${_d}")
    list(APPEND _capi_names "_${_d}")
  endforeach()
  list(REMOVE_DUPLICATES _capi_names)
  list(JOIN _capi_names "," STANLI_CAPI_EXPORTS)
  # Browser/npm WASM exports are scoped explicitly to the C API symbols
  # referenced by js/worker.js and the WASM test/check/bench scripts, while
  # stanli_webr keeps the full STANLI_CAPI_EXPORTS list for R's dynamic bridge.
  # Limiting the GC roots here lets wasm-ld dead-strip unreferenced C++
  # subsystems (Laplace, ADVI, optimize, whitening, sparse factors, etc.).
  # tests/test_wasm.cjs verifies this list stays in exact sync with its callers.
  set(_stanli_wasm_exports
    _stanli_constrain
    _stanli_constrained_name
    _stanli_diagnose_report
    _stanli_field_layouts
    _stanli_grad
    _stanli_metric_opts_init
    _stanli_model_free
    _stanli_model_new_with_opts
    _stanli_model_opts_init
    _stanli_n_constrained
    _stanli_n_field_layouts
    _stanli_n_output_columns
    _stanli_n_unconstrained
    _stanli_output_column_name
    _stanli_pathfinder
    _stanli_pathfinder_init_opts_check
    _stanli_pathfinder_init_opts_init
    _stanli_pathfinder_inits
    _stanli_pathfinder_opts_init
    _stanli_run_callbacks_init
    _stanli_sample
    _stanli_sample_opts_init
    _stanli_sample_walnuts
    _stanli_transformed_data_rng
    _stanli_wa_column_name
    _stanli_wa_n_columns
    _stanli_wa_n_generated_start
    _stanli_wa_row
    _stanli_wa_seed
    _stanli_walnuts_opts_init)
  list(JOIN _stanli_wasm_exports "," STANLI_WASM_EXPORTS)
  add_executable(stanli_wasm runtime/src/capi.cpp
    $<TARGET_OBJECTS:stanli_tbb_stub>)
  target_link_libraries(stanli_wasm PRIVATE stanli)
  set_target_properties(stanli_wasm PROPERTIES OUTPUT_NAME stanli)
  target_link_options(stanli_wasm PRIVATE
    -fwasm-exceptions
    "SHELL:-s MODULARIZE=1"
    "SHELL:-s EXPORT_NAME=createStanli"
    "SHELL:-s ALLOW_MEMORY_GROWTH=1"
    "SHELL:-s MAXIMUM_MEMORY=4GB"
    "SHELL:-s STACK_SIZE=8MB"
    "SHELL:-s ENVIRONMENT=web,worker,node"
    "SHELL:-s EXPORTED_FUNCTIONS=${STANLI_WASM_EXPORTS},_malloc,_free"
    "SHELL:-s EXPORTED_RUNTIME_METHODS=UTF8ToString,stringToNewUTF8,HEAPF64,addFunction,removeFunction,ENV"
    "SHELL:-s ALLOW_TABLE_GROWTH=1")

# The webR runtime: the same capi surface as a relocatable SIDE_MODULE
# that webR's main module dlopens, which is how the R package loads
# libstanli.so on every platform. Memory, stack, and environment belong
# to the main module, so none of stanli_wasm's -s settings apply; the
# whole tree must be compiled -fPIC, which is why this is its own build
# configuration (-DSTANLI_WASM_SIDE=ON) rather than a second target in
# the browser build. The emsdk version must match the webR release the
# artifact is for -- side modules are not binary compatible across
# webR's Emscripten bumps. The WebAssembly JIT works here as in the browser
# build: emitted modules import webR's memory and reach stanli's helpers
# through the shared function table. The module must not contain EM_JS or
# EM_ASM code, which webR's loader would eval() inside dyn.load(); see
# stanlir_jit_runner.cpp and tests/check_wasm_exports.py.
if(STANLI_WASM_SIDE)
  # add_executable, not add_library: Emscripten's CMake platform archives
  # a SHARED library instead of linking it, so the side module is spelled
  # as an "executable" whose output name and SIDE_MODULE flag make emcc
  # emit a relocatable wasm dylib.
  add_executable(stanli_webr runtime/src/capi.cpp
    $<TARGET_OBJECTS:stanli_tbb_stub>)
  target_link_libraries(stanli_webr PRIVATE stanli)
  # POSITION_INDEPENDENT_CODE initializes libraries, but an executable source
  # is otherwise compiled as PIE/non-PIC. capi.cpp belongs in the side module.
  target_compile_options(stanli_webr PRIVATE -fPIC)
  set_target_properties(stanli_webr PROPERTIES
    OUTPUT_NAME libstanli
    SUFFIX ".so")
  target_link_options(stanli_webr PRIVATE
    -fwasm-exceptions
    "SHELL:-s SIDE_MODULE=2"
    "SHELL:-s EXPORTED_FUNCTIONS=${STANLI_CAPI_EXPORTS}")
endif()
endif()

if(NOT EMSCRIPTEN)
enable_testing()

# veclift: a standalone SSA JIT core (libs/veclift, vendored from its own
# repository; see libs/veclift/UPSTREAM.md) with its own unit tests,
# differential fuzzer, compile-time benchmark and example. The JIT
# (STANLI_ENABLE_JIT) links it. Under add_subdirectory these default off,
# so turn them on here: they are part of stanli's ctest.
set(VECLIFT_BUILD_TESTS ON CACHE BOOL "" FORCE)
set(VECLIFT_BUILD_BENCHMARKS ON CACHE BOOL "" FORCE)
set(VECLIFT_BUILD_EXAMPLES ON CACHE BOOL "" FORCE)
set(VECLIFT_BUILD_BLAS ON CACHE BOOL "" FORCE)
add_subdirectory(libs/veclift)

# Runtime and lowering tests consume portable MIR, but the generated bytes are
# not source. Build them once from the checked-in Stan models with
# stanli_check --emit-mir, which compiles with stanli's own compiler. Keeping
# the output in tests/fixtures preserves the established test and
# developer-tool paths while .gitignore keeps a build from dirtying the
# checkout.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(STANLI_FIXTURE_PYTHON "${Python3_EXECUTABLE}")
set(_stanli_stanc_legacy
    "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanc${CMAKE_EXECUTABLE_SUFFIX}")
set(_stanli_stanc_default "")
if(STANLI_EMBED_OBJECT)
  get_filename_component(_stanli_sig_embed_dir "${STANLI_EMBED_OBJECT}" DIRECTORY)
  if(EXISTS "${_stanli_sig_embed_dir}/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}")
    set(_stanli_stanc_default
        "${_stanli_sig_embed_dir}/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}")
  endif()
endif()
if(NOT _stanli_stanc_default
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}")
  set(_stanli_stanc_default
      "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}")
endif()
if(NOT _stanli_stanc_default AND EXISTS "${_stanli_stanc_legacy}")
  set(_stanli_stanc_default "${_stanli_stanc_legacy}")
endif()
set(STANLI_STANC_EXECUTABLE "${_stanli_stanc_default}" CACHE FILEPATH
    "Compiler executable (stanli-compile or pinned stanc) used by the signature model generators")
option(STANLI_REQUIRE_SIGNATURE_CHECKS
       "Fail configure when STANLI_STANC_EXECUTABLE is missing for signature checks"
       OFF)
if(STANLI_STANC_EXECUTABLE STREQUAL _stanli_stanc_legacy
   AND EXISTS "${_stanli_stanc_legacy}")
  stanli_check_default_stanc("${_stanli_stanc_legacy}")
elseif(NOT STANLI_STANC_EXECUTABLE OR NOT EXISTS "${STANLI_STANC_EXECUTABLE}")
  if(STANLI_REQUIRE_SIGNATURE_CHECKS)
    message(FATAL_ERROR
      "STANLI_REQUIRE_SIGNATURE_CHECKS=ON but no stanli-compile or pinned stanc "
      "found; pass -DSTANLI_STANC_EXECUTABLE=...")
  endif()
  message(WARNING
    "No stanli-compile or pinned stanc found for signature model generation; "
    "runtime object targets still configure, or pass -DSTANLI_STANC_EXECUTABLE=...")
endif()
# Keep additions and removals configuration-visible, then ask the fixture
# generator for the authoritative subset. Generated signature models replay
# against CmdStan references below and must not inflate this corpus.
file(GLOB STANLI_FIXTURE_CANDIDATES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/*.stan")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_fixtures.py")
execute_process(
  COMMAND ${STANLI_FIXTURE_PYTHON}
          "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_fixtures.py"
          --source-dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
          --list-sources
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  RESULT_VARIABLE _stanli_fixture_list_result
  OUTPUT_VARIABLE _stanli_fixture_list_output
  ERROR_VARIABLE _stanli_fixture_list_error
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _stanli_fixture_list_result EQUAL 0)
  message(FATAL_ERROR
    "Failed to enumerate MIR fixtures: ${_stanli_fixture_list_error}")
endif()
string(REPLACE "\r\n" "\n" _stanli_fixture_list_output
       "${_stanli_fixture_list_output}")
string(REPLACE "\n" ";" STANLI_FIXTURE_SOURCES
       "${_stanli_fixture_list_output}")
set(STANLI_MIR_FIXTURES)
foreach(STANLI_FIXTURE_SOURCE IN LISTS STANLI_FIXTURE_SOURCES)
  get_filename_component(STANLI_FIXTURE_STEM
                         "${STANLI_FIXTURE_SOURCE}" NAME_WE)
  list(APPEND STANLI_MIR_FIXTURES
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/${STANLI_FIXTURE_STEM}.mir")
endforeach()
list(LENGTH STANLI_FIXTURE_SOURCES STANLI_FIXTURE_COUNT)
string(JOIN "\n" STANLI_FIXTURE_MANIFEST_CONTENT
       ${STANLI_FIXTURE_SOURCES})
set(STANLI_FIXTURE_MANIFEST
    "${CMAKE_CURRENT_BINARY_DIR}/stanli_mir_fixture_sources.txt")
file(GENERATE OUTPUT "${STANLI_FIXTURE_MANIFEST}"
     CONTENT "${STANLI_FIXTURE_MANIFEST_CONTENT}\n")

# Pull-request validation uses Clang so its cheap test translation units can
# link to the optimized runtime objects below. Shipped platform builds may use
# their established compiler; this switch changes test scaffolding only when
# the frontend supports the shared-PCH policy we validate in CI.
set(STANLI_FAST_TEST_TUS OFF)
if(NOT WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang)$")
  set(STANLI_FAST_TEST_TUS ON)
endif()
set(STANLI_FAST_TEST_TUS_O0 OFF)
if((NOT WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU") OR
   (MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
  set(STANLI_FAST_TEST_TUS_O0 ON)
endif()

if(STANLI_FAST_TEST_TUS)
# One precompiled header for the test targets, built once and reused.
#
# The reason to care is CI, not an ordinary cached build. A change to a widely
# included header invalidates most test objects, and roughly 3.6 seconds of
# every test translation unit is otherwise spent re-reading <stan/math.hpp>.
# CMake's default per-target PCH would build one copy for every executable, so
# REUSE_FROM is essential here.
#
# It holds Stan Math and no stanli header, so editing a stanli header never
# Rebuild the PCH. A test that replaces a Stan Math overload before including
# <stan/math.hpp> cannot use it.
set(STANLI_TEST_PCH <stan/math.hpp>)

# Clang records the modification time of every header in a PCH. A fresh
# checkout gives every header a new one, so the PCH's bytes change on each
# CI run and ccache, which hashes the PCH into the key of every object that
# uses it, then misses on all of them.
set(STANLI_TEST_PCH_OPTIONS "SHELL:-Xclang -fno-pch-timestamp")

# Test translation units that do not parse <stan/math.hpp> themselves. The
# PCH would make each of them slower: loading it costs more than they spend
# on their own headers. They compile in any build, PCH or not, so leaving a
# test off this list costs compile time only.
set(STANLI_TESTS_WITHOUT_PCH
  test_ablate_pass test_algebra test_benchmark_timer test_blas_backend
  test_blas_chains test_blas_determinism test_bounded_containers
  test_bounded_metamorphic test_bridgestan test_brmsmono
  test_callback_values test_capi test_capi_algorithms test_cf_matrix
  test_complex test_constrain_constant_bounds test_cross_path
  test_custom_vjp test_e2e test_execution_report test_executor
  test_fixed_nvector test_function test_function_shape test_grad_annotation
  test_init_interp test_jit_fused_kernels test_jit_unload test_json_writer
  test_kernel_dynamic_length test_laplace_capi test_lower_views
  test_multichain test_nuts test_parfor_loops test_pass_dump test_pool
  test_dyn_threaded test_rapidjson_ns test_reduce_sum test_rejectprint
  test_row_kernel test_sampling test_solve_reuse test_solver_runtime
  test_sparse_indicator_mv test_stanlir_background_jit
  test_stanlir_dyn test_stanlir_dyn_fuzzer test_stanlir_dyn_jit test_stanlir_udf_recursion
  test_stanlir_fuse_glm test_stanlir_fuzzer test_stanlir_passes_algebra
  test_stanlir_passes_data test_stanlir_passes_dce
  test_stanlir_passes_loops test_stanlir_passes_sroa test_stanlir_reroll
  test_stanlir_verify test_stateful_loops test_stdlib_programs
  test_structured_arrays test_tile_calls test_udf_activity
  test_vectorize_annotation test_wa_parallel test_wa_parallel_abi
  test_walnuts)

# REUSE_FROM requires identical compiler flags between the PCH owner and its
# consumers. Both therefore compile at -O0. These flags affect only the test
# scaffolding; the linked stanli runtime object library remains a Release build.
function(stanli_configure_test_tu NAME)
  target_compile_options(${NAME} PRIVATE -O0)
  if(NOT NAME IN_LIST STANLI_TESTS_WITHOUT_PCH)
    target_compile_options(${NAME} PRIVATE ${STANLI_TEST_PCH_OPTIONS})
    target_precompile_headers(${NAME} REUSE_FROM stanli_test_pch)
  endif()
endfunction()

# Runtime sources that some test targets compile again. They do not include
# Stan Math, so the test PCH would only slow them down.
set_property(SOURCE runtime/src/stanc_embed_c.cpp
             PROPERTY SKIP_PRECOMPILE_HEADERS ON)

# The owner exists only to produce the shared PCH. Do not use tbb_stub.cpp as
# its source: force-including stan-math would collide with the class definition
# in the stub's non-Apple branch.
add_library(stanli_test_pch OBJECT tests/pch_anchor.cpp)
target_link_libraries(stanli_test_pch PRIVATE ${STANLI_TEST_RUNTIME_TARGET})
target_compile_options(stanli_test_pch PRIVATE -O0 ${STANLI_TEST_PCH_OPTIONS})
target_precompile_headers(stanli_test_pch PRIVATE ${STANLI_TEST_PCH})
endif()

# Single-threaded tests stub the one TBB symbol stan-math's rev core needs.
# OPTIMIZED is for a test whose own code dominates its run time: it builds at
# -O2 without the shared PCH, which costs a little compile time.
# DEBUG_SWITCHES_ONLY: every case of the test sets a developer switch, so a
# build without the switches compiles it but does not register it.
set(STANLI_TESTS_WITH_MIR_FIXTURES
  test_ablate_pass
  test_algebra
  test_algorithms
  test_bounded_containers
  test_bounded_metamorphic
  test_bridgestan
  test_brmsmono
  test_callback_runner_lifetime
  test_callback_values
  test_capi
  test_capi_algorithms
  test_cf_matrix
  test_complex
  test_constrain_constant_bounds
  test_cross_path
  test_csr_times_vector
  test_custom_vjp
  test_data
  test_densities
  test_dlm_obs
  test_e2e
  test_eigen
  test_execution_report
  test_function
  test_grad_annotation
  test_hmm_marginal
  test_init_interp
  test_jit_unload
  test_lower
  test_lower_views
  test_mir_decode
  test_model_adapter
  test_newtrans
  test_novar_p3
  test_ode_adjoint_direct
  test_ode_prog
  test_odevariadic
  test_parfor_loops
  test_pass_dump
  test_pool
  test_quadrature
  test_reduce_sum
  test_rejectprint
  test_rng
  test_sampler_parity
  test_sampling
  test_solve
  test_solver_runtime
  test_sparse_indicator_mv
  test_stanc_process
  test_stanlir_eval
  test_stanlir_fuse_glm
  test_stanlir_fuzzer
  test_stanlir_lower
  test_stanlir_passes_stanc
  test_stanlir_small_matrix
  test_stanlir_unique_row
  test_stateful_loops
  test_stdlib_custom_vjp
  test_stdlib_gp
  test_stdlib_matrix
  test_structured_arrays
  test_structured_checks
  test_udf_activity
  test_vectorize_annotation
  test_wa_parallel
  test_wa_parallel_abi
  test_write_array)
include(cmake/StanliTestDispatch.cmake)
add_library(stanli_model_test OBJECT tests/model_test.cpp)
target_link_libraries(stanli_model_test PRIVATE ${STANLI_TEST_RUNTIME_TARGET})
if(STANLI_FAST_TEST_TUS)
  stanli_configure_test_tu(stanli_model_test)
elseif(STANLI_FAST_TEST_TUS_O0)
  target_compile_options(stanli_model_test PRIVATE -O0)
endif()

function(stanli_add_test NAME)
  cmake_parse_arguments(PARSE_ARGV 1 _test
    "OPTIMIZED;DEBUG_SWITCHES_ONLY;NO_REGISTER;MODEL_TEST;STANC;VERIFY;POISON;FULL_ACCEPTANCE;TWO_ARG"
    "COST" "ARGS;SOURCES;LABELS;ENV")
  if(NAME IN_LIST STANLI_TEST_STANDALONE)
    add_executable(${NAME} tests/${NAME}.cpp ${_test_SOURCES}
      $<TARGET_OBJECTS:stanli_tbb_stub>)
    if(NAME IN_LIST STANLI_TESTS_WITH_MIR_FIXTURES)
      add_dependencies(${NAME} stanli_mir_fixtures)
    endif()
    target_link_libraries(${NAME} PRIVATE ${STANLI_TEST_RUNTIME_TARGET})
    if(STANLI_FAST_TEST_TUS)
      stanli_configure_test_tu(${NAME})
    elseif(STANLI_FAST_TEST_TUS_O0)
      target_compile_options(${NAME} PRIVATE -O0)
    endif()
    stanli_maybe_split_mingw_debug(${NAME})
    if(NOT _test_NO_REGISTER AND NOT (_test_DEBUG_SWITCHES_ONLY AND NOT STANLI_DEBUG_SWITCHES))
      add_test(NAME ${NAME} COMMAND ${NAME} ${_test_ARGS}
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    return()
  endif()
  stanli_test_bucket(${NAME} _bucket)
  add_library(${NAME} OBJECT tests/${NAME}.cpp ${_test_SOURCES})
  target_compile_definitions(${NAME} PRIVATE "main=${NAME}_main")
  target_link_libraries(${NAME} PRIVATE ${STANLI_TEST_RUNTIME_TARGET})
  if(_test_OPTIMIZED AND STANLI_SANITIZE)
    target_compile_options(${NAME} PRIVATE -O1)
  elseif((STANLI_FAST_TEST_TUS OR STANLI_FAST_TEST_TUS_O0) AND _test_OPTIMIZED)
    target_compile_options(${NAME} PRIVATE -O2)
  elseif(STANLI_FAST_TEST_TUS)
    stanli_configure_test_tu(${NAME})
  elseif(STANLI_FAST_TEST_TUS_O0)
    target_compile_options(${NAME} PRIVATE -O0)
  endif()
  if(_test_STANC)
    stanli_test_stanc(${NAME})
  endif()
  if(_test_MODEL_TEST)
    set_property(GLOBAL PROPERTY "STANLI_SUITE_MODEL_TEST_${NAME}" TRUE)
  endif()
  stanli_register_dispatch_suite(${_bucket} ${NAME})
  if(_test_TWO_ARG)
    set_property(GLOBAL PROPERTY "STANLI_SUITE_TWOARG_${NAME}" TRUE)
  endif()
  # Tests run from the repo root so fixture paths are stable.
  if(_test_NO_REGISTER OR (_test_DEBUG_SWITCHES_ONLY AND NOT STANLI_DEBUG_SWITCHES))
    return()
  endif()
  add_test(NAME ${NAME}
           COMMAND stanli_tests_${_bucket} --suite ${NAME} ${_test_ARGS}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set(_test_env ${_test_ENV})
  if(_test_VERIFY)
    list(APPEND _test_env "STANLI_VERIFY_IR=1")
  endif()
  if(_test_POISON)
    list(APPEND _test_env "STANLI_POISON_SCRATCH=1")
  endif()
  if(_test_FULL_ACCEPTANCE)
    list(APPEND _test_env "STANLI_REQUIRE_FULL_ACCEPTANCE=1")
  endif()
  if(_test_env)
    set_property(TEST ${NAME} APPEND PROPERTY ENVIRONMENT ${_test_env})
  endif()
  if(_test_LABELS)
    set_property(TEST ${NAME} APPEND PROPERTY LABELS ${_test_LABELS})
  endif()
  if(DEFINED _test_COST)
    set_tests_properties(${NAME} PROPERTIES COST "${_test_COST}")
  endif()
endfunction()

# The native sampler. With the embed object it is one self-contained
# binary -- .stan in, CmdStan-shaped CSV out, no toolchain and no separate
# stanc to find -- which is the whole point of an interpreter for a
# language whose reference implementation compiles C++ per model.
add_library(stanli_stanc_process STATIC tools/stanc_process.cpp)
target_include_directories(stanli_stanc_process PUBLIC runtime/include libs/veclift/include
                           PRIVATE ${DEPS}/stan/lib/rapidjson_1.1.0)
if(NOT EMSCRIPTEN)
  target_link_libraries(stanli_stanc_process PRIVATE Threads::Threads)
endif()
#
# `stanli` is the command line: CmdStan's arguments and CSV files, every
# method, and the summary and diagnose tools (tools/cli/). `stanli_run` is
# the same program under its older name, kept for the scripts and tests that
# call it. The objects are compiled once for both executables and for
# stanli_shared, which exports the same program as stanli_cli_run (the
# Python package's `stanli` command calls it). The C API (capi.cpp) drives
# the methods other than NUTS; stanli_shared compiles it already, so the
# executables take it from a second object library.
add_library(stanli_cli_objects OBJECT
  tools/cli/options.cpp
  tools/cli/cmdstan_csv.cpp
  tools/cli/run.cpp
  tools/cli/sample.cpp
  tools/cli/methods.cpp
  tools/cli/entry.cpp)
add_library(stanli_cli_capi_objects OBJECT
  runtime/src/capi.cpp
  runtime/src/function.cpp)
foreach(_stanli_cli_objs stanli_cli_objects stanli_cli_capi_objects)
  target_link_libraries(${_stanli_cli_objs} PRIVATE stanli stanli_stanc_process)
  target_include_directories(${_stanli_cli_objs} PRIVATE
    ${DEPS}/fmt/include ${DEPS}/stan/lib/rapidjson_1.1.0)
  target_compile_definitions(${_stanli_cli_objs} PRIVATE FMT_HEADER_ONLY)
  if(STANLI_EMBED_OBJECT)
    # The embedded compiler's entry points, which stanli_embed_stanc links
    # into each executable below.
    target_include_directories(${_stanli_cli_objs} PRIVATE
      ${STANLI_EMBED_INCLUDE})
    target_compile_definitions(${_stanli_cli_objs} PRIVATE STANLI_EMBED_STANC)
  endif()
endforeach()
foreach(_stanli_cli stanli_cli stanli_run)
  add_executable(${_stanli_cli} tools/stanli_run.cpp
    $<TARGET_OBJECTS:stanli_cli_objects>
    $<TARGET_OBJECTS:stanli_cli_capi_objects>
    $<TARGET_OBJECTS:stanli_tbb_stub>)
  target_link_libraries(${_stanli_cli} PRIVATE stanli stanli_stanc_process)
  target_include_directories(${_stanli_cli} PRIVATE ${DEPS}/fmt/include)
  target_compile_definitions(${_stanli_cli} PRIVATE FMT_HEADER_ONLY)
  stanli_embed_stanc(${_stanli_cli})
endforeach()
if(NOT EMSCRIPTEN)
  # The shared library is position independent, and so must be everything
  # linked into it.
  set_target_properties(stanli_cli_objects stanli_stanc_process PROPERTIES
                        POSITION_INDEPENDENT_CODE ON)
  target_sources(stanli_shared PRIVATE tools/cli/shared_entry.cpp
                 $<TARGET_OBJECTS:stanli_cli_objects>)
  target_link_libraries(stanli_shared PRIVATE stanli_stanc_process)
endif()
# The library target already owns the name `stanli`.
set_target_properties(stanli_cli PROPERTIES OUTPUT_NAME stanli)
target_compile_definitions(stanli_cli PRIVATE STANLI_CLI_NAME="stanli")
target_compile_definitions(stanli_run PRIVATE STANLI_CLI_NAME="stanli_run")
add_executable(stanli_check tools/stanli_check.cpp
  $<TARGET_OBJECTS:stanli_tbb_stub>)
target_link_libraries(stanli_check PRIVATE stanli stanli_stanc_process)
stanli_embed_stanc(stanli_check)
if(WIN32)
  # Standalone-compiler deployments must also run without MSYS2's C++/thread
  # runtime DLLs on PATH. Embedded targets already receive these link flags.
  target_link_options(stanli_cli PRIVATE -static)
  target_link_options(stanli_run PRIVATE -static)
  target_link_options(stanli_check PRIVATE -static)
elseif(UNIX AND NOT APPLE AND NOT STANLI_SANITIZE)
  # The release archive is this one file, so, as with stanli_shared, link
  # the C++ runtime in and leave glibc as its only versioned dependency.
  target_link_options(stanli_cli PRIVATE -static-libstdc++ -static-libgcc)
endif()
# Without the embedded object, both tools run the same pipeline through
# its executable, stanli-compile, which it looks for beside itself.
set(STANLI_PORTABLE_COMPILER "" CACHE FILEPATH
    "stanli-compile executable deployed with the native tools when no embedded stanc3 object is linked")
if(NOT STANLI_EMBED_OBJECT)
  if(NOT STANLI_PORTABLE_COMPILER)
    foreach(_stanli_cli_candidate
            "stanli-compile${CMAKE_EXECUTABLE_SUFFIX}" "stanli-compile")
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/${_stanli_cli_candidate}")
        set(STANLI_PORTABLE_COMPILER
            "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/${_stanli_cli_candidate}")
        break()
      endif()
    endforeach()
  endif()
  if(STANLI_PORTABLE_COMPILER)
    foreach(_stanli_tool stanli_cli stanli_run stanli_check)
      # Re-run the copy when setup rebuilds the compiler, including when
      # only stanli_run is requested in the release build.
      set_property(TARGET ${_stanli_tool} APPEND PROPERTY LINK_DEPENDS
                   "${STANLI_PORTABLE_COMPILER}")
      add_custom_command(TARGET ${_stanli_tool} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${STANLI_PORTABLE_COMPILER}"
                "$<TARGET_FILE_DIR:${_stanli_tool}>/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}"
        VERBATIM)
    endforeach()
    message(STATUS "native tools compile through ${STANLI_PORTABLE_COMPILER}")
  else()
    message(WARNING
      "no embedded stanc3 object and no stanli-compile under deps/stanc3; "
      "stanli_check's default compile path will fail (lit, signature_refs, "
      "test_function_models)")
  endif()
endif()
# The fixtures depend on the compiler and on stanli_check's way of calling
# it, not on the runtime: a relink of stanli_check after a runtime edit does
# not regenerate them. stanli_check is an ordering dependency only.
set(_stanli_fixture_dependencies
    ${STANLI_FIXTURE_SOURCES}
    "${STANLI_FIXTURE_MANIFEST}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_fixtures.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/stanli_check.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/stanc_embedded.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/stanc_process.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/json_value.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/src/stanc_embed_c.cpp")
if(STANLI_EMBED_OBJECT)
  list(APPEND _stanli_fixture_dependencies "${STANLI_EMBED_OBJECT}")
elseif(STANLI_PORTABLE_COMPILER)
  list(APPEND _stanli_fixture_dependencies "${STANLI_PORTABLE_COMPILER}")
endif()
add_custom_command(
  OUTPUT ${STANLI_MIR_FIXTURES}
  COMMAND ${STANLI_FIXTURE_PYTHON}
          "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_fixtures.py"
          --stanli-check $<TARGET_FILE:stanli_check>
  DEPENDS ${_stanli_fixture_dependencies}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Generating ${STANLI_FIXTURE_COUNT} MIR fixtures"
  VERBATIM)
add_custom_target(stanli_mir_fixtures ALL
                  DEPENDS ${STANLI_MIR_FIXTURES})
add_dependencies(stanli_mir_fixtures stanli_check)
add_executable(test_stanc_process tests/test_stanc_process.cpp)
target_link_libraries(test_stanc_process PRIVATE stanli_stanc_process)
add_test(NAME test_stanc_process COMMAND test_stanc_process)

add_executable(test_csv_writer tests/test_csv_writer.cpp)
target_include_directories(test_csv_writer PRIVATE ${DEPS}/fmt/include)
target_compile_definitions(test_csv_writer PRIVATE FMT_HEADER_ONLY)
add_test(NAME test_csv_writer COMMAND test_csv_writer)

# The build id of a build without this file's STANLI_BUILD_SOURCE. The
# fallback names the platform from preprocessor macros, so compare it with
# the names CMake gives the same platform. A cross build's names describe the
# target, which the test cannot run on.
if(NOT CMAKE_CROSSCOMPILING AND NOT EMSCRIPTEN AND
   (NOT CMAKE_OSX_ARCHITECTURES OR
    CMAKE_OSX_ARCHITECTURES STREQUAL CMAKE_SYSTEM_PROCESSOR))
  file(STRINGS python/stanli/__init__.py _stanli_version_line
       REGEX "^__version__ = \"[^\"]+\"$")
  string(REGEX REPLACE "^__version__ = \"([^\"]+)\"$" "\\1" _stanli_version
         "${_stanli_version_line}")
  file(STRINGS runtime/include/stanli/capi.h _stanli_abi_line
       REGEX "^#define STANLI_ABI_VERSION [0-9]+$")
  string(REGEX REPLACE "^#define STANLI_ABI_VERSION ([0-9]+)$" "\\1"
         _stanli_abi "${_stanli_abi_line}")
  # The expected id comes from these files, so configure again when they
  # change.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               python/stanli/__init__.py runtime/include/stanli/capi.h)
  set(_stanli_default_id
      "abi${_stanli_abi}-v${_stanli_version}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
  foreach(_threads IN ITEMS OFF ON)
    set(_name test_build_id_default)
    set(_expected "${_stanli_default_id}")
    if(_threads)
      string(APPEND _name _threads)
      string(APPEND _expected -threads)
    endif()
    add_executable(${_name} tests/test_build_id_default.cpp)
    target_include_directories(${_name} PRIVATE runtime/include libs/veclift/include)
    if(_threads)
      target_compile_definitions(${_name} PRIVATE STAN_THREADS)
    endif()
    add_test(NAME ${_name} COMMAND ${_name} "${_expected}")
  endforeach()
endif()
if(STANLI_HAVE_TLSDESC)
  add_test(NAME test_shared_tlsdesc
           COMMAND sh -c "readelf -rW \"$1\" | grep -q R_X86_64_TLSDESC"
                   sh $<TARGET_FILE:stanli_shared>)
endif()
add_test(NAME test_check_precompiled_mir
         COMMAND stanli_check tests/fixtures/ar1.stan tests/fixtures/ar1.json
                 --mir tests/fixtures/ar1.mir
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_check_precompiled_mir PROPERTIES
  PASS_REGULAR_EXPRESSION "OK ")
add_test(NAME test_check_precompiled_mir_conflict
         COMMAND ${CMAKE_COMMAND}
                 -DSTANLI_CHECK=$<TARGET_FILE:stanli_check>
                 -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_mir_conflict.cmake)
add_test(NAME test_check_external_compiler
         COMMAND ${CMAKE_COMMAND}
                 -DSTANLI_CHECK=$<TARGET_FILE:stanli_check>
                 -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                 -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/check_external_compiler
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_external_compiler.cmake)
file(GLOB STANLI_COGMOD_SOURCES
     "${CMAKE_CURRENT_SOURCE_DIR}/tests/cogmod/cm_*.stan")
# The cross-path matrix forces each engine through developer switches, so it
# is registered only in a build that reads them.
if(STANLI_DEBUG_SWITCHES)
  foreach(_stanli_cogmod_source IN LISTS STANLI_COGMOD_SOURCES)
    get_filename_component(_stanli_cogmod "${_stanli_cogmod_source}" NAME_WE)
    add_test(NAME test_cross_path_${_stanli_cogmod}
             COMMAND stanli_check tests/cogmod/${_stanli_cogmod}.stan
                     tests/cogmod/${_stanli_cogmod}.json --cross
                     --cross-points 13
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_cross_path_${_stanli_cogmod} PROPERTIES
      PASS_REGULAR_EXPRESSION "CROSS OK "
      FAIL_REGULAR_EXPRESSION "CROSS (FAIL|SKIP)")
    list(APPEND STANLI_DEBUG_SWITCH_TESTS test_cross_path_${_stanli_cogmod})
  endforeach()
endif()
add_executable(bench_grad tools/bench_grad.cpp
  $<TARGET_OBJECTS:stanli_tbb_stub>)
add_executable(test_benchmark_timer tests/test_benchmark_timer.cpp)
target_compile_options(test_benchmark_timer PRIVATE -ffp-contract=off)
add_test(NAME test_benchmark_timer COMMAND test_benchmark_timer)
# The evaluation points of tools/check_protocol.hpp, compared bit for bit
# with the Python and JavaScript copies.
add_executable(check_protocol_points tests/check_protocol_points.cpp)
target_compile_options(check_protocol_points PRIVATE -ffp-contract=off)
add_test(NAME test_check_protocol
  COMMAND ${Python3_EXECUTABLE} tests/test_check_protocol.py
          $<TARGET_FILE:check_protocol_points>
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME test_check_jit_bits
  COMMAND ${Python3_EXECUTABLE} tests/test_check_jit_bits.py
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
if(STANLI_ENABLE_JIT)
  # The JIT through JitRunner on hand-built modules: fork, threads, large
  # frames and the pullback bits that test_adjoint checks.
  stanli_add_test(test_stanli_jit OPTIMIZED)
endif()
stanli_add_test(test_jit_tier1 OPTIMIZED)
if(STANLI_DEBUG_SWITCHES)
  add_test(NAME test_jit_tier1_disabled
           COMMAND stanli_tests_math_core --suite test_jit_tier1)
  set_tests_properties(test_jit_tier1_disabled PROPERTIES
    ENVIRONMENT "STANLI_DISABLE_JIT_TIER1=1")
  list(APPEND STANLI_DEBUG_SWITCH_TESTS test_jit_tier1_disabled)
endif()
target_link_libraries(bench_grad PRIVATE stanli)
add_dependencies(bench_grad stanli_mir_fixtures)
add_test(NAME test_prep_only
         COMMAND bench_grad tests/fixtures/ar1.mir
                 tests/fixtures/ar1.json --prep
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_prep_only PROPERTIES
  ENVIRONMENT "STANLI_PROFILE_PREP=0"
  PASS_REGULAR_EXPRESSION "[0-9]+\\.[0-9]+ 24"
  FAIL_REGULAR_EXPRESSION "stanli_prep")
# Sanitizers inflate stack frames and run times, so the depths and the time
# bound this test checks do not apply to those builds.
if(NOT STANLI_SANITIZE)
  add_test(NAME test_prep_deep_expression
           COMMAND ${Python3_EXECUTABLE} tests/test_prep_deep_expression.py
                   $<TARGET_FILE:bench_grad> DeepExpressionPrep
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_prep_deep_expression_time
           COMMAND ${Python3_EXECUTABLE} tests/test_prep_deep_expression.py
                   $<TARGET_FILE:bench_grad> DeepExpressionPrepTime
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(test_prep_deep_expression_time PROPERTIES RUN_SERIAL TRUE)
endif()
add_test(NAME test_prep_profile
         COMMAND bench_grad tests/fixtures/ar1.mir
                 tests/fixtures/ar1.json --prep
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(test_prep_profile PROPERTIES
  ENVIRONMENT "STANLI_PROFILE_PREP=1"
  PASS_REGULAR_EXPRESSION
    "stanli_prep graph=driver stage=total ns=[0-9]+")
# Crossover sweep behind the thresholds of the accelerated dense kernels.
add_executable(bench_dense_blas EXCLUDE_FROM_ALL
  tools/bench_dense_blas.cpp runtime/src/tbb_stub.cpp)
target_link_libraries(bench_dense_blas PRIVATE stanli)
# Crossover sweep behind the limits of the sparse data-matrix products.
add_executable(bench_sparse_product EXCLUDE_FROM_ALL
  tools/bench_sparse_product.cpp runtime/src/tbb_stub.cpp)
target_link_libraries(bench_sparse_product PRIVATE stanli)
add_executable(execution_manifest tools/execution_manifest.cpp
  $<TARGET_OBJECTS:stanli_tbb_stub>)
target_link_libraries(execution_manifest PRIVATE stanli)
add_dependencies(execution_manifest stanli_mir_fixtures)
if(NOT EMSCRIPTEN)
  add_test(NAME scalar_rng_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_scalar_rng_complete
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_points_flag
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_points_flag.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_stanc3_lowering
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stanc3_lowering.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_reserved_word_names
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reserved_word_names.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_write_array_semantics
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_write_array_semantics.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_lp_propto
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lp_propto.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_gradient_semantics
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gradient_semantics.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_infinite_bounds
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_infinite_bounds.py
            $<TARGET_FILE:stanli_check>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME vector_rng_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_vector_rng_complete
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME container_rng_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_container_rng_complete
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME integer_expressions_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_integer_expressions
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME uninitialized_int_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_uninitialized_int
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME structured_local_shape_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model structured_local_shape
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME bounded_output_block_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_bounded_block
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  foreach(fixture gq_bounded_vector gq_bounded_row_vector gq_bounded_integer
                  gq_integer_fill_paths gq_bounded_integer_refusals
                  gq_bounded_nested gq_bounded_nested3 gq_bounded_nested5
                  gq_runtime_int_index gq_library_rng gpperiodic gp_cov_forms
                  multi_gp_rectangular propto_data_arguments propto_multi_gp
                  zero_size_kernels)
    add_test(NAME ${fixture}_reference
      COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
              --check $<TARGET_FILE:stanli_check> --model ${fixture}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
  add_test(NAME hypergeometric_1f0_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model hypergeometric_1f0
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME rng_udf_effect_reference
    COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
            --check $<TARGET_FILE:stanli_check> --model gq_rng_udf_effect
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  foreach(exit_fixture gq_function_exits ode_function_exits ode_branch_returns
                       ode_runtime_for for_bound_semantics ode_integer_arithmetic ode_runtime_index
                       ode_constant_loop ode_retained_loop ode_structured_callback_branch ode_nested_for
                       structured_callback_loop structured_callback_branch
                       ode_nested_callback ode_nested_callback_fallback
                       nested_callback_contexts nested_callback_contexts_fallback
                       ode_matrix_callback ode_matrix_callback_flat
                       ode_matrix_callback_fallback matrix_callback_contexts
                       matrix_callback_contexts_fallback matrix_callback_geometry_edges
                       gq_callback_runtime_values matrix_callback_value_fallback
                       gq_callback_integer_contexts gq_callback_integer_contexts_fallback
                       gq_callback_shared_function gq_callback_runtime_integer
                       gq_callback_runtime_control gq_callback_ode_controls gq_callback_solver_controls gq_callback_rng_values
                       gq_udf_branch_rng udf_rep_vector_slice
                       gq_udf_loop_return gq_udf_loop_return_o0)
    add_test(NAME ${exit_fixture}_reference
      COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus fixtures
              --check $<TARGET_FILE:stanli_check> --model ${exit_fixture}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
  add_test(NAME callback_geometry
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_callback_geometry.py
            $<TARGET_FILE:stanli_check> $<TARGET_FILE:execution_manifest>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # A reduce_sum keeps its own site only in a build with STAN_THREADS.
  if(STANLI_THREADS AND NOT EMSCRIPTEN)
    set(_manifest_threads ON)
  else()
    set(_manifest_threads OFF)
  endif()
  add_test(NAME execution_manifest_program
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_execution_manifest_program.py
            $<TARGET_FILE:stanli_check> $<TARGET_FILE:execution_manifest>
            ${_manifest_threads}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # Native hosts initialize the sanitizer runtime before the C ABI library;
  # an ordinary Python interpreter cannot load that library with ctypes.
  add_executable(capi_execution_report tests/capi_execution_report.cpp)
  target_link_libraries(capi_execution_report PRIVATE stanli_shared)
  add_dependencies(capi_execution_report stanli_mir_fixtures)
  add_test(NAME execution_report_cli
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_execution_report_cli.py
            $<TARGET_FILE:execution_manifest> $<TARGET_FILE:capi_execution_report>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
add_executable(dump_function_specs tools/dump_function_specs.cpp
  $<TARGET_OBJECTS:stanli_tbb_stub>)
target_link_libraries(dump_function_specs PRIVATE stanli)

# --- generated signature models --------------------------------------------
# The builtin and density signature models are build products, like the
# MIR fixtures above: they derive entirely from the pinned stanc's
# signature inventory and the registry dump. The committed manifests are the
# reviewable coverage record and name every generated model, so the lit
# entries below register at configure time before a fresh build has
# generated a file. A build writes its own manifest into the build tree; the
# --check generation tests compare a fresh run against the committed
# manifests, so a registry or compiler change that moves coverage fails
# until the generators are rerun by hand.
set(STANLI_SIGNATURE_MODEL_MANIFESTS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/function_coverage/builtin_signatures_manifest.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/function_coverage/density_signatures_manifest.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${STANLI_SIGNATURE_MODEL_MANIFESTS})
execute_process(
  COMMAND ${STANLI_FIXTURE_PYTHON} -c
"import json, sys
for path in sys.argv[1:]:
    with open(path) as handle:
        for model in json.load(handle)['models']:
            print(model['file'])"
          ${STANLI_SIGNATURE_MODEL_MANIFESTS}
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  RESULT_VARIABLE _stanli_signature_list_result
  OUTPUT_VARIABLE _stanli_signature_list_output
  ERROR_VARIABLE _stanli_signature_list_error
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _stanli_signature_list_result EQUAL 0)
  message(FATAL_ERROR
    "Failed to enumerate signature models: ${_stanli_signature_list_error}")
endif()
string(REPLACE "\r\n" "\n" _stanli_signature_list_output
       "${_stanli_signature_list_output}")
string(REPLACE "\n" ";" _stanli_signature_model_files
       "${_stanli_signature_list_output}")
set(STANLI_BUILTIN_SIGNATURE_MODELS)
set(STANLI_DENSITY_SIGNATURE_MODELS)
foreach(_stanli_signature_model IN LISTS _stanli_signature_model_files)
  if(_stanli_signature_model MATCHES "builtin_signatures_")
    list(APPEND STANLI_BUILTIN_SIGNATURE_MODELS
         "${CMAKE_CURRENT_SOURCE_DIR}/${_stanli_signature_model}")
  else()
    list(APPEND STANLI_DENSITY_SIGNATURE_MODELS
         "${CMAKE_CURRENT_SOURCE_DIR}/${_stanli_signature_model}")
  endif()
endforeach()
if(STANLI_STANC_EXECUTABLE AND EXISTS "${STANLI_STANC_EXECUTABLE}")
  set(_stanli_signature_common_dependencies
      dump_function_specs
      "${STANLI_STANC_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/function_signature_common.py")
  if(STANLI_STANC_EXECUTABLE STREQUAL _stanli_stanc_legacy
     AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanc.src")
    list(APPEND _stanli_signature_common_dependencies
         "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanc.src")
  endif()
  add_custom_command(
    OUTPUT ${STANLI_BUILTIN_SIGNATURE_MODELS}
    COMMAND ${STANLI_FIXTURE_PYTHON}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_builtin_signature_models.py"
            --stanc "${STANLI_STANC_EXECUTABLE}"
            --registry $<TARGET_FILE:dump_function_specs>
            --manifest
            "${CMAKE_BINARY_DIR}/signature_manifests/builtin_signatures_manifest.json"
    DEPENDS ${_stanli_signature_common_dependencies}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_builtin_signature_models.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating builtin signature models"
    VERBATIM)
  add_custom_command(
    OUTPUT ${STANLI_DENSITY_SIGNATURE_MODELS}
    COMMAND ${STANLI_FIXTURE_PYTHON}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_density_signature_model.py"
            --stanc "${STANLI_STANC_EXECUTABLE}"
            --registry $<TARGET_FILE:dump_function_specs>
            --manifest
            "${CMAKE_BINARY_DIR}/signature_manifests/density_signatures_manifest.json"
    DEPENDS ${_stanli_signature_common_dependencies}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_density_signature_model.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating density signature models"
    VERBATIM)
  add_custom_target(stanli_signature_models ALL
    DEPENDS ${STANLI_BUILTIN_SIGNATURE_MODELS}
            ${STANLI_DENSITY_SIGNATURE_MODELS})
endif()

# Installable: the native sampler, the parity checker, the shared
# library the language bindings load, and the public C API header.
# `cmake --install build-rel --prefix ...` is the whole story;
# the Python wheel does its own copying (tools/build_wheel.sh).
install(TARGETS stanli_cli stanli_run stanli_check
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT NativeTools)
# Sanitizer builds share the instrumented core to keep test links small.
# Relocated native tools need that library alongside them as well.
get_target_property(_stanli_core_type stanli TYPE)
if(_stanli_core_type STREQUAL "SHARED_LIBRARY")
  install(TARGETS stanli
          LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT NativeTools
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT NativeTools)
  if(APPLE)
    set(_stanli_tool_rpath "@loader_path")
  elseif(UNIX)
    set(_stanli_tool_rpath "$ORIGIN")
  endif()
  if(DEFINED _stanli_tool_rpath)
    set_property(TARGET stanli_cli stanli_run stanli_check APPEND PROPERTY
                 INSTALL_RPATH "${_stanli_tool_rpath}")
  endif()
endif()
if(NOT STANLI_EMBED_OBJECT AND STANLI_PORTABLE_COMPILER)
  install(PROGRAMS "${STANLI_PORTABLE_COMPILER}"
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          RENAME "stanli-compile${CMAKE_EXECUTABLE_SUFFIX}"
          COMPONENT NativeTools)
endif()
install(TARGETS stanli_shared
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES runtime/include/stanli/capi.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/stanli)

if(STANLI_EMBED_OBJECT OR STANLI_PORTABLE_COMPILER)
  set(_stanli_deploy_stanc "${_stanli_stanc_legacy}")
  if(NOT EXISTS "${_stanli_deploy_stanc}")
    set(_stanli_deploy_stanc "${STANLI_STANC_EXECUTABLE}")
  endif()
  if(EXISTS "${_stanli_deploy_stanc}")
    add_test(NAME test_compiler_deployment
             COMMAND ${CMAKE_COMMAND}
                     -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                     -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
                     -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/compiler-deployment
                     -DBINDIR=${CMAKE_INSTALL_BINDIR}
                     -DCONFIG=$<CONFIG>
                     -DEXE_SUFFIX=${CMAKE_EXECUTABLE_SUFFIX}
                     -DEMBEDDED=$<BOOL:${STANLI_EMBED_OBJECT}>
                     -DSTANC=${_stanli_deploy_stanc}
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_compiler_deployment.cmake)
  endif()
endif()

# The BLAS provider the build was configured for, checked against what the
# runtime reports and what the shipped library imports.
if(STANLI_ACCELERATE)
  set(STANLI_EXPECTED_BLAS accelerate)
else()
  set(STANLI_EXPECTED_BLAS none)
endif()
stanli_add_test(test_blas_backend)
target_compile_definitions(test_blas_backend PRIVATE
  STANLI_EXPECTED_BLAS="${STANLI_EXPECTED_BLAS}")
if(STANLI_ENABLE_JIT)
  stanli_add_test(test_jit_blas OPTIMIZED)
  stanli_add_test(test_veclift_avx512 OPTIMIZED)
  target_link_libraries(test_veclift_avx512 PRIVATE veclift)
  set_property(GLOBAL PROPERTY "STANLI_SUITE_VECLIFT_test_veclift_avx512" TRUE)
  stanli_add_test(test_jit_small_linalg OPTIMIZED)
endif()
if(NOT EMSCRIPTEN AND NOT WIN32)
  add_test(NAME test_blas_link
           COMMAND ${CMAKE_COMMAND}
                   -DLIBRARY=$<TARGET_FILE:stanli_shared>
                   -DEXPECTED=${STANLI_EXPECTED_BLAS}
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_blas_link.cmake)
endif()
# The model whose lowered program test_dense_blas inspects, compiled the way
# the MIR fixtures are; outside tests/fixtures so that the fixture corpora do
# not pick it up.
set(STANLI_ACCELERATE_MODEL_MIR
    "${CMAKE_CURRENT_BINARY_DIR}/accelerate/dense_model.mir")
add_custom_command(
  OUTPUT "${STANLI_ACCELERATE_MODEL_MIR}"
  COMMAND ${STANLI_FIXTURE_PYTHON}
          "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_fixtures.py"
          --stanli-check $<TARGET_FILE:stanli_check>
          --source-dir tests/accelerate
          --output-dir "${CMAKE_CURRENT_BINARY_DIR}/accelerate"
  DEPENDS ${_stanli_fixture_dependencies}
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/accelerate/dense_model.stan"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Generating the accelerate test model's MIR"
  VERBATIM)
add_custom_target(stanli_accelerate_model_mir
                  DEPENDS "${STANLI_ACCELERATE_MODEL_MIR}")
add_dependencies(stanli_accelerate_model_mir stanli_check)
stanli_add_test(test_dense_blas OPTIMIZED ARGS "${STANLI_ACCELERATE_MODEL_MIR}")
set_property(GLOBAL PROPERTY "STANLI_SUITE_ACCEL_test_dense_blas" TRUE)
list(APPEND STANLI_DEBUG_SWITCH_TESTS test_dense_blas)
# Its STANLI_DISABLE_FUSED_GLM and STANLI_FUSED_GLM_DIAG cases skip
# themselves without the switches; the rest runs in every build.
list(APPEND STANLI_DEBUG_SWITCH_TESTS test_stanlir_fuse_glm)

set(STANLI_TESTS
  test_execution_report test_json_writer test_rng
  test_executor test_densities test_wiener test_tile_calls
  test_matvec test_eigen
  test_mnc test_stan240
  test_eight_schools test_glm test_normal_glm test_nuts test_walnuts
  test_model_adapter test_sampler_parity
  test_stanlir_eval test_transforms test_eltwise test_sort test_scalar_binary
  test_kernel_dynamic_length
  test_novar_p2
  test_sum_accuracy
  test_lower
  test_lower_views
  test_native_matrix_pullbacks test_lyapunov test_complex_linalg
  test_novar_p1
  test_data test_e2e test_sampling
  test_ode_prog test_stanlir_program_conformance test_fixed_nvector
  test_ode_adjoint_direct
  test_structured_checks
  test_stanlir_unary_ops test_stanlir_binary_ops test_stanlir_reduction_ops
  test_pass_dump
  test_function_registry test_function_shape
  test_solve test_solve_forwards test_solve_reuse
  test_write_array test_pool test_bridgestan test_mixture
  test_jit_fused_kernels
  test_block_math_ulp
  test_gamma_inc_ulp
  test_stanlir
  test_stanlir_passes_algebra test_stanlir_passes_inline
  test_stanlir_passes_dce test_stanlir_passes_sroa test_stanlir_passes_data
  test_stanlir_passes_loops test_stanlir_passes_stanc
  test_stanlir_dyn test_stanlir_dyn_fuzzer test_stanlir_dyn_jit test_dyn_threaded test_stanlir_udf_recursion
  test_stanlir_verify test_stanlir_lower test_stanlir_fuse_glm
  test_stanlir_small_matrix
  test_stanlir_fuzzer
  test_stanlir_background_jit
  test_stanlir_reroll
  test_adjoint test_diagnose test_multichain test_newtrans test_rejectprint
  test_odevariadic test_callback_values test_algebra
  test_callback_runner_lifetime test_brmsmono
  test_udf_activity
  test_reduce_sum test_row_kernel test_parfor_loops
  test_structured_arrays test_pathfinder test_algorithms test_unconstrain
  test_init_interp test_constrain_structured test_novar_p2_constrain
  test_csr_times_vector
  test_laplace
  test_sparse_indicator_mv
  test_stdlib_programs)
foreach(STANLI_TEST IN LISTS STANLI_TESTS)
  stanli_add_test(${STANLI_TEST})
endforeach()
# Deeply nested MIR decode/destroy trees overflow MinGW's 2 MB stack at -O0.
stanli_add_test(test_mir_decode OPTIMIZED)
stanli_add_test(test_novar_p2_matrix OPTIMIZED)
stanli_add_test(test_sampler_extreme_parity OPTIMIZED)
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # MinGW-w64 GCC miscompiles upstream deps/stan hmc_nuts_* service templates
  # (23-27 arguments + deeply inlined Boost mixmax/Eigen) at -O3 (non-canonical
  # RNG pointer in mixmax_engine::operator() even with STANLI_DISABLE_JIT=1).
  # Compile only this test TU at -O1 while still exercising the full -O3
  # runtime and Win64 JIT.
  target_compile_options(test_sampler_extreme_parity PRIVATE -O1)
endif()
stanli_add_test(test_wa_parallel NO_REGISTER)
set(STANLI_WA_PARALLEL_SHARDS 4)
math(EXPR _wa_parallel_last "${STANLI_WA_PARALLEL_SHARDS} - 1")
foreach(_shard RANGE ${_wa_parallel_last})
  add_test(NAME test_wa_parallel_${_shard}
           COMMAND $<TARGET_FILE:stanli_tests_tsan> --suite test_wa_parallel
                   --shard ${_shard}/${STANLI_WA_PARALLEL_SHARDS}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
# Matrix-argument stdlib densities (~8,500 cases across all masks/overloads,
# each of which lowers its fixture): shard across 8 parallel CTest entries so
# that slower CI runners and ASan stay well below CTest's per-test timeout.
# With 4 shards, an ASan shard would take about 330 s on Linux CI.
stanli_add_test(test_stdlib_matrix OPTIMIZED NO_REGISTER)
set(STANLI_STDLIB_MATRIX_SHARDS 8)
math(EXPR _stdlib_matrix_last "${STANLI_STDLIB_MATRIX_SHARDS} - 1")
foreach(_shard RANGE ${_stdlib_matrix_last})
  add_test(NAME test_stdlib_matrix_${_shard}
           COMMAND $<TARGET_FILE:stanli_tests_math_full> --suite test_stdlib_matrix
                   --shard ${_shard}/${STANLI_STDLIB_MATRIX_SHARDS}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
# The end-to-end cases of pass_sink_target_add_twosum compile Stan source.
stanli_embed_stanc(test_stanlir_passes_stanc)
# test_compiled_model compiles a Stan model with a sparse design matrix.
stanli_embed_stanc(test_sparse_indicator_mv)
# runtime_range_dot_source compiles Stan source.
stanli_embed_stanc(test_stanlir_lower)
# The end-to-end cases compare whole models with Stan Math.
stanli_embed_stanc(test_stanlir_small_matrix)
# Issue #1056 E2E CJS multistate models compile Stan source when embedded.
stanli_embed_stanc(test_parfor_loops)
# Pure StanLIR IR unit test: links stanli_ir without heavy Stan Math kernels,
# SUNDIALS, MIR fixtures or the Stan Math test PCH. This is why
# stanlir_stage.cpp and stanlir_builder.cpp, the two objects that it takes
# from stanli_ir, are not in a unity bundle: the linker would take the whole
# bundle, and the other sources in it need the rest of the runtime.
add_executable(test_stanlir_stage tests/test_stanlir_stage.cpp)
target_link_libraries(test_stanlir_stage PRIVATE stanli_ir)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_stanlir_stage PRIVATE -O0)
endif()
add_test(NAME test_stanlir_stage COMMAND test_stanlir_stage
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
stanli_add_test(test_cross_path DEBUG_SWITCHES_ONLY)
stanli_add_test(test_rapidjson_ns SOURCES tests/test_rapidjson_ns_stock.cpp)
stanli_add_test(test_stdlib_density OPTIMIZED NO_REGISTER SOURCES
  tests/test_stdlib_density_part1.cpp tests/test_stdlib_density_part2.cpp
  tests/test_stdlib_density_part3.cpp tests/test_stdlib_density_part4.cpp
  tests/test_stdlib_density_part5.cpp)
# Every density family in one process takes over four minutes under
# AddressSanitizer, so ctest runs its test groups in shards.
set(STANLI_STDLIB_DENSITY_SHARDS 8)
math(EXPR _stdlib_density_last "${STANLI_STDLIB_DENSITY_SHARDS} - 1")
foreach(_shard RANGE ${_stdlib_density_last})
  add_test(NAME test_stdlib_density_${_shard}
           COMMAND $<TARGET_FILE:stanli_tests_math_full> --suite test_stdlib_density
                   --shard ${_shard}/${STANLI_STDLIB_DENSITY_SHARDS}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
# @vjp functions, compiled from Stan source by the embedded stanc3: once on
# the interpreter and once with every program on the JIT, both verifying the
# IR after each pass.
if(STANLI_EMBED_OBJECT OR STANLI_PORTABLE_COMPILER)
  # High-value buffer/SUNDIALS/control-flow suites run both with the embedded
  # compiler and via the portable `stanli-compile` fallback in ASan/TSan builds.
  function(stanli_add_engine_test_portable name)
    cmake_parse_arguments(_et "VERIFY" "" "" ${ARGN})
    stanli_add_test(${name})
    stanli_test_stanc(${name})
    set(_prefix "")
    if(_et_VERIFY)
      set(_prefix "STANLI_VERIFY_IR=1;")
    endif()
    set_tests_properties(${name} PROPERTIES ENVIRONMENT
                         "${_prefix}STANLI_DISABLE_JIT=1")
    if(STANLI_ENABLE_JIT)
      stanli_test_bucket(${name} _et_bucket)
      add_test(NAME ${name}_jit COMMAND stanli_tests_${_et_bucket} --suite ${name}
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(${name}_jit PROPERTIES ENVIRONMENT
                           "${_prefix}STANLI_JIT_FORCE=1;STANLI_JIT_SYNC=1")
    endif()
  endfunction()
  # The quadrature kernel: values, gradients and errors of integrate_1d and
  # its variants, against Stan Math and closed forms, on the interpreter and
  # the JIT.
  stanli_add_engine_test_portable(test_quadrature)
  # The ODE, adjoint ODE, algebra and DAE kernels, which run on doubles
  # only, against Stan Math's var solvers: values, adjoints and errors.
  stanli_add_test(test_novar_p3)
  stanli_test_stanc(test_novar_p3)
  # Control-flow x feature interaction matrix across interpreter and JIT.
  stanli_add_test(test_cf_matrix MODEL_TEST STANC VERIFY POISON)
  # Bounded runtime containers, upper-bound tracking, slicing, and ops.
  stanli_add_test(test_bounded_containers MODEL_TEST STANC VERIFY POISON FULL_ACCEPTANCE)
  # Runtime solver controls, callback args, DAE times, map_rect int data,
  # nested/standalone/reduce_sum solvers, and @vjp callbacks.
  stanli_add_test(test_solver_runtime MODEL_TEST STANC VERIFY POISON)
endif()
if(STANLI_EMBED_OBJECT)
  # Register an embedded-stanc C++ test on the interpreter and (when enabled)
  # on the JIT; pass VERIFY to set STANLI_VERIFY_IR=1 for both runs.
  function(stanli_add_engine_test name)
    cmake_parse_arguments(_et "VERIFY" "" "" ${ARGN})
    stanli_add_test(${name})
    stanli_embed_stanc(${name})
    set(_prefix "")
    if(_et_VERIFY)
      set(_prefix "STANLI_VERIFY_IR=1;")
    endif()
    set_tests_properties(${name} PROPERTIES ENVIRONMENT
                         "${_prefix}STANLI_DISABLE_JIT=1")
    if(STANLI_ENABLE_JIT)
      stanli_test_bucket(${name} _et_bucket)
      add_test(NAME ${name}_jit COMMAND stanli_tests_${_et_bucket} --suite ${name}
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(${name}_jit PROPERTIES ENVIRONMENT
                           "${_prefix}STANLI_JIT_FORCE=1;STANLI_JIT_SYNC=1")
    endif()
  endfunction()
  stanli_add_engine_test(test_custom_vjp VERIFY)
  # End-to-end complex front-door desugaring tests compile Stan source (and
  # exercise both interpreter and JIT in one process).
  stanli_add_test(test_complex)
  stanli_embed_stanc(test_complex)
  stanli_add_engine_test(test_stateful_loops VERIFY)
  # @grad functions: the same two engines, and each model on both engines
  # in one process (engines_match).
  stanli_add_engine_test(test_grad_annotation VERIFY)
  # @vectorize functions and densities: the same two engines.
  stanli_add_engine_test(test_vectorize_annotation VERIFY)
  # Lower-upper parameter bounds checked once at preparation, against the
  # same bounds checked on every gradient, on the interpreter and the JIT.
  stanli_add_engine_test(test_constrain_constant_bounds VERIFY)
  # runtime/stdlib's @vjp functions (std_normal_lcdf, log_inv_logit_diff)
  # against Stan Math and finite differences, on the interpreter and on
  # the JIT.
  stanli_add_engine_test(test_stdlib_custom_vjp VERIFY)
  # runtime/stdlib GP covariance edge-case and parity tests on interp and JIT.
  stanli_add_engine_test(test_stdlib_gp VERIFY)
  # runtime/stdlib gaussian_dlm_obs_lpdf and hmm_marginal parity tests on
  # interp and JIT.
  stanli_add_engine_test(test_dlm_obs VERIFY)
  stanli_add_engine_test(test_hmm_marginal VERIFY)
  # pass_unique_rows: each collapsed likelihood and deduplicated product
  # against the same model compiled without it, and the interpreter's bits
  # on the JIT (the test picks the engine for each program itself).
  stanli_add_test(test_stanlir_unique_row)
  stanli_embed_stanc(test_stanlir_unique_row)
  set_tests_properties(test_stanlir_unique_row PROPERTIES ENVIRONMENT
                       "STANLI_VERIFY_IR=1")
  # Metamorphic Producer x Consumer x Context oracle for bounded runtime slices.
  stanli_add_test(test_bounded_metamorphic MODEL_TEST VERIFY POISON FULL_ACCEPTANCE)
  stanli_embed_stanc(test_bounded_metamorphic)
  # First-class --ablate-pass bitmask parsing, pass gating, and gradient parity.
  stanli_add_test(test_ablate_pass)
  stanli_embed_stanc(test_ablate_pass)
  set_tests_properties(test_ablate_pass PROPERTIES ENVIRONMENT
                       "STANLI_VERIFY_IR=1;STANLI_POISON_SCRATCH=1")
endif()
# The parts of these two that check the environment switches themselves,
# which only a build that reads the switches can run.
if(STANLI_DEBUG_SWITCHES)
  foreach(_stanli_split test_wa_parallel test_pass_dump)
    stanli_test_bucket(${_stanli_split} _split_bucket)
    add_test(NAME ${_stanli_split}_switches
             COMMAND stanli_tests_${_split_bucket} --suite ${_stanli_split} --switches
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
endif()
set_tests_properties(test_ode_prog PROPERTIES TIMEOUT 180)

# The C ABI lives only in the shared library. Test it through that shipped
# boundary rather than compiling capi.cpp into the C++ unit-test library.
# Under the fast-test policy it still gets -O0, but deliberately not the shared
# PCH: force-including stan-math would pull TBB references across the C boundary
# this executable is meant to verify in isolation.
add_library(test_capi OBJECT tests/test_capi.cpp)
target_compile_definitions(test_capi PRIVATE "main=test_capi_main")
target_link_libraries(test_capi PRIVATE stanli_shared)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_capi PRIVATE -O0)
endif()
stanli_register_dispatch_suite(capi test_capi)
add_test(NAME test_capi COMMAND stanli_tests_capi --suite test_capi
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
# Unloading the library while its JIT worker compiles (dlclose or
# FreeLibrary, as R does).
if(STANLI_ENABLE_JIT AND (STANLI_EMBED_STANC OR STANLI_PORTABLE_COMPILER))
  add_executable(test_jit_unload tests/test_jit_unload.cpp)
  target_include_directories(test_jit_unload PRIVATE runtime/include libs/veclift/include)
  target_link_libraries(test_jit_unload PRIVATE ${CMAKE_DL_LIBS}
                        Threads::Threads)
  if(STANLI_EMBED_STANC)
    target_compile_definitions(test_jit_unload PRIVATE STANLI_EMBED_STANC)
  elseif(STANLI_PORTABLE_COMPILER)
    target_link_libraries(test_jit_unload PRIVATE stanli_stanc_process)
    target_compile_definitions(test_jit_unload PRIVATE
      STANLI_PORTABLE_COMPILER_PATH="${STANLI_PORTABLE_COMPILER}")
  endif()
  add_dependencies(test_jit_unload stanli_shared)
  add_test(NAME test_jit_unload
           COMMAND test_jit_unload $<TARGET_FILE:stanli_shared>)
  set_tests_properties(test_jit_unload PROPERTIES TIMEOUT 120)
endif()
# Its cases that run chains in threads need STAN_THREADS, which
# STANLI_THREADS defines outside Emscripten, and it fails when the library
# disagrees.
if(STANLI_THREADS AND NOT EMSCRIPTEN)
  target_compile_definitions(test_capi PRIVATE STANLI_TEST_EXPECT_THREAD_SAFE=1)
else()
  target_compile_definitions(test_capi PRIVATE STANLI_TEST_EXPECT_THREAD_SAFE=0)
endif()

# Parallel chains with dense linear algebra, through the shipped library.
# getrusage and the thread count are POSIX-only. Every variant compiles Stan
# source, so it needs the embedded compiler, and each one is registered only
# in a build that has what it checks; the test fails when the library lacks
# it. The accelerated kernels run with STANLI_ACCELERATE on macOS 15 or later
# (Darwin 24), where tests/accelerated_kernels.hpp expects them. Without
# them, test_blas_determinism and its _parallel_blas_plain variant run; with
# them, its _parallel_blas variant and test_blas_chains_* run instead, the
# latter only with threaded chains and their _parallel_* runs only with the
# developer switch STANLI_PERFORMANCE_CORES.
set(STANLI_TEST_ACCELERATED_KERNELS OFF)
if(STANLI_ACCELERATE AND CMAKE_HOST_APPLE AND NOT CMAKE_CROSSCOMPILING AND
   CMAKE_HOST_SYSTEM_VERSION VERSION_GREATER_EQUAL 24)
  set(STANLI_TEST_ACCELERATED_KERNELS ON)
endif()
if(NOT WIN32)
  # The same gradient in many processes at once gives the same bits.
  add_executable(test_blas_determinism tests/test_blas_determinism.cpp)
  target_link_libraries(test_blas_determinism PRIVATE stanli_shared
                        Threads::Threads)
  add_executable(test_blas_chains tests/test_blas_chains.cpp)
  target_link_libraries(test_blas_chains PRIVATE stanli_shared Threads::Threads)
  foreach(_target test_blas_determinism test_blas_chains)
    target_compile_definitions(${_target} PRIVATE
      STANLI_TEST_EXPECT_EMBEDDED_STANC=$<BOOL:${STANLI_EMBED_OBJECT}>)
  endforeach()
  if(STANLI_EMBED_OBJECT)
    add_test(NAME test_blas_determinism COMMAND test_blas_determinism
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    if(STANLI_TEST_ACCELERATED_KERNELS)
      add_test(NAME test_blas_determinism_parallel_blas
               COMMAND test_blas_determinism --parallel-blas
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    else()
      add_test(NAME test_blas_determinism_parallel_blas_plain
               COMMAND test_blas_determinism --parallel-blas-plain
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
  endif()
  if(STANLI_EMBED_OBJECT AND STANLI_TEST_ACCELERATED_KERNELS AND STANLI_THREADS)
    foreach(_model gp product)
      add_test(NAME test_blas_chains_${_model} COMMAND test_blas_chains ${_model}
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      if(STANLI_DEBUG_SWITCHES)
        foreach(_cores free filled)
          set(_name test_blas_chains_${_model}_parallel_${_cores})
          add_test(NAME ${_name} COMMAND test_blas_chains ${_model} ${_cores}
                   WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
          list(APPEND STANLI_DEBUG_SWITCH_TESTS ${_name})
        endforeach()
      endif()
    endforeach()
  endif()
endif()

# The Laplace whitening builder, through the same boundary. Its models are
# Stan source, so only a build with the embedded compiler registers it.
add_library(test_laplace_capi OBJECT tests/test_laplace_capi.cpp)
target_compile_definitions(test_laplace_capi PRIVATE "main=test_laplace_capi_main")
target_link_libraries(test_laplace_capi PRIVATE stanli_shared)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_laplace_capi PRIVATE -O0)
endif()
stanli_register_dispatch_suite(capi test_laplace_capi)
if(STANLI_EMBED_OBJECT)
  add_test(NAME test_laplace_capi
           COMMAND stanli_tests_capi --suite test_laplace_capi
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# Fuzz targets for input that arrives from callers as bytes or sizes: the
# whitening member of the BridgeStan manifest, the low-rank whitening and
# sparse-factor arguments, and data JSON. Each one replays its seed corpus
# under CTest in every build, so the harnesses cannot rot, and a crash input
# added to tests/fuzz/corpus/ becomes a regression test. STANLI_FUZZ links
# the same harnesses against libFuzzer.
foreach(_fuzz manifest lowrank data mir)
  add_executable(fuzz_${_fuzz}_replay tests/fuzz/fuzz_${_fuzz}.cpp
    tests/fuzz/replay_main.cpp $<TARGET_OBJECTS:stanli_tbb_stub>)
  target_link_libraries(fuzz_${_fuzz}_replay PRIVATE
                        ${STANLI_TEST_RUNTIME_TARGET})
  add_test(NAME fuzz_${_fuzz}_corpus
           COMMAND fuzz_${_fuzz}_replay tests/fuzz/corpus/${_fuzz}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(STANLI_FUZZ)
    add_executable(fuzz_${_fuzz} tests/fuzz/fuzz_${_fuzz}.cpp
      $<TARGET_OBJECTS:stanli_tbb_stub>)
    target_link_libraries(fuzz_${_fuzz} PRIVATE stanli)
    target_link_options(fuzz_${_fuzz} PRIVATE -fsanitize=fuzzer)
  endif()
endforeach()

# write_array lowered beside log_prob, through the same boundary.
add_executable(test_wa_parallel_abi tests/test_wa_parallel_abi.cpp)
target_link_libraries(test_wa_parallel_abi PRIVATE stanli_shared)
add_dependencies(test_wa_parallel_abi stanli_mir_fixtures)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_wa_parallel_abi PRIVATE -O0)
endif()
add_test(NAME test_wa_parallel_abi COMMAND test_wa_parallel_abi
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# fixed_param, Laplace, Pathfinder and ADVI, through the same boundary.
add_library(test_capi_algorithms OBJECT tests/test_capi_algorithms.cpp)
target_compile_definitions(test_capi_algorithms PRIVATE "main=test_capi_algorithms_main")
target_link_libraries(test_capi_algorithms PRIVATE stanli_shared)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_capi_algorithms PRIVATE -O0)
endif()
stanli_register_dispatch_suite(capi test_capi_algorithms)
add_test(NAME test_capi_algorithms
         COMMAND stanli_tests_capi --suite test_capi_algorithms
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_library(test_function OBJECT tests/test_function.cpp)
target_compile_definitions(test_function PRIVATE "main=test_function_main")
target_link_libraries(test_function PRIVATE stanli_shared)
if(STANLI_FAST_TEST_TUS)
  target_compile_options(test_function PRIVATE -O0)
endif()
stanli_register_dispatch_suite(capi test_function)
add_test(NAME test_function
         COMMAND stanli_tests_capi --suite test_function
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
foreach(_stanli_disp_bucket runtime tsan replay_numerics math_core math_full embed_stanc portable_stanc capi)
  stanli_finalize_test_dispatcher(${_stanli_disp_bucket})
endforeach()
# These C ABI tests compile Stan source in the cases that need the embedded
# compiler, and the first three check the error path without it. Each one
# fails when the library disagrees with the build about which it has.
foreach(_target test_capi test_capi_algorithms test_function test_laplace_capi)
  target_compile_definitions(${_target} PRIVATE
    STANLI_TEST_EXPECT_EMBEDDED_STANC=$<BOOL:${STANLI_EMBED_OBJECT}>)
endforeach()
if(Python3_Interpreter_FOUND)
  add_executable(capi_function_reference tests/capi_function_reference.cpp)
  target_link_libraries(capi_function_reference PRIVATE stanli_shared)
  add_dependencies(capi_function_reference stanli_mir_fixtures)
  add_test(NAME standalone_function_reference
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_function_reference.py
            $<TARGET_FILE:capi_function_reference>)
endif()

# Every checkout under deps/ that is present, deps/stanc3/*.src and the
# stamps of the embedded compiler this build links agree with deps/pins.env
# (tools/toolchain.py check_deps). Outside the Python 3.11 block below: a
# drifted dependency must fail every build that runs ctest.
add_test(NAME test_deps_pins
         COMMAND ${Python3_EXECUTABLE} tests/test_deps_pins.py
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
if(STANLI_EMBED_OBJECT)
  get_filename_component(_stanli_embed_dir "${STANLI_EMBED_OBJECT}" DIRECTORY)
  set_tests_properties(test_deps_pins PROPERTIES
    ENVIRONMENT "STANLI_EMBED_DIR=${_stanli_embed_dir}")
endif()

# The conformance gate has its own failure modes (parser drift, a broad policy
# rule, nonfinite comparison, partition loss) which C++ runtime tests cannot
# exercise. Python 3.11 supplies the TOML parser in the standard library;
# standalone runs on older Python use the Tomli backport in requirements.txt.
find_package(Python3 3.11 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME test_corpus_sampling_harness
           COMMAND ${Python3_EXECUTABLE} tests/test_corpus_sampling.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_corpus_sampling
           COMMAND ${Python3_EXECUTABLE} tools/check_corpus_sampling.py
                   --build ${CMAKE_CURRENT_BINARY_DIR}
                   --output ${CMAKE_CURRENT_BINARY_DIR}/corpus-sampling/results.json
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(test_corpus_sampling PROPERTIES TIMEOUT 180)
  add_test(NAME test_stanli_cli
           COMMAND ${Python3_EXECUTABLE} tests/test_stanli_cli.py
                   $<TARGET_FILE:stanli_cli> $<TARGET_FILE:stanli_run>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_dependencies(stanli_cli stanli_mir_fixtures)
  set_tests_properties(test_stanli_cli PROPERTIES TIMEOUT 600)
  # install.sh, the Homebrew formula generator and the Python entry point.
  add_test(NAME test_cli_packaging
           COMMAND ${Python3_EXECUTABLE} -m unittest tests/test_cli_packaging.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # The Python entry point loads this build's library, which an ordinary
  # interpreter cannot do under a sanitizer.
  if(NOT STANLI_SANITIZE)
    set_tests_properties(test_cli_packaging PROPERTIES ENVIRONMENT
      "STANLI_LIB=$<TARGET_FILE:stanli_shared>;STANLI_EXE=$<TARGET_FILE:stanli_cli>")
  endif()
  add_test(NAME test_run_timings
           COMMAND ${Python3_EXECUTABLE} tests/test_run_timings.py
                   $<TARGET_FILE:stanli_run>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # A native process supplies the sanitizer runtime when it loads the shipped
  # C ABI library. Loading that instrumented library into an ordinary Python
  # interpreter with ctypes leaves ASan symbols unresolved on Linux.
  add_executable(capi_rng_reference tests/capi_rng_reference.cpp)
  target_link_libraries(capi_rng_reference PRIVATE stanli_shared)
  add_dependencies(capi_rng_reference stanli_mir_fixtures)
  add_test(NAME test_run_rng
           COMMAND ${Python3_EXECUTABLE} tests/test_run_rng.py
                   $<TARGET_FILE:stanli_run> $<TARGET_FILE:capi_rng_reference>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_corpus_bench
           COMMAND ${Python3_EXECUTABLE} tests/test_corpus_bench.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_bench_select
           COMMAND ${Python3_EXECUTABLE} tests/test_bench_select.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_corpus_bench_cache
           COMMAND ${Python3_EXECUTABLE} tests/test_corpus_bench_cache.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_benchmark_points
           COMMAND ${Python3_EXECUTABLE} tests/test_benchmark_points.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # The point generator's tests load this build's library into Python and
  # run the stanli-compile CLI built beside the embedded object; with both
  # named, a missing one fails them. Not in a sanitizer build, whose library
  # an ordinary interpreter cannot load, nor on Windows, where the tests do
  # not look for a DLL.
  if(STANLI_EMBED_OBJECT AND NOT STANLI_SANITIZE AND NOT WIN32)
    get_filename_component(_stanli_embed_dir "${STANLI_EMBED_OBJECT}" DIRECTORY)
    set_tests_properties(test_benchmark_points PROPERTIES ENVIRONMENT
      "STANLI_LIB=$<TARGET_FILE:stanli_shared>;STANLI_COMPILE=${_stanli_embed_dir}/stanli-compile")
  endif()
  add_test(NAME test_corpus_inventory
           COMMAND ${Python3_EXECUTABLE} tests/test_corpus_inventory.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_toolchain
           COMMAND ${Python3_EXECUTABLE} tests/test_toolchain.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_ctsem_program
           COMMAND ${Python3_EXECUTABLE} tests/test_ctsem_program.py
                   $<TARGET_FILE:stanli_check> $<TARGET_FILE:execution_manifest>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # Only the preparation timings need to run alone; compiling the models
  # is most of the work and can share the machine. Skip timing gates under
  # sanitizers where instrumentation skews wall-clock ratios.
  if(NOT STANLI_SANITIZE)
    add_test(NAME test_prep_scaling_models
             COMMAND ${Python3_EXECUTABLE} tests/test_prep_scaling.py compile
                     $<TARGET_FILE:stanli_check>
                     ${CMAKE_CURRENT_BINARY_DIR}/prep_scaling
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_prep_scaling_models PROPERTIES
      FIXTURES_SETUP prep_scaling_models PROCESSORS 4)
    add_test(NAME test_prep_scaling
             COMMAND ${Python3_EXECUTABLE} tests/test_prep_scaling.py time
                     $<TARGET_FILE:bench_grad>
                     ${CMAKE_CURRENT_BINARY_DIR}/prep_scaling
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_prep_scaling PROPERTIES
      RUN_SERIAL TRUE FIXTURES_REQUIRED prep_scaling_models)
    add_test(NAME test_prep_data_calls
             COMMAND ${Python3_EXECUTABLE} tests/test_prep_data_calls.py
                     $<TARGET_FILE:stanli_check> $<TARGET_FILE:bench_grad>
                     ${CMAKE_CURRENT_BINARY_DIR}/prep_data_calls
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_prep_data_calls PROPERTIES RUN_SERIAL TRUE)
    add_test(NAME test_prep_loop_body
             COMMAND ${Python3_EXECUTABLE} tests/test_prep_loop_body.py
                     $<TARGET_FILE:bench_grad> $<TARGET_FILE:stanli_check>
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_prep_loop_body PROPERTIES RUN_SERIAL TRUE)
  endif()
  add_test(NAME test_missing_data
           COMMAND ${Python3_EXECUTABLE} tests/test_missing_data.py
                   $<TARGET_FILE:bench_grad> $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_corpus_reports
           COMMAND ${Python3_EXECUTABLE} tests/test_corpus_reports.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_gen_web_models
           COMMAND ${Python3_EXECUTABLE} tests/test_gen_web_models.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_testing_table
           COMMAND ${Python3_EXECUTABLE} tests/test_testing_table.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_conformance_harness
           COMMAND ${Python3_EXECUTABLE} tests/test_conformance.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_pe_unwind
           COMMAND ${Python3_EXECUTABLE} tests/test_pe_unwind.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
    add_test(NAME test_windows_unwind_tables
             COMMAND ${Python3_EXECUTABLE} tools/check_pe_unwind.py
                     $<TARGET_FILE:stanli_check> $<TARGET_FILE:stanli_run>
                     $<TARGET_FILE:stanli_cli> $<TARGET_FILE:stanli_shared>
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_portable_mir_tags_generation
           COMMAND ${Python3_EXECUTABLE} compiler/portable_ir/gen_wire_tags.py
                   --check
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_function_model_generation
           COMMAND ${Python3_EXECUTABLE} tools/gen_function_models.py --check
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(STANLI_STANC_EXECUTABLE AND EXISTS "${STANLI_STANC_EXECUTABLE}")
    add_test(NAME test_density_signature_model_generation
             COMMAND ${Python3_EXECUTABLE}
                     tools/generate_density_signature_model.py
                     --stanc ${STANLI_STANC_EXECUTABLE}
                     --registry $<TARGET_FILE:dump_function_specs> --check
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_sized_functions_reference
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus sized_functions
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_container_flow_generation
           COMMAND ${Python3_EXECUTABLE} tools/gen_container_flow_models.py --check
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_propto_fixture_generation
           COMMAND ${Python3_EXECUTABLE} tools/gen_propto_fixtures.py --check
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_stanc3_good_data
           COMMAND ${Python3_EXECUTABLE} tools/gen_stanc3_good_data.py --check
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_container_flow_reference
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus container_flow
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_container_flow_reference_fixture_passes
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus container_flow
                   --check $<TARGET_FILE:stanli_check>
                   --fixture-passes
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_stanc3_bad
           COMMAND ${Python3_EXECUTABLE} tools/check_stanc3_bad.py
             --build ${CMAKE_CURRENT_BINARY_DIR}
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_oncobayes2_reference
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus oncobayes2
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_oncobayes2_reference_fixture_passes
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus oncobayes2
                   --check $<TARGET_FILE:stanli_check>
                   --fixture-passes
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(STANLI_STANC_EXECUTABLE AND EXISTS "${STANLI_STANC_EXECUTABLE}")
    add_test(NAME test_builtin_signature_model_generation
             COMMAND ${Python3_EXECUTABLE}
                     tools/generate_builtin_signature_models.py
                     --stanc ${STANLI_STANC_EXECUTABLE}
                     --registry $<TARGET_FILE:dump_function_specs> --check
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_signature_manifests
           COMMAND ${Python3_EXECUTABLE} tests/test_signature_manifests.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_function_model_harness
           COMMAND ${Python3_EXECUTABLE} tests/test_function_models.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_function_models
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus functions
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(STANLI_THREADS)
    add_test(NAME test_reduce_sum_cli
             COMMAND ${Python3_EXECUTABLE} tests/test_reduce_sum_cli.py
                     $<TARGET_FILE:stanli_run>
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  # Source-level lit cases are one marked .stan file each. CMake discovers
  # both the dedicated tests/lit tree and existing fixtures that opt in, then
  # gives every case its own CTest entry. Adding coverage needs no build-system
  # edit and no new C++ target. The runner invokes stanli_check, which compiles
  # through the embedded stanc3 pipeline or its stanli-compile executable; a
  # build with neither fails these tests rather than skipping them.
  file(GLOB_RECURSE STANLI_LIT_CANDIDATES CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.stan")
  # The generated signature models are replay tests registered from their
  # manifests below -- they may not exist yet at configure time and
  # regenerate on ordinary builds, so they must be neither lit candidates
  # nor configure dependencies.
  list(FILTER STANLI_LIT_CANDIDATES EXCLUDE
       REGEX
       "tests/fixtures/(builtin|density)_signatures_[0-9]+\\.stan$")
  # The PASS/XFAIL marker controls the broken label below, so changing a
  # source's status must re-run configuration even though the file set did
  # not change.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               ${STANLI_LIT_CANDIDATES})
  foreach(STANLI_LIT_CASE IN LISTS STANLI_LIT_CANDIDATES)
    file(STRINGS "${STANLI_LIT_CASE}" STANLI_LIT_MARKER LIMIT_COUNT 1
         REGEX "^// STANLI-LIT: (PASS|XFAIL)$")
    if(STANLI_LIT_MARKER)
      file(RELATIVE_PATH STANLI_LIT_REL
           "${CMAKE_CURRENT_SOURCE_DIR}/tests" "${STANLI_LIT_CASE}")
      string(REGEX REPLACE "^lit/" "" STANLI_LIT_REL "${STANLI_LIT_REL}")
      string(REGEX REPLACE "\\.stan$" "" STANLI_LIT_NAME
             "${STANLI_LIT_REL}")
      string(REGEX REPLACE "[^A-Za-z0-9_]" "_" STANLI_LIT_NAME
             "${STANLI_LIT_NAME}")
      set(STANLI_LIT_TEST "lit_${STANLI_LIT_NAME}")
      add_test(NAME ${STANLI_LIT_TEST}
               COMMAND ${Python3_EXECUTABLE} tests/lit/run.py
                       ${STANLI_LIT_CASE}
                       $<TARGET_FILE:stanli_check>
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set(STANLI_LIT_LABELS lit)
      if(STANLI_LIT_MARKER MATCHES "XFAIL$")
        list(APPEND STANLI_LIT_LABELS broken)
      endif()
      set_tests_properties(${STANLI_LIT_TEST} PROPERTIES
        LABELS "${STANLI_LIT_LABELS}")
    endif()
  endforeach()
  # The generated signature models, named by the committed manifests so a
  # fresh configure registers every case before the first build generates
  # the files, replay against recorded CmdStan references: log density,
  # gradient, output names and values at the three corpus points. The
  # committed artifact makes this run without a CmdStan checkout;
  # tools/verify_sample.py --corpus signatures refreshes it when coverage
  # moves.
  set(STANLI_SIGNATURE_TIMEOUT_ARGS "")
  if(STANLI_SANITIZE)
    # Match the sanitizer job's ctest --timeout 900 ceiling with headroom for
    # large stdlib-inlined density signature models under ASan -O1 -g1.
    set(STANLI_SIGNATURE_TIMEOUT_ARGS --timeout 860)
  endif()
  # A fixed subset of the signature models also carries the label
  # signature_refs_smoke. Pull requests run only this subset on Linux and
  # Windows, and main/manual runs execute all 74 models. Between them, the ten
  # models cover scalar and vectorized builtins, matrix functions (Cholesky,
  # eigen, QR, quad_form), CDFs, LPDFs, LPMFs, GLMs and multivariate
  # densities. tests/test_ci_policy.py checks these stems against the
  # committed manifests.
  set(STANLI_SIGNATURE_SMOKE_MODELS
      builtin_signatures_01 builtin_signatures_05 builtin_signatures_06
      builtin_signatures_19 builtin_signatures_30
      density_signatures_01 density_signatures_04 density_signatures_14
      density_signatures_16 density_signatures_38)
  set(_stanli_signature_stems)
  foreach(STANLI_SIGNATURE_MODEL IN LISTS STANLI_BUILTIN_SIGNATURE_MODELS
          STANLI_DENSITY_SIGNATURE_MODELS)
    get_filename_component(STANLI_SIGNATURE_STEM
                           "${STANLI_SIGNATURE_MODEL}" NAME_WE)
    list(APPEND _stanli_signature_stems ${STANLI_SIGNATURE_STEM})
  endforeach()
  foreach(_stanli_smoke_stem IN LISTS STANLI_SIGNATURE_SMOKE_MODELS)
    if(NOT _stanli_smoke_stem IN_LIST _stanli_signature_stems)
      message(FATAL_ERROR
        "signature smoke model ${_stanli_smoke_stem} is not in the "
        "committed signature manifests; update "
        "STANLI_SIGNATURE_SMOKE_MODELS")
    endif()
  endforeach()
  # Batch signature_refs into multi-model shards so the 1.8 MB archive is
  # parsed 21 times instead of 74. The three heaviest models run standalone
  # with high COST so they start at t=0; the remaining 8 smoke models form 2
  # smoke shards and the remaining 63 full-only models form 16 balanced shards
  # (3-4 models each, keeping every shard comfortably below the 900 s CTest
  # timeout under ASan/UBSan).
  # Every test carries signature_refs plus exactly one of signature_refs_smoke
  # or signature_refs_full_only, letting PR runs exclude only
  # ^signature_refs_full_only$ in a single ctest invocation.
  set(STANLI_SIGNATURE_HEAVY_MODELS
      density_signatures_09 density_signatures_14 density_signatures_16)
  function(stanli_add_signature_batch TEST_NAME LABELS COST)
    set(_model_args)
    foreach(_stem IN LISTS ARGN)
      list(APPEND _model_args --model ${_stem})
    endforeach()
    add_test(NAME ${TEST_NAME}
             COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py
                     --corpus signatures --check $<TARGET_FILE:stanli_check>
                     --jobs 1 ${_model_args}
                     ${STANLI_SIGNATURE_TIMEOUT_ARGS}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(${TEST_NAME} PROPERTIES
      LABELS "${LABELS}" COST ${COST})
  endfunction()
  set(_stanli_sig_smoke_rest)
  set(_stanli_sig_full_rest)
  foreach(STANLI_SIGNATURE_STEM IN LISTS _stanli_signature_stems)
    if(STANLI_SIGNATURE_STEM IN_LIST STANLI_SIGNATURE_HEAVY_MODELS)
      set(STANLI_SIGNATURE_LABELS "signature_refs;signature_refs_full_only")
      if(STANLI_SIGNATURE_STEM IN_LIST STANLI_SIGNATURE_SMOKE_MODELS)
        set(STANLI_SIGNATURE_LABELS "signature_refs;signature_refs_smoke")
      endif()
      set(STANLI_SIGNATURE_TEST "signature_refs_${STANLI_SIGNATURE_STEM}")
      stanli_add_signature_batch(${STANLI_SIGNATURE_TEST}
                                 "${STANLI_SIGNATURE_LABELS}" 100
                                 ${STANLI_SIGNATURE_STEM})
    elseif(STANLI_SIGNATURE_STEM IN_LIST STANLI_SIGNATURE_SMOKE_MODELS)
      list(APPEND _stanli_sig_smoke_rest ${STANLI_SIGNATURE_STEM})
    else()
      list(APPEND _stanli_sig_full_rest ${STANLI_SIGNATURE_STEM})
    endif()
  endforeach()
  set(STANLI_SIGNATURE_SMOKE_SHARDS 2)
  list(LENGTH _stanli_sig_smoke_rest _sig_smoke_len)
  foreach(_shard RANGE 0 1)
    set(_chunk)
    math(EXPR _i "${_shard}")
    while(_i LESS _sig_smoke_len)
      list(GET _stanli_sig_smoke_rest ${_i} _stem)
      list(APPEND _chunk ${_stem})
      math(EXPR _i "${_i} + ${STANLI_SIGNATURE_SMOKE_SHARDS}")
    endwhile()
    stanli_add_signature_batch("signature_refs_smoke_${_shard}"
                               "signature_refs;signature_refs_smoke" 40
                               ${_chunk})
  endforeach()
  set(STANLI_SIGNATURE_FULL_SHARDS 16)
  list(LENGTH _stanli_sig_full_rest _sig_full_len)
  foreach(_shard RANGE 0 15)
    set(_chunk)
    math(EXPR _i "${_shard}")
    while(_i LESS _sig_full_len)
      list(GET _stanli_sig_full_rest ${_i} _stem)
      list(APPEND _chunk ${_stem})
      math(EXPR _i "${_i} + ${STANLI_SIGNATURE_FULL_SHARDS}")
    endwhile()
    stanli_add_signature_batch("signature_refs_batch_${_shard}"
                               "signature_refs;signature_refs_full_only" 45
                               ${_chunk})
  endforeach()
  add_test(NAME test_cmdstan_replay
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus cmdstan_replay
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_cmdstan_replay_fixture_passes
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus cmdstan_replay
                   --check $<TARGET_FILE:stanli_check>
                   --fixture-passes
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_dyn_cmdstan_parity
           COMMAND ${Python3_EXECUTABLE} tools/verify_refs.py --corpus dyn_e2e
                   --check $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set(_issue1010_mir "${CMAKE_CURRENT_BINARY_DIR}/issue1010_keep_multi_index.mir")
  add_custom_command(
    OUTPUT "${_issue1010_mir}"
    COMMAND ${Python3_EXECUTABLE} -c
            "import pathlib, subprocess, sys; r = subprocess.run(sys.argv[2:], check=True, stdout=subprocess.PIPE); pathlib.Path(sys.argv[1]).write_bytes(r.stdout)"
            "${_issue1010_mir}"
            $<TARGET_FILE:stanli_check> --emit-mir
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/regressions/issue1010_keep_multi_index.stan"
    DEPENDS stanli_check
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/regressions/issue1010_keep_multi_index.stan"
    VERBATIM)
  add_executable(test_dyn_issue1010_sweep tests/test_dyn_cmdstan_parity.cpp "${_issue1010_mir}")
  target_link_libraries(test_dyn_issue1010_sweep PRIVATE stanli_shared)
  add_test(NAME test_dyn_issue1010_sweep
           COMMAND test_dyn_issue1010_sweep "${_issue1010_mir}"
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/regressions/issue1010_keep_multi_index.json"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(TARGET stanli_run)
    add_test(NAME test_dyn_e2e_bindings
             COMMAND ${Python3_EXECUTABLE} tests/test_dyn_e2e_bindings.py
                     --stanli-check $<TARGET_FILE:stanli_check>
                     --stanli-run $<TARGET_FILE:stanli_run>
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_dyn_p3_e2e
           COMMAND ${Python3_EXECUTABLE} tests/test_dyn_p3_e2e.py
                   --stanli-check $<TARGET_FILE:stanli_check>
                   $<IF:$<BOOL:${STANLI_ENABLE_JIT}>,--require-jit,--no-jit>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_p4_recursion_e2e
           COMMAND ${Python3_EXECUTABLE} tests/test_p4_recursion_e2e.py
                   --stanli-check $<TARGET_FILE:stanli_check>
                   $<IF:$<BOOL:${STANLI_ENABLE_JIT}>,--require-jit,--no-jit>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_dyn_retirement
           COMMAND ${Python3_EXECUTABLE} tests/test_dyn_retirement.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_dyn_coverage
           COMMAND ${Python3_EXECUTABLE} tests/test_dyn_coverage.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # Friendly local entry points. These deliberately invoke CTest rather than
  # duplicating discovery in a shell script, so a developer runs exactly the
  # same per-file tests and labels as CI. STANLI_LIT_JOBS is a cache setting
  # for smaller machines; the repository default matches the j24 developer
  # workflow used for the native build.
  set(STANLI_LIT_JOBS "24" CACHE STRING
      "Parallel jobs used by the lit and lit-broken targets")
  add_custom_target(lit
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
            --parallel ${STANLI_LIT_JOBS} -L lit
    DEPENDS stanli_check
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    USES_TERMINAL
    COMMENT "Running source-level Stan lit tests")
  add_custom_target(lit-broken
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
            --parallel ${STANLI_LIT_JOBS} -L broken
    DEPENDS stanli_check
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    USES_TERMINAL
    COMMENT "Running known-broken Stan lit tests")
  # Every model in stanc3's test/integration/good against recorded CmdStan
  # answers (tests/stanc3_good/README.md), split into shards for ctest -j.
  # Each shard fails rather than skips when deps/stanc3-src is missing or
  # not at the pinned commit.
  set(STANLI_STANC3_GOOD_SHARDS 16)
  math(EXPR _stanc3_good_last "${STANLI_STANC3_GOOD_SHARDS} - 1")
  set(_stanc3_good_timeout_args "")
  set(_stanc3_good_timeout 900)
  if(STANLI_SANITIZE)
    set(_stanc3_good_timeout_args --timeout 600)
    set(_stanc3_good_timeout 1200)
  endif()
  foreach(_shard RANGE ${_stanc3_good_last})
    if(_shard LESS 10)
      set(_shard_name "0${_shard}")
    else()
      set(_shard_name "${_shard}")
    endif()
    add_test(NAME test_stanc3_good_${_shard_name}
             COMMAND ${Python3_EXECUTABLE} tools/check_stanc3_good.py
                     --build ${CMAKE_CURRENT_BINARY_DIR}
                     --shard ${_shard}/${STANLI_STANC3_GOOD_SHARDS}
                     --jobs 1 --batch
                     ${_stanc3_good_timeout_args}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    # Shards 07/08/09 carry the slow beta_neg_binomial_{cdf,lcdf,lccdf} models
    # (grad_F32 to 1e8 iterations), so they get higher COST to start at t=0.
    # PROCESSORS 1 matches --jobs 1 --batch (one persistent stanc3 worker per
    # shard) so ctest packs shards cleanly without oversubscribing cores.
    set(_stanc3_good_cost 50)
    if(_shard EQUAL 7 OR _shard EQUAL 8 OR _shard EQUAL 9)
      set(_stanc3_good_cost 110)
    endif()
    set_tests_properties(test_stanc3_good_${_shard_name} PROPERTIES
                         TIMEOUT ${_stanc3_good_timeout}
                         COST ${_stanc3_good_cost} PROCESSORS 1)
  endforeach()
  add_test(NAME test_stanc3_good_harness
           COMMAND ${Python3_EXECUTABLE} tests/test_stanc3_good.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  if(STANLI_ENABLE_JIT)
    set(STANLI_JIT_BITS_SHARDS 16)
    math(EXPR _jit_bits_last "${STANLI_JIT_BITS_SHARDS} - 1")
    foreach(_shard RANGE ${_jit_bits_last})
      add_test(NAME test_jit_bits_${_shard}
               COMMAND ${Python3_EXECUTABLE} tools/check_jit_bits.py
                       --check $<TARGET_FILE:stanli_check>
                       --shard ${_shard}/${STANLI_JIT_BITS_SHARDS}
                       --jobs 1 --batch
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(test_jit_bits_${_shard} PROPERTIES
                           PROCESSORS 1 TIMEOUT 900 COST 100
                           ENVIRONMENT "STANLI_VERIFY_IR=1")
    endforeach()
    # The matrix-argument densities again with every program on the JIT,
    # whose small programs the default policy may leave to the interpreter.
    foreach(_shard RANGE ${_stdlib_matrix_last})
      add_test(NAME test_stdlib_matrix_jit_${_shard}
               COMMAND $<TARGET_FILE:stanli_tests_math_full> --suite test_stdlib_matrix
                       --shard ${_shard}/${STANLI_STDLIB_MATRIX_SHARDS}
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
      set_tests_properties(test_stdlib_matrix_jit_${_shard} PROPERTIES
                           ENVIRONMENT "STANLI_JIT_FORCE=1")
    endforeach()
  endif()
  # The Stan functions of runtime/stdlib, whose portable MIR the build
  # embeds as it is (runtime/stdlib/gen), compiled by the stanli-compile
  # built beside the embedded object. The generated text is the same on
  # every platform, so the builds that have the CLI check it; Windows does
  # not run this.
  if(STANLI_EMBED_OBJECT AND NOT WIN32)
    get_filename_component(_stanli_embed_dir "${STANLI_EMBED_OBJECT}"
                           DIRECTORY)
    add_test(NAME test_stdlib_mir_generated
             COMMAND ${Python3_EXECUTABLE}
                     tools/stdlib_emit/gen_stdlib_mir.py --check
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_stdlib_mir_generated PROPERTIES ENVIRONMENT
      "STANLI_COMPILE=${_stanli_embed_dir}/stanli-compile")
  endif()
  add_test(NAME test_std_normal_lcdf_gen
           COMMAND ${Python3_EXECUTABLE} tests/test_std_normal_lcdf_gen.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_glm_stdlib_gen
           COMMAND ${Python3_EXECUTABLE} tests/test_glm_stdlib_gen.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME test_stan_source
           COMMAND ${Python3_EXECUTABLE} tests/test_stan_source.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # It picks the passes, so it needs the compiler executable.
  set(_stanli_compile
      "${CMAKE_CURRENT_SOURCE_DIR}/deps/stanc3/stanli-compile${CMAKE_EXECUTABLE_SUFFIX}")
  if(STANLI_EMBED_OBJECT)
    get_filename_component(_stanli_embed_dir "${STANLI_EMBED_OBJECT}" DIRECTORY)
    if(EXISTS "${_stanli_embed_dir}/stanli-compile")
      set(_stanli_compile "${_stanli_embed_dir}/stanli-compile")
    endif()
  endif()
  if(EXISTS "${_stanli_compile}")
    add_test(NAME test_compile_time_values
             COMMAND ${Python3_EXECUTABLE} tests/test_compile_time_values.py
                     $<TARGET_FILE:stanli_check> ${_stanli_compile}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_udf_recursion_stack
           COMMAND ${Python3_EXECUTABLE} tests/test_udf_recursion_stack.py
                   $<TARGET_FILE:stanli_check>
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # The corpus replay's per-point verdicts, over a stub stanli_check. The
  # oracle itself needs posteriordb and a real binary and so runs in CI
  # rather than here; what runs here is the classification it depends on,
  # which is what let a segfault at an unreferenced point go unreported.
  #
  # Not on Windows: the stub is a /bin/sh script that kills itself with
  # SIGSEGV, and what the test asserts is that a negative returncode is
  # read as a crash. Both halves are POSIX, and so is the corpus check
  # this defends, which only ever runs on Linux and macOS.
  if(NOT WIN32)
    add_test(NAME test_verify_refs
             COMMAND ${Python3_EXECUTABLE} tests/test_verify_refs.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    # One case checks cm_ddm's gradients against finite differences that
    # the real stanli_check computes in its MIR interpreter.
    set_tests_properties(test_verify_refs PROPERTIES ENVIRONMENT
      "STANLI_CHECK=$<TARGET_FILE:stanli_check>")
    add_test(NAME test_hp_reference
             COMMAND ${Python3_EXECUTABLE} tests/test_hp_reference.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME test_hp_oracle
             COMMAND ${Python3_EXECUTABLE} tests/test_hp_oracle.py
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  add_test(NAME test_verify_posteriors
           COMMAND ${Python3_EXECUTABLE} tests/test_verify_posteriors.py
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# Tests that set developer switches, to turn a pass off for a differential
# check, force an engine, or read a diagnostic. They carry the debug_switches
# label (ctest -L debug_switches). An OFF build ignores the switches, so a
# case that needs one skips itself there; a test with no case left to run
# (test_cross_path, the cross-path matrix, the --switches runs and the
# test_blas_chains_*_parallel_* runs) is not registered in an OFF build.
list(APPEND STANLI_DEBUG_SWITCH_TESTS
  test_execution_report test_sampler_parity test_lower
  test_structured_checks
  test_stanlir_fuse_glm
  test_solve_reuse test_cross_path test_write_array
  test_odevariadic test_algebra test_brmsmono
  test_wa_parallel_switches test_pass_dump_switches
  test_write_array_semantics
  callback_geometry
  test_run_rng test_eigen
  # Suites configured with STANLI_POISON_SCRATCH=1: must also run in the
  # debug_switches build where scratch poisoning is compiled in (non-ASan
  # Release builds with STANLI_DEBUG_SWITCHES=OFF compile it out).
  test_cf_matrix test_bounded_containers test_bounded_metamorphic
  test_solver_runtime test_ablate_pass
  test_stanlir_dyn test_stanlir_dyn_fuzzer test_stanlir_dyn_jit)
foreach(_stanli_switch_test IN LISTS STANLI_DEBUG_SWITCH_TESTS)
  if(TEST ${_stanli_switch_test})
    set_property(TEST ${_stanli_switch_test} APPEND PROPERTY
                 LABELS debug_switches)
  endif()
endforeach()

# Threaded and concurrent C++ tests run under ThreadSanitizer (ctest -L
# tsan_threaded -LE no_tsan). Keeping this list in CMake replaces hardcoded
# -R regex allowlists in CI so new threaded tests stay covered automatically.
set(STANLI_TSAN_THREADED_TESTS
  test_capi test_capi_algorithms test_pool test_multichain
  test_wa_parallel_0 test_wa_parallel_1 test_wa_parallel_2 test_wa_parallel_3
  test_wa_parallel_switches test_wa_parallel_abi
  test_bridgestan test_stanlir_background_jit test_stanli_jit
  test_row_kernel test_parfor_loops test_reduce_sum test_stanlir_fuse_glm
  test_stanlir_lower test_init_interp test_odevariadic
  test_glm test_densities test_walnuts
  test_jit_unload
  # Runs reduce_sum on 2 threads. It exists only with STANLI_EMBED_STANC,
  # which the CI sanitizer jobs do not set, so only a local sanitizer build
  # with the embedded stanc3 runs it.
  test_custom_vjp
  test_dyn_threaded)
foreach(_stanli_tsan_test IN LISTS STANLI_TSAN_THREADED_TESTS)
  if(TEST ${_stanli_tsan_test})
    set_property(TEST ${_stanli_tsan_test} APPEND PROPERTY
                 LABELS tsan_threaded)
  endif()
endforeach()

# Tests genuinely incompatible with ThreadSanitizer (Apple Accelerate BLAS
# fork/timing tests and wall-clock scaling checks).
set(STANLI_NO_TSAN_TESTS
  test_blas_determinism test_blas_determinism_parallel_blas
  test_blas_determinism_parallel_blas_plain
  test_blas_chains_gp test_blas_chains_product
  test_blas_chains_gp_parallel_free test_blas_chains_gp_parallel_filled
  test_blas_chains_product_parallel_free test_blas_chains_product_parallel_filled
  test_prep_scaling_models test_prep_scaling
  test_prep_data_calls test_prep_loop_body)
foreach(_stanli_no_tsan_test IN LISTS STANLI_NO_TSAN_TESTS)
  if(TEST ${_stanli_no_tsan_test})
    set_property(TEST ${_stanli_no_tsan_test} APPEND PROPERTY
                 LABELS no_tsan)
  endif()
endforeach()

# Focused StanLIR and runtime unit-test suite for the fast PR sanitizer gate
# (ctest -L san_pr): catches UAFs, signed overflow, and races before review
# without running the heavy Stan Math density-oracle shards or full corpus.
set(STANLI_SAN_PR_TESTS
  test_stanlir
  test_stanlir_passes_algebra test_stanlir_passes_inline
  test_stanlir_passes_dce test_stanlir_passes_sroa test_stanlir_passes_data
  test_stanlir_passes_loops test_stanlir_passes_stanc
  test_stanlir_stage test_stanlir_dyn test_stanlir_dyn_fuzzer test_stanlir_dyn_jit test_dyn_threaded test_stanlir_verify test_stanlir_udf_recursion
  test_stanlir_lower test_stanlir_fuse_glm test_stanlir_small_matrix test_stanlir_fuzzer
  test_stanlir_background_jit test_stanlir_reroll
  test_stanli_jit test_row_kernel test_parfor_loops test_reduce_sum
  test_wa_parallel_0 test_wa_parallel_1 test_wa_parallel_2 test_wa_parallel_3
  test_callback_runner_lifetime
  # These exist only with STANLI_EMBED_STANC (the _jit ones also need the
  # JIT). The CI sanitizer jobs do not set it, so only a local sanitizer
  # build with the embedded stanc3 runs them.
  test_complex
  test_custom_vjp test_custom_vjp_jit
  test_grad_annotation test_grad_annotation_jit
  test_vectorize_annotation test_vectorize_annotation_jit
  test_stdlib_custom_vjp test_stdlib_custom_vjp_jit
  test_stdlib_gp test_stdlib_gp_jit
  test_cf_matrix test_bounded_containers test_bounded_metamorphic
  test_solver_runtime
  test_novar_p3 test_quadrature test_quadrature_jit test_jit_unload
  test_lyapunov test_complex_linalg test_ablate_pass)
foreach(_stanli_san_pr_test IN LISTS STANLI_SAN_PR_TESTS)
  if(TEST ${_stanli_san_pr_test})
    set_property(TEST ${_stanli_san_pr_test} APPEND PROPERTY
                 LABELS san_pr)
    set_property(TEST ${_stanli_san_pr_test} APPEND PROPERTY
                 ENVIRONMENT "STANLI_VERIFY_IR=1")
  else()
    message(STATUS "STANLI_SAN_PR_TESTS: skipping ${_stanli_san_pr_test} (not configured in this build)")
  endif()
endforeach()

# Aggregate build targets matching the CTest sanitizer labels so CI builds
# exactly the binaries each label runs, respecting STANLI_ENABLE_JIT and
# STANLI_EMBED_STANC guards.
function(stanli_append_exe_target OUT_LIST NAME)
  get_property(_disp GLOBAL PROPERTY "STANLI_TEST_EXE_${NAME}")
  if(_disp AND TARGET ${_disp})
    set(_val "${_disp}")
  elseif(TARGET ${NAME})
    set(_val "${NAME}")
  else()
    return()
  endif()
  set(_cur "${${OUT_LIST}}")
  if(NOT _val IN_LIST _cur)
    list(APPEND _cur "${_val}")
    set(${OUT_LIST} "${_cur}" PARENT_SCOPE)
  endif()
endfunction()

set(_stanli_tsan_targets)
foreach(_stanli_target
        test_capi test_capi_algorithms test_pool test_multichain
        test_wa_parallel test_wa_parallel_abi test_bridgestan
        test_stanlir_background_jit test_stanli_jit test_row_kernel
        test_parfor_loops test_reduce_sum
        test_stanlir_fuse_glm test_stanlir_lower test_init_interp
        test_odevariadic test_glm test_densities test_walnuts
        test_jit_unload test_custom_vjp
        test_dyn_threaded)
  stanli_append_exe_target(_stanli_tsan_targets ${_stanli_target})
endforeach()
add_custom_target(stanli_tsan_tests DEPENDS ${_stanli_tsan_targets})

set(_stanli_debug_switch_targets)
foreach(_stanli_target IN LISTS STANLI_DEBUG_SWITCH_TESTS)
  stanli_append_exe_target(_stanli_debug_switch_targets ${_stanli_target})
endforeach()
stanli_append_exe_target(_stanli_debug_switch_targets test_wa_parallel)
foreach(_stanli_dbg_helper
        test_pass_dump test_jit_tier1 stanli_check stanli_run
        execution_manifest capi_rng_reference)
  stanli_append_exe_target(_stanli_debug_switch_targets ${_stanli_dbg_helper})
endforeach()
add_custom_target(stanli_debug_switch_tests DEPENDS ${_stanli_debug_switch_targets})

set(_stanli_san_pr_targets)
foreach(_stanli_target IN LISTS STANLI_SAN_PR_TESTS)
  stanli_append_exe_target(_stanli_san_pr_targets ${_stanli_target})
endforeach()
stanli_append_exe_target(_stanli_san_pr_targets test_wa_parallel)
add_custom_target(stanli_san_pr_tests DEPENDS ${_stanli_san_pr_targets})

foreach(_stanli_dyn_p1_test test_stanlir_dyn test_stanlir_dyn_fuzzer test_dyn_threaded)
  if(TEST ${_stanli_dyn_p1_test})
    set_property(TEST ${_stanli_dyn_p1_test} APPEND PROPERTY LABELS dyn_p1)
  endif()
endforeach()
if(TEST test_stanlir_dyn_jit)
  set_property(TEST test_stanlir_dyn_jit APPEND PROPERTY LABELS dyn_p2)
endif()


# ctest starts the tests with the highest COST first. Without timing data
# from an earlier run in the same build tree, which is the case in CI, all
# tests cost the same and ctest starts them in the order they are declared,
# so a test that takes minutes can start last and hold up the whole run.
# These tests take more than 30 s on a 4-core CI runner. The numbers are
# rough seconds from CI logs, and only their order matters. In a local
# build tree, ctest averages each measured time into this cost in
# Testing/Temporary/CTestCostData.txt, so repeated runs move toward the
# local times.
# The stanc3_good shards set their own cost where they are declared.
set(STANLI_LONG_TESTS
  test_blas_chains_product 400
  test_blas_determinism_parallel_blas 400
  test_blas_chains_product_parallel_free 300
  test_blas_chains_product_parallel_filled 300
  test_blas_chains_gp_parallel_free 150
  test_blas_chains_gp_parallel_filled 150
  test_blas_chains_gp 120
  test_novar_p2_matrix 50
  test_write_array 45
  test_stdlib_density_0 45
  test_stdlib_density_1 45
  test_stdlib_density_2 45
  test_stdlib_density_3 45
  test_stdlib_density_4 45
  test_stdlib_density_5 45
  test_stdlib_density_6 45
  test_stdlib_density_7 45
  test_cross_path 40
  test_lower 35
  test_cross_path_cm_ddm 35
  test_verify_refs 35
  test_wa_parallel_0 35
  test_wa_parallel_1 35
  test_wa_parallel_2 35
  test_wa_parallel_3 35
  test_mir_decode 30
  test_laplace 30
  test_density_signature_model_generation 30
  test_stdlib_matrix_0 60
  test_stdlib_matrix_1 60
  test_stdlib_matrix_2 60
  test_stdlib_matrix_3 60
  test_stdlib_matrix_4 60
  test_stdlib_matrix_5 60
  test_stdlib_matrix_6 60
  test_stdlib_matrix_7 60
  test_stanli_cli 60
  test_corpus_sampling 60
  test_cmdstan_replay 60
  test_cmdstan_replay_fixture_passes 30
  test_function_models 45
  test_stanlir 35
  test_novar_p3 35)
list(LENGTH STANLI_LONG_TESTS _stanli_long_count)
math(EXPR _stanli_long_last "${_stanli_long_count} - 1")
foreach(_index RANGE 0 ${_stanli_long_last} 2)
  math(EXPR _value "${_index} + 1")
  list(GET STANLI_LONG_TESTS ${_index} _test)
  list(GET STANLI_LONG_TESTS ${_value} _cost)
  if(TEST ${_test})
    set_tests_properties(${_test} PROPERTIES COST ${_cost})
  endif()
endforeach()
# veclift tests are declared in libs/veclift/CMakeLists.txt (subdirectory scope);
# set their COST via DIRECTORY when CMake supports it (3.28+).
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libs/veclift/CMakeLists.txt")
  get_directory_property(_stanli_vl_tests DIRECTORY libs/veclift TESTS)
  if("veclift_unit" IN_LIST _stanli_vl_tests)
    set_tests_properties(veclift_unit DIRECTORY libs/veclift PROPERTIES COST 80)
  endif()
  foreach(_vf 0 1 2 3)
    if("veclift_fuzz_${_vf}" IN_LIST _stanli_vl_tests)
      set_tests_properties(veclift_fuzz_${_vf} DIRECTORY libs/veclift PROPERTIES COST 45)
    endif()
  endforeach()
endif()
endif()  # NOT EMSCRIPTEN
