# veclift: a small SSA JIT core (IR, optimizer, linear-scan register
# allocator, ARM64, x86-64 and WebAssembly backends, W^X executable memory,
# reference interpreter). C++17 with no dependencies.
#
# Use it as a top-level project, through add_subdirectory() or
# FetchContent, or installed through find_package(veclift). Every route
# gives the target veclift::veclift.
cmake_minimum_required(VERSION 3.16)
project(veclift VERSION 0.1.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(VECLIFT_TOP_LEVEL ON)
else()
  set(VECLIFT_TOP_LEVEL OFF)
endif()

if(VECLIFT_TOP_LEVEL)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
  endif()
endif()

# The tests, benchmark, example and install rules are on by default only
# when veclift is the top-level project, so a parent project gets the
# library alone unless it asks for more.
option(VECLIFT_BUILD_TESTS "Build the veclift tests" ${VECLIFT_TOP_LEVEL})
option(VECLIFT_BUILD_BENCHMARKS "Build the veclift compile-time benchmark"
       ${VECLIFT_TOP_LEVEL})
option(VECLIFT_BUILD_EXAMPLES "Build the veclift examples" ${VECLIFT_TOP_LEVEL})
option(VECLIFT_INSTALL "Generate the veclift install rules" ${VECLIFT_TOP_LEVEL})
set(_veclift_blas_default OFF)
if(VECLIFT_TOP_LEVEL AND NOT EMSCRIPTEN)
  set(_veclift_blas_default ON)
endif()
option(VECLIFT_BUILD_BLAS
       "Build the optional veclift_blas library (veclift::blas)"
       ${_veclift_blas_default})

add_library(veclift STATIC
  src/ir.cpp
  src/interp.cpp
  src/target.cpp
  src/opt.cpp
  src/regalloc.cpp
  src/codegen.cpp
  src/emit_a64.cpp
  src/emit_x64.cpp
  src/emit_wasm.cpp
  src/exec.cpp)
add_library(veclift::veclift ALIAS veclift)
# The install rules add the installed include directory (INCLUDES
# DESTINATION below).
target_include_directories(veclift PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# An Emscripten build runs veclift as WebAssembly, where it only emits
# modules (compile_wasm); linking threads there would make the memory
# shared.
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
  target_link_libraries(veclift PUBLIC Threads::Threads)
endif()
target_compile_features(veclift PUBLIC cxx_std_17)
set_target_properties(veclift PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Bit-exact IEEE 754: never contract a * b + c into an FMA (GCC contracts
# by default, Clang within expressions). MSVC contracts only under
# /fp:contract or /fp:fast.
function(veclift_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -ffp-contract=off)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /W4 /fp:precise)
  endif()
endfunction()
veclift_warnings(veclift)

if(VECLIFT_BUILD_BLAS)
  add_library(veclift_blas STATIC
    src/blas.cpp
    src/small_linalg.cpp)
  add_library(veclift::blas ALIAS veclift_blas)
  set_target_properties(veclift_blas PROPERTIES
    EXPORT_NAME blas
    POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(veclift_blas PUBLIC veclift)
  veclift_warnings(veclift_blas)
endif()

if(VECLIFT_BUILD_TESTS OR VECLIFT_BUILD_BENCHMARKS OR VECLIFT_BUILD_EXAMPLES)
  enable_testing()
endif()

# Whether this build's host runs the code that veclift emits: install()
# in src/exec.cpp maps executable memory on macOS and Linux on ARM64 or
# x86-64, and on Windows x86-64. Cross builds run nothing natively.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _veclift_cpu)
set(VECLIFT_HOST_JIT OFF)
if(NOT EMSCRIPTEN AND NOT CMAKE_CROSSCOMPILING)
  if((APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND
     _veclift_cpu MATCHES "^(x86_64|amd64|aarch64|arm64)$")
    set(VECLIFT_HOST_JIT ON)
  elseif(WIN32 AND _veclift_cpu MATCHES "^(x86_64|amd64)$")
    set(VECLIFT_HOST_JIT ON)
  endif()
endif()

if(VECLIFT_BUILD_TESTS)
  # Each test mode is AUTO (on where this host and toolchain support it),
  # ON (required: configure fails where it cannot run) or OFF. A mode that
  # is on and then runs nothing fails the test, so a missing Node or a
  # host that runs no target never passes silently.
  #
  # Native: test_veclift and fuzz_veclift run each case natively through
  # an assembly trampoline that checks the calling convention
  # (tests/abi_call.hpp). It is GCC/Clang inline assembly, so MSVC builds
  # test the interpreter and optimizer only.
  set(VECLIFT_TEST_NATIVE AUTO CACHE STRING
      "Run the veclift tests' native code: AUTO, ON or OFF")
  set_property(CACHE VECLIFT_TEST_NATIVE PROPERTY STRINGS AUTO ON OFF)
  set(_veclift_native_ok OFF)
  if(VECLIFT_HOST_JIT AND NOT MSVC)
    set(_veclift_native_ok ON)
  endif()
  if(VECLIFT_TEST_NATIVE STREQUAL "AUTO")
    set(_veclift_native ${_veclift_native_ok})
  elseif(VECLIFT_TEST_NATIVE)
    if(NOT _veclift_native_ok)
      message(FATAL_ERROR "VECLIFT_TEST_NATIVE=ON, but this host or "
        "compiler cannot run the tests' native code (it needs GCC or Clang "
        "on macOS or Linux on ARM64 or x86-64, or Windows x86-64)")
    endif()
    set(_veclift_native ON)
  else()
    set(_veclift_native OFF)
  endif()
  if(NOT _veclift_native)
    message(STATUS "veclift: the tests run no native code "
                   "(VECLIFT_TEST_NATIVE=${VECLIFT_TEST_NATIVE})")
  endif()

  # WebAssembly: the W = 2 cases also run as WebAssembly modules under Node
  # (tests/wasm_node.hpp), and veclift_wasm_fuzz runs W = 2 programs only.
  set(VECLIFT_TEST_WASM AUTO CACHE STRING
      "Run the veclift tests' WebAssembly modules under Node: AUTO, ON or OFF")
  set_property(CACHE VECLIFT_TEST_WASM PROPERTY STRINGS AUTO ON OFF)
  set(_veclift_wasm OFF)
  if(VECLIFT_TEST_WASM)  # AUTO and ON
    find_program(VECLIFT_NODE NAMES node nodejs)
    if(VECLIFT_NODE)
      set(_veclift_wasm ON)
    elseif(VECLIFT_TEST_WASM STREQUAL "AUTO")
      message(STATUS "veclift: node not found; the tests run no "
                     "WebAssembly (set VECLIFT_NODE or VECLIFT_TEST_WASM=OFF)")
    else()
      message(FATAL_ERROR "VECLIFT_TEST_WASM=ON, but node was not found "
                          "(set VECLIFT_NODE to its path)")
    endif()
  endif()

  foreach(t test_veclift fuzz_veclift)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE veclift)
    veclift_warnings(${t})
    if(_veclift_native)
      target_compile_definitions(${t} PRIVATE VECLIFT_TEST_NATIVE=1)
    endif()
    if(_veclift_wasm)
      target_compile_definitions(${t} PRIVATE
        VECLIFT_TEST_WASM=1
        VECLIFT_NODE_DEFAULT="${VECLIFT_NODE}"
        VECLIFT_WASM_RUNNER="${CMAKE_CURRENT_SOURCE_DIR}/tests/wasm_run.cjs")
    endif()
  endforeach()
  add_executable(test_veclift_layer2 tests/test_layer2.cpp)
  veclift_warnings(test_veclift_layer2)
  if(VECLIFT_BUILD_BLAS)
    target_link_libraries(test_veclift_layer2 PRIVATE veclift_blas)
    target_compile_definitions(test_veclift_layer2 PRIVATE VECLIFT_TEST_BLAS=1)
  else()
    target_link_libraries(test_veclift_layer2 PRIVATE veclift)
  endif()
  if(_veclift_native)
    target_compile_definitions(test_veclift_layer2 PRIVATE VECLIFT_TEST_NATIVE=1)
  endif()
  add_test(NAME veclift_unit COMMAND test_veclift)
  add_test(NAME veclift_layer2 COMMAND test_veclift_layer2)
  set(_veclift_fuzz_tests)
  foreach(_shard RANGE 0 3)
    math(EXPR _seed "1 + ${_shard} * 1250")
    set(_name "veclift_fuzz_${_shard}")
    add_test(NAME ${_name}
             COMMAND fuzz_veclift --count 1250 --seed ${_seed})
    list(APPEND _veclift_fuzz_tests ${_name})
  endforeach()
  set_tests_properties(veclift_unit veclift_layer2 ${_veclift_fuzz_tests}
                       PROPERTIES LABELS veclift TIMEOUT 600)
  if(_veclift_wasm)
    add_test(NAME veclift_wasm_fuzz
             COMMAND fuzz_veclift --count 6000 --lanes 2 --seed 100001)
    set_tests_properties(veclift_wasm_fuzz PROPERTIES LABELS veclift
                         TIMEOUT 600)
  endif()
endif()

if(VECLIFT_BUILD_BENCHMARKS)
  add_executable(bench_veclift tests/bench_veclift.cpp)
  target_link_libraries(bench_veclift PRIVATE veclift)
  veclift_warnings(bench_veclift)
  add_test(NAME veclift_bench_smoke COMMAND bench_veclift --quick)
  set_tests_properties(veclift_bench_smoke PROPERTIES LABELS veclift
                       TIMEOUT 600)
endif()

if(VECLIFT_BUILD_EXAMPLES)
  add_executable(veclift_dot examples/dot.cpp)
  target_link_libraries(veclift_dot PRIVATE veclift::veclift)
  veclift_warnings(veclift_dot)
  if(EMSCRIPTEN)  # the example's JavaScript passes the table to the module
    target_link_options(veclift_dot PRIVATE
                        "SHELL:-s EXPORTED_RUNTIME_METHODS=wasmTable")
  endif()
  # The example runs its code: natively where this host can, else as
  # WebAssembly in an Emscripten build. Elsewhere it is built but not run.
  if(VECLIFT_HOST_JIT OR EMSCRIPTEN)
    add_test(NAME veclift_example COMMAND veclift_dot)
    set_tests_properties(veclift_example PROPERTIES LABELS veclift TIMEOUT 60)
  else()
    message(STATUS "veclift: this host runs no native code; "
                   "veclift_example is built but not run")
  endif()
endif()

if(VECLIFT_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(VECLIFT_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/veclift")
  set(_veclift_install_targets veclift)
  if(VECLIFT_BUILD_BLAS)
    list(APPEND _veclift_install_targets veclift_blas)
  endif()
  install(TARGETS ${_veclift_install_targets} EXPORT vecliftTargets
          ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
          LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
          INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(DIRECTORY include/veclift
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(EXPORT vecliftTargets NAMESPACE veclift::
          DESTINATION "${VECLIFT_CMAKE_DIR}")
  configure_package_config_file(cmake/vecliftConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/vecliftConfig.cmake"
    INSTALL_DESTINATION "${VECLIFT_CMAKE_DIR}")
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/vecliftConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vecliftConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/vecliftConfigVersion.cmake"
          DESTINATION "${VECLIFT_CMAKE_DIR}")
endif()
