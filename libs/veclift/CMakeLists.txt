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

if(VECLIFT_BUILD_TESTS OR VECLIFT_BUILD_BENCHMARKS OR VECLIFT_BUILD_EXAMPLES)
  enable_testing()
endif()

if(VECLIFT_BUILD_TESTS)
  foreach(t test_veclift fuzz_veclift)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE veclift)
    veclift_warnings(${t})
  endforeach()
  # The WebAssembly backend runs its modules under Node (tests/wasm_node.hpp):
  # test_veclift and fuzz_veclift run every W = 2 case there too when
  # Node is found, and veclift_wasm_fuzz runs W = 2 programs only.
  find_program(VECLIFT_NODE NAMES node nodejs)
  if(VECLIFT_NODE)
    foreach(t test_veclift fuzz_veclift)
      target_compile_definitions(${t} PRIVATE
        VECLIFT_NODE_DEFAULT="${VECLIFT_NODE}"
        VECLIFT_WASM_RUNNER="${CMAKE_CURRENT_SOURCE_DIR}/tests/wasm_run.cjs")
    endforeach()
  else()
    message(STATUS "veclift: node not found; the WebAssembly tests do not run")
  endif()
  add_test(NAME veclift_unit COMMAND test_veclift)
  add_test(NAME veclift_fuzz COMMAND fuzz_veclift --count 5000)
  set_tests_properties(veclift_unit veclift_fuzz
                       PROPERTIES LABELS veclift TIMEOUT 600)
  if(VECLIFT_NODE)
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
  add_test(NAME veclift_example COMMAND veclift_dot)
  # 77: the host cannot run native code (the example says so).
  set_tests_properties(veclift_example PROPERTIES LABELS veclift TIMEOUT 60
                       SKIP_RETURN_CODE 77)
endif()

if(VECLIFT_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(VECLIFT_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/veclift")
  install(TARGETS veclift EXPORT vecliftTargets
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
