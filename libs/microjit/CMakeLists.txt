# microjit: a small SSA JIT core (IR, optimizer, linear-scan register
# allocator, ARM64 and x86-64 backends, W^X executable memory, reference
# interpreter). No dependencies; C++17. Builds standalone
# (cmake -S libs/microjit -B build) or as a subdirectory.
cmake_minimum_required(VERSION 3.16)
project(microjit CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  enable_testing()
endif()

option(MICROJIT_TESTS "Build the microjit tests" ON)

add_library(microjit STATIC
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
target_include_directories(microjit PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# An Emscripten build runs microjit as WebAssembly, where it only emits
# modules (compile_wasm); linking threads there would make the memory
# shared.
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
  target_link_libraries(microjit PUBLIC Threads::Threads)
endif()
target_compile_features(microjit PUBLIC cxx_std_17)
set_target_properties(microjit PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Bit-exact IEEE 754: never contract a * b + c into an FMA (GCC contracts
# by default, Clang within expressions).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(microjit PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

if(MICROJIT_TESTS)
  foreach(t test_microjit fuzz_microjit bench_microjit)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE microjit)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${t} PRIVATE -Wall -Wextra -ffp-contract=off)
    endif()
  endforeach()
  # The WebAssembly backend runs its modules under Node (tests/wasm_node.hpp):
  # test_microjit and fuzz_microjit run every W = 2 case there too when
  # Node is found, and microjit_wasm_fuzz runs W = 2 programs only.
  find_program(MICROJIT_NODE NAMES node nodejs)
  if(MICROJIT_NODE)
    foreach(t test_microjit fuzz_microjit)
      target_compile_definitions(${t} PRIVATE
        MICROJIT_NODE_DEFAULT="${MICROJIT_NODE}"
        MICROJIT_WASM_RUNNER="${CMAKE_CURRENT_SOURCE_DIR}/tests/wasm_run.cjs")
    endforeach()
  else()
    message(STATUS "microjit: node not found; the WebAssembly tests do not run")
  endif()
  add_test(NAME microjit_unit COMMAND test_microjit)
  add_test(NAME microjit_fuzz COMMAND fuzz_microjit --count 5000)
  add_test(NAME microjit_bench_smoke COMMAND bench_microjit --quick)
  set_tests_properties(microjit_unit microjit_fuzz microjit_bench_smoke
                       PROPERTIES LABELS microjit TIMEOUT 600)
  if(MICROJIT_NODE)
    add_test(NAME microjit_wasm_fuzz
             COMMAND fuzz_microjit --count 6000 --lanes 2 --seed 100001)
    set_tests_properties(microjit_wasm_fuzz PROPERTIES LABELS microjit
                         TIMEOUT 600)
  endif()
endif()
