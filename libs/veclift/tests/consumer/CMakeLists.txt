# A project that uses veclift the way a downstream project would, to test
# the three ways in: VECLIFT_CONSUME=package (find_package from an
# install), subdirectory (add_subdirectory of this checkout) or fetch
# (FetchContent from the git repository VECLIFT_GIT at VECLIFT_GIT_TAG).
# It builds examples/dot.cpp against veclift::veclift and runs it.
cmake_minimum_required(VERSION 3.16)
project(veclift_consumer CXX)

set(VECLIFT_CONSUME package CACHE STRING "package, subdirectory or fetch")
option(VECLIFT_EXPECT_BLAS "Expect and test veclift::blas" OFF)
get_filename_component(VECLIFT_CHECKOUT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(VECLIFT_CONSUME STREQUAL "package")
  find_package(veclift 0.1 REQUIRED)
elseif(VECLIFT_CONSUME STREQUAL "subdirectory")
  add_subdirectory("${VECLIFT_CHECKOUT}" veclift)
elseif(VECLIFT_CONSUME STREQUAL "fetch")
  set(VECLIFT_GIT "${VECLIFT_CHECKOUT}" CACHE STRING "veclift git repository")
  set(VECLIFT_GIT_TAG HEAD CACHE STRING "commit, branch or tag")
  include(FetchContent)
  FetchContent_Declare(veclift GIT_REPOSITORY "${VECLIFT_GIT}"
                               GIT_TAG "${VECLIFT_GIT_TAG}")
  FetchContent_MakeAvailable(veclift)
else()
  message(FATAL_ERROR "VECLIFT_CONSUME must be package, subdirectory or fetch")
endif()

# As a subproject, veclift builds the core library alone unless optional
# targets such as VECLIFT_BUILD_BLAS are requested explicitly.
foreach(t test_veclift fuzz_veclift bench_veclift veclift_dot)
  if(TARGET ${t})
    message(FATAL_ERROR "veclift built ${t} as a subproject")
  endif()
endforeach()
if(VECLIFT_EXPECT_BLAS)
  if(NOT TARGET veclift::blas)
    message(FATAL_ERROR "expected target veclift::blas was not provided")
  endif()
else()
  if(TARGET veclift::blas)
    message(FATAL_ERROR "veclift provided veclift::blas unexpectedly")
  endif()
endif()

enable_testing()
add_executable(consumer_dot "${VECLIFT_CHECKOUT}/examples/dot.cpp")
target_link_libraries(consumer_dot PRIVATE veclift::veclift)
add_test(NAME consumer_dot COMMAND consumer_dot)

if(VECLIFT_EXPECT_BLAS)
  add_executable(consumer_blas "${CMAKE_CURRENT_SOURCE_DIR}/consumer_blas.cpp")
  target_link_libraries(consumer_blas PRIVATE veclift::blas)
  add_test(NAME consumer_blas COMMAND consumer_blas)
endif()
