# A project that uses veclift the way a downstream project would, to test
# the three ways in: VECLIFT_CONSUME=package (find_package from an
# install), subdirectory (add_subdirectory of this checkout) or fetch
# (FetchContent from the git repository VECLIFT_GIT at VECLIFT_GIT_TAG).
# It builds examples/dot.cpp against veclift::veclift and runs it.
cmake_minimum_required(VERSION 3.16)
project(veclift_consumer CXX)

set(VECLIFT_CONSUME package CACHE STRING "package, subdirectory or fetch")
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

# As a subproject, veclift builds the library alone.
foreach(t veclift_blas test_veclift fuzz_veclift bench_veclift veclift_dot)
  if(TARGET ${t})
    message(FATAL_ERROR "veclift built ${t} as a subproject")
  endif()
endforeach()

enable_testing()
add_executable(consumer_dot "${VECLIFT_CHECKOUT}/examples/dot.cpp")
target_link_libraries(consumer_dot PRIVATE veclift::veclift)
add_test(NAME consumer_dot COMMAND consumer_dot)
