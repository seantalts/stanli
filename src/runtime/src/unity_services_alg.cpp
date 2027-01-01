// One translation unit for the algorithm and pathfinder service sources.
// Split from unity_services.cpp to keep peak GCC -g -O2 RSS under 1.85 GiB.
// CMake compiles this file instead of the sources below.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "algorithms.cpp"          // NOLINT(bugprone-suspicious-include)
#include "pathfinder_service.cpp"  // NOLINT(bugprone-suspicious-include)
