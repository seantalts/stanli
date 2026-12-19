// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.
// dlm_obs.cpp (the gaussian_dlm_obs_lpdf entry points and their cold
// all-var fallback) is here rather than with the filters in
// unity_dlm_obs.cpp: together they needed 3.3 GB to compile under GCC -g -O2.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "matrix_solve_left_bwd.cpp"  // NOLINT(bugprone-suspicious-include)
#include "matrix_solve_right.cpp"     // NOLINT(bugprone-suspicious-include)
#include "matrix_solve.cpp"           // NOLINT(bugprone-suspicious-include)
#include "matrix_solve_spd_tri.cpp"   // NOLINT(bugprone-suspicious-include)
#include "dlm_obs.cpp"                // NOLINT(bugprone-suspicious-include)
