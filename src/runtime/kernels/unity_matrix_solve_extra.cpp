// One translation unit for right, SPD, and triangular matrix solves.
// Split from unity_matrix_solve.cpp to keep peak GCC -g -O2 RSS under 1.85 GiB.
// CMake compiles this file instead of the sources below.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "matrix_solve_right.cpp"    // NOLINT(bugprone-suspicious-include)
#include "matrix_solve_spd_tri.cpp"  // NOLINT(bugprone-suspicious-include)
