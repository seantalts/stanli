// Standalone unity wrapper for library_qr.cpp, split from
// unity_library_matrix_exp.cpp to keep peak GCC -g -O2 RSS under 1.85 GiB
// while sharing eigen_instances.hpp.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "library_qr.cpp"  // NOLINT(bugprone-suspicious-include)
