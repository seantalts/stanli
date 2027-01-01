// Standalone unity wrapper for library_fns.cpp, split from unity_algebra.cpp
// to keep peak GCC -g -O2 RSS under 1.85 GiB while sharing eigen_instances.hpp.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "library_fns.cpp"  // NOLINT(bugprone-suspicious-include)
