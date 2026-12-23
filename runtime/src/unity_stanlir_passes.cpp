// One translation unit for the StanLIR pass sources. They share most of
// their headers and many template instantiations, so compiling them together
// parses those headers and generates that code once, which cuts the serial
// build time of the CRAN package (GCC -g -O2). CMake compiles this file
// instead of the sources below. Compiled apart, the five took 28% longer in
// total on Mac Clang -O3 and on GCC -g -O2; their largest translation unit
// needed 40% less memory than this one.
//
// The five were one file, stanlir_passes.cpp, and each still opens with its
// `using namespace pass_detail;`; stanlir_pass_sroa.cpp, added later, names
// what it uses from pass_detail one by one. No two of the six define the
// same name in an anonymous namespace, and none calls a function of another
// that the shared header stanlir_passes_internal.hpp does not declare.

#include "stanlir_passes.cpp"        // NOLINT(bugprone-suspicious-include)
#include "stanlir_pass_algebra.cpp"  // NOLINT(bugprone-suspicious-include)
#include "stanlir_pass_dce.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_pass_data.cpp"     // NOLINT(bugprone-suspicious-include)
#include "stanlir_pass_loops.cpp"    // NOLINT(bugprone-suspicious-include)
#include "stanlir_pass_sroa.cpp"     // NOLINT(bugprone-suspicious-include)
#include "stanlir_row_panel.cpp"     // NOLINT(bugprone-suspicious-include)
