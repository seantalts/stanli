// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include "stanlir_lower_mir.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_lower_dyn.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_lower_hof.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_lower_udf.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_block_plan.cpp"     // NOLINT(bugprone-suspicious-include)
#include "stanlir_stdlib_inline.cpp"  // NOLINT(bugprone-suspicious-include)
#include "stanlir_small_matrix.cpp"   // NOLINT(bugprone-suspicious-include)
#include "stanlir_pipeline.cpp"       // NOLINT(bugprone-suspicious-include)
#include "stanlir_fuse_glm.cpp"       // NOLINT(bugprone-suspicious-include)
