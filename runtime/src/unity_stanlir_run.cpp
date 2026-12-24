// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include "block_spans.cpp"           // NOLINT(bugprone-suspicious-include)
#include "stanlir_sparse_mv.cpp"     // NOLINT(bugprone-suspicious-include)
#include "stanlir_unique_row.cpp"    // NOLINT(bugprone-suspicious-include)
#include "stdlib_mir.cpp"            // NOLINT(bugprone-suspicious-include)
#include "../kernels/row_panel.cpp"  // NOLINT(bugprone-suspicious-include)
#include "stanlir_loop_tables.cpp"   // NOLINT(bugprone-suspicious-include)
