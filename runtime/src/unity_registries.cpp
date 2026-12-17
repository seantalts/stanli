// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include "rng_draw.cpp"              // NOLINT(bugprone-suspicious-include)
#include "builtin_registry.cpp"      // NOLINT(bugprone-suspicious-include)
#include "density_registry.cpp"      // NOLINT(bugprone-suspicious-include)
#include "function_registry.cpp"     // NOLINT(bugprone-suspicious-include)
#include "kernel_registry.cpp"       // NOLINT(bugprone-suspicious-include)
#include "execution_report.cpp"      // NOLINT(bugprone-suspicious-include)
#include "stanlir_model_runner.cpp"  // NOLINT(bugprone-suspicious-include)
