// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "mir_interp.cpp"           // NOLINT(bugprone-suspicious-include)
#include "lower_direct.cpp"         // NOLINT(bugprone-suspicious-include)
#include "mir_reader.cpp"           // NOLINT(bugprone-suspicious-include)
#include "mir_vectorize.cpp"        // NOLINT(bugprone-suspicious-include)
#include "mir_decode.cpp"           // NOLINT(bugprone-suspicious-include)
#include "portable_mir_reader.cpp"  // NOLINT(bugprone-suspicious-include)
#include "init_interp.cpp"          // NOLINT(bugprone-suspicious-include)
#include "lower.cpp"                // NOLINT(bugprone-suspicious-include)
