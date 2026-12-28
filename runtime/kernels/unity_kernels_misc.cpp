// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "scalar_binary.cpp"        // NOLINT(bugprone-suspicious-include)
#include "complex_scalar.cpp"       // NOLINT(bugprone-suspicious-include)
#include "eltwise_expr.cpp"         // NOLINT(bugprone-suspicious-include)
#include "message.cpp"              // NOLINT(bugprone-suspicious-include)
#include "hmm_marginal.cpp"         // NOLINT(bugprone-suspicious-include)
#include "mixture.cpp"              // NOLINT(bugprone-suspicious-include)
#include "scalar_unary_ad.cpp"      // NOLINT(bugprone-suspicious-include)
#include "sparse_data_product.cpp"  // NOLINT(bugprone-suspicious-include)
#include "rng.cpp"                  // NOLINT(bugprone-suspicious-include)
