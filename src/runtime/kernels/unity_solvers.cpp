// One translation unit for several runtime sources. They share most of their
// headers and many template instantiations, so compiling them together parses
// those headers and generates that code once, which cuts the serial build time
// of the CRAN package (GCC -g -O2). CMake compiles this file instead of the
// sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "ode.cpp"                // NOLINT(bugprone-suspicious-include)
#include "dae.cpp"                // NOLINT(bugprone-suspicious-include)
#include "ode_adjoint.cpp"        // NOLINT(bugprone-suspicious-include)
#include "quadrature_vector.cpp"  // NOLINT(bugprone-suspicious-include)
#include "quadrature.cpp"         // NOLINT(bugprone-suspicious-include)
