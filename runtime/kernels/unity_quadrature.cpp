// One translation unit for the 1D quadrature kernels.
// Split from unity_ode.cpp so Boost.Math quadrature compiles without
// Boost.Odeint, SUNDIALS, or Eigen dense declarations.
// CMake compiles this file instead of the sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include "quadrature_vector.cpp"  // NOLINT(bugprone-suspicious-include)
#include "quadrature.cpp"         // NOLINT(bugprone-suspicious-include)
