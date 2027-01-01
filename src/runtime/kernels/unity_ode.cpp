// One translation unit for the ODE/DAE solver kernels.
// Split from quadrature so Boost.Odeint + SUNDIALS and Boost.Math quadrature
// compile in separate translation units with lower peak RSS.
// CMake compiles this file instead of the sources below.
//
// Sources in one bundle must not define the same name in an anonymous
// namespace. A source with a namespace-scope using-directive goes last.

#include <stanli/eigen_instances.hpp>  // first: see the header

#include "ode.cpp"          // NOLINT(bugprone-suspicious-include)
#include "dae.cpp"          // NOLINT(bugprone-suspicious-include)
#include "ode_adjoint.cpp"  // NOLINT(bugprone-suspicious-include)
