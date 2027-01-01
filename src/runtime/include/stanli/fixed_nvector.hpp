#pragma once
// N_Vector operations for a solver whose vectors all have one length, known
// when the solver is created (runtime/kernels/fixed_nvector.cpp).
#include <sundials/sundials_nvector.h>

namespace stanli {

// Replaces the elementwise and fused operations of the serial vector `v`
// (and of every vector cloned from it afterwards) with plain loops over its
// length, a compile-time constant for short vectors, and enables the serial
// vector's other fused operations. One call then does what the serial
// vector's dispatch on special cases and the generic loops over vector
// arrays did in several. Returns false when `v` is not a serial vector.
bool use_fixed_length_ops(N_Vector v);

}  // namespace stanli
