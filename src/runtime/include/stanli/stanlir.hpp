// StanLIR: a structured, region-based IR for one model function, and its
// compile-time reverse-mode AD.
//
// A Module holds every function of a model in one value space. A value is an
// SSA name with a static Type; it lives in a slot of IrFrame::vals (integers
// and booleans are stored exactly, as doubles). Control flow is structured:
// For, While and If own regions, a region ends with Yield, and loop-carried
// values are region arguments. build_reverse_ad turns one function into a
// Fwd function (the same program plus explicit tape pushes) and a Bwd
// function (explicit tape pops and adjoint updates). The interpreter here and
// the native code generator (stanli_jit.h) both run exactly that post-AD IR.
//
// Indices in the IR are 0-based; the front end subtracts Stan's 1. Matrices
// are column-major (Type::layout 0), as in Stan and Eigen.
#ifndef STANLI_STANLIR_HPP
#define STANLI_STANLIR_HPP

#include <stanli/optable.hpp>
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_frame.hpp>
#include <stanli/stanlir_interp.hpp>
#include <stanli/stanlir_kernels.hpp>
#include <stanli/stanlir_module.hpp>
#include <stanli/stanlir_types.hpp>

#endif
