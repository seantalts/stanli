// Observation collapse (fast mode) on StanLIR: the graph pass of
// stanli/collapse.hpp, run on one function of a Module before reverse AD.
//
// Many likelihood terms evaluate the same expression for many observations.
// With the data in hand, this pass finds the terms whose observations repeat
// and replaces each with an equivalent that does less work. It considers
// three kinds of term in the function's top-level region:
//
//   - a vector density CallKernel whose summed result only a TargetAdd reads;
//   - a family of scalar density CallKernels of one opcode and variant, each
//     read only by its own TargetAdd (what an unrolled loop leaves);
//   - a For loop with constant bounds whose body adds densities to the
//     target, evaluated trip by trip at preparation time.
//
// Each term is rewritten with the same three evaluators as the graph pass:
// "linear" (OP_LINEAR_GAUSSIAN_LPDF, a quadratic form in the values that its
// locations are affine in), "groups" (OP_NORMAL_GROUPED_LPDF or
// OP_FAMILY_GROUPED_LPDF from per-group sufficient statistics), or "rows"
// (the density's elementwise form over the distinct rows, weighted by their
// counts). The kernels are those of collapse_kernels.cpp. Repeated scalar
// target terms are merged into one term times its count.
//
// Two elements count as equal only if they are the same expression over the
// same parameter elements and bitwise-equal data. The log density and its
// gradient change only by rounding. Out-of-support data, a loop whose body
// may throw, print or reject, and index checks that some trip could fail
// all leave a term alone. STANLI_NO_COLLAPSE=1 disables the pass.
#ifndef STANLI_STANLIR_COLLAPSE_HPP
#define STANLI_STANLIR_COLLAPSE_HPP

#include <stanli/collapse.hpp>
#include <stanli/stanlir.hpp>

#include <cstdint>

namespace stanli {
namespace ir {

struct CollapseOptions {
  // The frame data that OpKind::Arg operands read at bind time. Null means
  // Module::data_pool.
  const double* data = nullptr;
  int64_t data_len = 0;
  // Ignore STANLI_NO_COLLAPSE=1 (for unit tests). The graph pass registers
  // the collapse kernels, and the switch turns it off too, so a process
  // whose kernels are not yet registered still collapses nothing.
  bool ignore_env = false;
  // Run run_cleanup_passes after a rewrite.
  bool run_cleanup = true;
};

// Read-only: what pass_collapse would do to function `fn_idx`, term by term.
// CollapseTerm::op is the index in Module::ops of the term's first op.
CollapseReport analyze_collapse(const Module& m, uint32_t fn_idx,
                                const CollapseOptions& opt = {});

// In place, on a function without a reverse sweep (call it before
// build_reverse_ad). Registers the collapse kernels on first use.
CollapseStats pass_collapse(Module& m, uint32_t fn_idx,
                            const CollapseOptions& opt = {},
                            CollapseReport* report = nullptr);

}  // namespace ir
}  // namespace stanli

#endif
