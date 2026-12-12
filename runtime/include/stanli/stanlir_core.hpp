// Lowering from High/PostAD StanLIR to the minimal StanLIR-Core backend
// dialect executed by both the interpreter and the Cranelift JIT.
#ifndef STANLI_STANLIR_CORE_HPP
#define STANLI_STANLIR_CORE_HPP

#include <stanli/stanlir.hpp>

#include <vector>

namespace stanli {
namespace ir {

// True when `op` must stay anchored in place (cannot be dropped, reordered
// across effects/barriers, or speculatively hoisted/sunk): side effects,
// potential throws, or unread ops kept to preserve Stan's AD/NaN semantics.
inline bool op_is_pinned(const Op& op) {
  return (op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0;
}

// What CustomVjp `op` computes without a reverse sweep: one new Copy of each
// primal result (inputs aux, aux + 1, ...) into the matching output. The
// ops are returned for the caller to place where `op` was.
std::vector<OpId> custom_vjp_forward(Module& m, const Op& op);

// Replaces each CustomVjp in the regions under `root`, nested ones
// included, with custom_vjp_forward's copies, dropping its pullback.
void strip_custom_vjps(Module& m, RegionId root);

// Lowers every function in `m` to IrStage::Core:
//  - Replaces each CustomVjp with copies of its primal results
//    (strip_custom_vjps); a function that a reverse sweep differentiates
//    has none left by then.
//  - Rewrites OpKind::Copy -> OpKind::Reshape.
//  - Rewrites OpKind::Reduce -> OpKind::CallKernel (Forward) invoking the
//    single-source C++ reduce_row_value kernel.
//  - Rewrites OpKind::AdjAccum(AdjMode::ReduceRule) -> OpKind::CallKernel
//    (BackwardRead) invoking the single-source C++ reduce_row_pullback kernel.
// Runs assert_module_valid(m, IrStage::Core, "lower_to_core") on exit.
void lower_to_core(Module& m);

}  // namespace ir
}  // namespace stanli

#endif
