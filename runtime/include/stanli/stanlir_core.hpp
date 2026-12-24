// Lowering from High/PostAD StanLIR to the minimal StanLIR-Core backend
// dialect executed by both the interpreter and the JIT.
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

// Out-of-line scalar evaluators (defined in stanlir_interp.cpp) so callers
// such as parfor_loop.cpp can constant-fold High-stage scalar ops without
// pulling stanlir_semantics.hpp / adjoint_rules.hpp / Stan Math headers.
double eval_unary_value(UnaryOp op, uint32_t aux, double x);
double eval_binary_value(BinaryOp op, double a, double b);
double eval_contracted_fma(double a, double b, double c);

}  // namespace ir
}  // namespace stanli

#endif
