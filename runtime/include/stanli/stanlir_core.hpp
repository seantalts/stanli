// Lowering from High/PostAD StanLIR to the minimal StanLIR-Core backend
// dialect executed by both the interpreter and the Cranelift JIT.
#ifndef STANLI_STANLIR_CORE_HPP
#define STANLI_STANLIR_CORE_HPP

#include <stanli/stanlir.hpp>

namespace stanli {
namespace ir {

// True when `op` must stay anchored in place (cannot be dropped, reordered
// across effects/barriers, or speculatively hoisted/sunk): side effects,
// potential throws, or unread ops kept to preserve Stan's AD/NaN semantics.
inline bool op_is_pinned(const Op& op) {
  return (op.flags & (kEffect | kMayThrow | kKeepUnread)) != 0;
}

// Lowers every function in `m` to IrStage::Core:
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
