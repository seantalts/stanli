// Lowering from High/PostAD StanLIR to the minimal StanLIR-Core backend
// dialect executed by both the interpreter and the Cranelift JIT.
#ifndef STANLI_STANLIR_CORE_HPP
#define STANLI_STANLIR_CORE_HPP

#include <stanli/stanlir.hpp>

namespace stanli {
namespace ir {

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
