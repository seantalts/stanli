// The SPD and lower-triangular solves, left and right, split from
// matrix_solve.cpp; see matrix_solve_impl.hpp.
#include "matrix_solve_impl.hpp"

namespace stanli {
namespace STANLI_KERNEL_ISA {

void register_matrix_solve_spd_tri_kernels() {
  register_kernel(
      OP_MDIVIDE_LEFT_SPD,
      Kernel{solve_fwd<true, SolveKind::Spd>, solve_bwd<true, SolveKind::Spd>,
             nullptr, nullptr, solve_primal_reads<true>});
  register_kernel(
      OP_MDIVIDE_RIGHT_SPD,
      Kernel{solve_fwd<false, SolveKind::Spd>, solve_bwd<false, SolveKind::Spd>,
             nullptr, nullptr, solve_primal_reads<false>});
  register_kernel(OP_MDIVIDE_LEFT_TRI_LOW,
                  Kernel{solve_fwd<true, SolveKind::TriLow>,
                         solve_bwd<true, SolveKind::TriLow>, nullptr, nullptr,
                         solve_primal_reads<true>});
  register_kernel(OP_MDIVIDE_RIGHT_TRI_LOW,
                  Kernel{solve_fwd<false, SolveKind::TriLow>,
                         solve_bwd<false, SolveKind::TriLow>, nullptr, nullptr,
                         solve_primal_reads<false>});
}

}  // namespace STANLI_KERNEL_ISA
}  // namespace stanli
