// B / A, split from matrix_solve.cpp; see matrix_solve_impl.hpp.
#include "matrix_solve_impl.hpp"

namespace stanli {
namespace STANLI_KERNEL_ISA {

void register_matrix_solve_right_kernels() {
  register_kernel(OP_MDIVIDE_RIGHT,
                  Kernel{solve_fwd<false>, solve_bwd<false>, nullptr, nullptr,
                         solve_primal_reads<false>});
}

}  // namespace STANLI_KERNEL_ISA
}  // namespace stanli
