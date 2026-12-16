// Matrix solve kernels are compiled separately from unrelated matrix and
// density operations so solve-template changes stay local to this family.
// This file has A \ B's forward and registers the six solves; the others are
// in the files that matrix_solve_impl.hpp lists.
#include "matrix_solve_impl.hpp"

namespace stanli {
namespace {

int64_t left_solve_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  // Inactive/value-only plain solves use LU and have no QR to retain.
  return (shape.variant & 1u) && n > 0 ? n * (n + 1) : 0;
}

}  // namespace

void register_solve_kernels() {
  register_kernel(
      OP_MDIVIDE_LEFT,
      Kernel{solve_fwd<true>, STANLI_KERNEL_ISA::mdivide_left_bwd,
             left_solve_scratch, nullptr, solve_primal_reads<true>});
  STANLI_KERNEL_ISA::register_matrix_solve_right_kernels();
  STANLI_KERNEL_ISA::register_matrix_solve_spd_tri_kernels();
}
}  // namespace stanli
