// A \ B's backward, split from matrix_solve.cpp; see matrix_solve_impl.hpp.
#include "matrix_solve_impl.hpp"

namespace stanli {

void mdivide_left_bwd(KernelCtx& ctx) { solve_bwd<true>(ctx); }

}  // namespace stanli
