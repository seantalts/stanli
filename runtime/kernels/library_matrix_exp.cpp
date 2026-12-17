// matrix_exp_multiply and scale_matrix_exp_multiply from Stan Math's library
// on a nested var tape. The two share most of their instantiations; together
// they cost about 1.3 GB above the Stan Math headers to compile under GCC
// -g -O2, so they have a translation unit of their own.
// Split from library_fns.cpp; see library_fns_impl.hpp.
#include "library_fns_impl.hpp"

#include <stan/math/prim/fun/cosh.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/ldexp.hpp>
#include <stan/math/prim/fun/matrix_exp_multiply.hpp>
#include <stan/math/prim/fun/scale_matrix_exp_multiply.hpp>
#include <stan/math/prim/fun/sinh.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/rev/fun/cosh.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/ldexp.hpp>
#include <stan/math/rev/fun/matrix_exp_multiply.hpp>
#include <stan/math/rev/fun/sinh.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>

namespace stanli {
namespace {

struct MatrixExpMultiplyOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::matrix_exp_multiply(
        matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]),
        matrix_at(xs, 1, ctx.idata[2], ctx.idata[3]));
  }
};
struct ScaleMatrixExpMultiplyOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::scale_matrix_exp_multiply(
        xs[0](0), matrix_at(xs, 1, ctx.idata[0], ctx.idata[1]),
        matrix_at(xs, 2, ctx.idata[2], ctx.idata[3]));
  }
};

}  // namespace

void register_library_matrix_exp_kernels() {
  register_library<MatrixExpMultiplyOp>(OP_MATRIX_EXP_MULTIPLY);
  register_library<ScaleMatrixExpMultiplyOp>(OP_SCALE_MATRIX_EXP_MULTIPLY);
}

}  // namespace stanli
