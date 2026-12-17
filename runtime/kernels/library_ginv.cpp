// generalized_inverse from Stan Math's library on a nested var tape. Alone it
// costs about 1.1 GB above the Stan Math headers to compile under GCC -g -O2.
// Split from library_fns.cpp; see library_fns_impl.hpp.
#include "library_fns_impl.hpp"

#include <stan/math/prim/fun/generalized_inverse.hpp>
#include <stan/math/rev/fun/generalized_inverse.hpp>

namespace stanli {
namespace {

struct GeneralizedInverseOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::generalized_inverse(
        matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};

}  // namespace

void register_library_ginv_kernels() {
  register_library<GeneralizedInverseOp>(OP_GENERALIZED_INVERSE);
}

}  // namespace stanli
