// eigendecompose_sym and svd from Stan Math's library on a nested var tape.
// Split from library_fns.cpp; see library_fns_impl.hpp.
#include "library_fns_impl.hpp"

namespace stanli {
namespace {

struct EigendecomposeSymOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const Mat<S> m = matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]);
    return stan::math::eigendecompose_sym(m);
  }
};
struct SvdOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const Mat<S> m = matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]);
    return stan::math::svd(m);
  }
};

}  // namespace

void register_library_spectral_kernels() {
  register_packed<EigendecomposeSymOp>(OP_EIGENDECOMPOSE_SYM);
  register_packed<SvdOp>(OP_SVD);
}

}  // namespace stanli
