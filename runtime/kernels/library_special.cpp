// Special functions from Stan Math's library on a nested var tape: inc_beta,
// inv_inc_beta and the hypergeometric functions.
// Split from library_fns.cpp; see library_fns_impl.hpp.
#include "library_fns_impl.hpp"

#include <stan/math/prim/fun/eigen_comparisons.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/hypergeometric_2F1.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/rev/fun/fabs.hpp>
#include <stan/math/rev/fun/hypergeometric_2F1.hpp>
#include <stan/math/rev/fun/hypergeometric_pFq.hpp>
#include <stan/math/rev/fun/inc_beta.hpp>
#include <stan/math/rev/fun/inv_inc_beta.hpp>
#include <stan/math/rev/fun/log.hpp>

namespace stanli {
namespace {

struct IncBetaOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::inc_beta(xs[0](0), xs[1](0), xs[2](0));
  }
};
struct InvIncBetaOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::inv_inc_beta(xs[0](0), xs[1](0), xs[2](0));
  }
};
struct Hypergeometric2F1Op {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_2F1(xs[0](0), xs[1](0), xs[2](0),
                                          xs[3](0));
  }
};
struct Hypergeometric3F2Op {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_3F2(xs[0], xs[1], xs[2](0));
  }
};
struct HypergeometricPFqOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_pFq(xs[0], xs[1], xs[2](0));
  }
};

}  // namespace

void register_library_special_kernels() {
  register_library<IncBetaOp>(OP_INC_BETA);
  register_library<InvIncBetaOp>(OP_INV_INC_BETA);
  register_library<Hypergeometric2F1Op>(OP_HYPERGEOMETRIC_2F1);
  register_library<Hypergeometric3F2Op>(OP_HYPERGEOMETRIC_3F2);
  register_library<HypergeometricPFqOp>(OP_HYPERGEOMETRIC_PFQ);
}

}  // namespace stanli
