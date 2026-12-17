// The CDFs that the recorder cannot take (STANLI_TAIL_CDF_LIST and
// STANLI_TAIL_INT_CDF_LIST), split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/cos.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/operands_and_partials.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lccdf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lcdf.hpp>
#include <stan/math/prim/prob/neg_binomial_lccdf.hpp>
#include <stan/math/prim/prob/normal_cdf.hpp>
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <stan/math/prim/prob/von_mises_lccdf.hpp>
#include <stan/math/prim/prob/von_mises_lcdf.hpp>
#include <stan/math/rev/fun/cos.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/floor.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/log1m.hpp>
#include <stan/math/rev/fun/modified_bessel_first_kind.hpp>
#include <stan/math/rev/fun/sin.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/operands_and_partials.hpp>
#include <stan/math/rev/functor/partials_propagator.hpp>

namespace stanli {
namespace {

// ---- the cdfs the recorder cannot take ---------------------------------
// Same reason ordered_probit and wiener are on the nested tape
// (matrix_ordered.cpp, matrix_wiener.cpp), one step further out:
// von_mises_cdf writes `res *= 0.0` and compares `x_n == -pi` on the
// scalar type, and neg_binomial_2_lcdf forms `phi / (phi + mu)`. Neither
// builds its result through stan-math's partials propagator, so neither
// can be handed an rvar. See STANLI_TAIL_CDF_LIST in optable.hpp.

// finish_tail_density's shape, over arguments that are variants: one
// visit picks the scalar-or-vector instantiation, a second scatters each
// argument's adjoints back through the overload its own alternative
// selects.
template <bool Grad, typename F, typename... A>
double tail_visit(KernelCtx& ctx, F&& f, const A&... a) {
  stan::math::var out = std::visit(
      [&](const auto&... x) -> stan::math::var { return f(x...); }, a...);
  const double value = out.val();
  if constexpr (Grad) {
    stan::math::var seeded = out * ctx.out_adj;
    stan::math::grad(seeded.vi_);
    int slot = 0;
    ((std::visit([&](const auto& x) { tail_scatter(ctx, slot, x); }, a),
      ++slot),
     ...);
  } else {
    std::visit([&](const auto&... x) { unit_seed_stash(ctx, out, x...); },
               a...);
  }
  return value;
}

#define STANLI_TAIL_CDF_KERNEL(code, fn, nreal)                             \
  template <bool Grad>                                                      \
  double fn##_eval(KernelCtx& ctx) {                                        \
    stan::math::nested_rev_autodiff nested;                                 \
    const TailArg a0 = tail_arg(ctx, 0), a1 = tail_arg(ctx, 1),             \
                  a2 = tail_arg(ctx, 2);                                    \
    return tail_visit<Grad>(                                                \
        ctx, [](const auto&... x) { return stan::math::fn(x...); }, a0, a1, \
        a2);                                                                \
  }                                                                         \
  void fn##_fwd(KernelCtx& ctx) {                                           \
    unit_seed_clear(ctx);                                                   \
    ctx.out.data[0] = fn##_eval<false>(ctx);                                \
  }                                                                         \
  void fn##_bwd(KernelCtx& ctx) {                                           \
    if (!unit_seed_bwd<nreal>(ctx)) fn##_eval<true>(ctx);                   \
  }
STANLI_TAIL_CDF_LIST(STANLI_TAIL_CDF_KERNEL)
#undef STANLI_TAIL_CDF_KERNEL

// The integer outcome rides in idata as one whole group, the way the
// other integer-outcome cdfs read theirs; the lowering has already
// replicated a language-level scalar to the lane count.
#define STANLI_TAIL_INT_CDF_KERNEL(code, fn, nreal)                         \
  template <bool Grad>                                                      \
  double fn##_eval(KernelCtx& ctx) {                                        \
    stan::math::nested_rev_autodiff nested;                                 \
    Eigen::Map<const Eigen::VectorXi> y(                                    \
        ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));                 \
    const TailArg a0 = tail_arg(ctx, 0), a1 = tail_arg(ctx, 1);             \
    return tail_visit<Grad>(                                                \
        ctx, [&](const auto&... x) { return stan::math::fn(y, x...); }, a0, \
        a1);                                                                \
  }                                                                         \
  void fn##_fwd(KernelCtx& ctx) {                                           \
    unit_seed_clear(ctx);                                                   \
    ctx.out.data[0] = fn##_eval<false>(ctx);                                \
  }                                                                         \
  void fn##_bwd(KernelCtx& ctx) {                                           \
    if (!unit_seed_bwd<nreal>(ctx)) fn##_eval<true>(ctx);                   \
  }
STANLI_TAIL_INT_CDF_LIST(STANLI_TAIL_INT_CDF_KERNEL)
#undef STANLI_TAIL_INT_CDF_KERNEL

}  // namespace

void register_matrix_tail_cdf_kernels() {
#define STANLI_REGISTER_TAIL_CDF(code, fn, nreal) \
  register_kernel(code, Kernel{fn##_fwd, fn##_bwd, unit_seed_scratch<nreal>});
  STANLI_TAIL_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
  STANLI_TAIL_INT_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
#undef STANLI_REGISTER_TAIL_CDF
}

}  // namespace stanli
