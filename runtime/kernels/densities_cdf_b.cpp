// Distribution functions, second half, and the integer ones.
// Elementary continuous CDFs now live in runtime/stdlib/
// (stdlib_densities.cpp).
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"

#include <stanli/density_layout.hpp>

namespace stanli {
namespace dens {

STANLI_SCALAR_CDF_LIST_B(STANLI_DEFINE_CDF_FWD)

// Math 5.4 expresses these tails as lcdf(-y, -mu, sigma). Reflect
// plain inputs before recording and apply the chain rule to the recorded
// partials; rvar deliberately has no arithmetic or hidden autodiff tape.
template <int NArgs, int Reflected, typename F>
void reflected_cdf(KernelCtx& ctx, F&& f) {
  KernelCtx reflected = ctx;
  std::vector<double> values[Reflected];
  for (int k = 0; k < Reflected; ++k) {
    values[k].reserve(ctx.in[k].len);
    for (int64_t i = 0; i < ctx.in[k].len; ++i)
      values[k].push_back(-ctx.in[k].data[i]);
    reflected.in[k].data = values[k].data();
  }
  cdf_fwd<NArgs>(reflected, std::forward<F>(f));
  int64_t offset = 0;
  for (int k = 0; k < Reflected; ++k)
    for (int64_t i = 0; i < ctx.in[k].len; ++i, ++offset)
      ctx.scratch[offset] = -ctx.scratch[offset];
}

void normal_lccdf_fwd_gen(KernelCtx& ctx) {
  reflected_cdf<3, 2>(
      ctx, [](const auto& y, const auto& mu, const auto& sigma) {
        return stan::math::normal_lcdf<stan::math::internal::normal_lccdf_func>(
            y, mu, sigma);
      });
}

void std_normal_lccdf_fwd_gen(KernelCtx& ctx) {
  reflected_cdf<1, 1>(ctx, [](const auto& y) {
    return stan::math::std_normal_lcdf<
        stan::math::internal::std_normal_lccdf_func>(y);
  });
}

STANLI_INT_CDF_LIST(STANLI_DEFINE_INT_CDF_FWD)

template <typename F>
void with_int_group(const IntGroup& g, F&& f) {
  if (g.scalar)
    f(g.values[0]);
  else
    f(Eigen::Map<const Eigen::VectorXi>(g.values, g.count));
}

#define STANLI_DEFINE_TWO_INT_CDF_FWD(code, fn, nreal)              \
  void fn##_fwd_gen(KernelCtx& ctx) {                               \
    const IntGroups groups = int_groups(ctx.idata, ctx.n_idata, 2); \
    with_int_group(groups.group[0], [&](const auto& n) {            \
      with_int_group(groups.group[1], [&](const auto& N) {          \
        cdf_fwd<nreal>(ctx, [&](const auto&... a) {                 \
          return stan::math::fn(n, N, a...);                        \
        });                                                         \
      });                                                           \
    });                                                             \
  }
STANLI_TWO_INT_CDF_LIST(STANLI_DEFINE_TWO_INT_CDF_FWD)
#undef STANLI_DEFINE_TWO_INT_CDF_FWD

}  // namespace dens
}  // namespace stanli
