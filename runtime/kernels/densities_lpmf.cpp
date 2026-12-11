// The two-integer-group binomial CDFs. The discrete LPMFs now live in
// runtime/stdlib/ (stdlib_densities.cpp).
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"
#include <stanli/density_layout.hpp>

namespace stanli {
namespace dens {

// Binomials carry two integer groups, outcomes then trials (IntGroups in
// density_layout.hpp). A language int scalar broadcasts; stan-math would
// reject a size-1 vector against a longer group.
[[gnu::always_inline]] inline IntGroups binomial_groups(const KernelCtx& ctx) {
  return int_groups(ctx.idata, ctx.n_idata, 2);
}

template <typename F>
void with_int_group(const IntGroup& g, F&& f) {
  if (g.scalar)
    f(g.values[0]);
  else
    f(Eigen::Map<const Eigen::VectorXi>(g.values, g.count));
}

// The binomials' cumulative-distribution functions, which have the same
// two integer groups and so live beside the unpacker rather than with the
// other cdfs. No propto form and no elementwise one, exactly as the
// one-group int cdfs in densities_cdf_b.cpp: cdf_fwd is what says so.
#define STANLI_DEFINE_TWO_INT_CDF_FWD(code, fn, nreal)     \
  void fn##_fwd_gen(KernelCtx& ctx) {                      \
    const IntGroups groups = binomial_groups(ctx);         \
    with_int_group(groups.group[0], [&](const auto& n) {   \
      with_int_group(groups.group[1], [&](const auto& N) { \
        cdf_fwd<nreal>(ctx, [&](const auto&... a) {        \
          return stan::math::fn(n, N, a...);               \
        });                                                \
      });                                                  \
    });                                                    \
  }
STANLI_TWO_INT_CDF_LIST(STANLI_DEFINE_TWO_INT_CDF_FWD)
#undef STANLI_DEFINE_TWO_INT_CDF_FWD

}  // namespace dens
}  // namespace stanli
