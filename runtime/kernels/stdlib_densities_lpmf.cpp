// Stan standard-library discrete LPMF kernels.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/bernoulli.inc"
#include "../stdlib/gen/bernoulli_logit.inc"
#include "../stdlib/gen/beta_binomial.inc"
#include "../stdlib/gen/beta_neg_binomial.inc"
#include "../stdlib/gen/binomial.inc"
#include "../stdlib/gen/binomial_logit.inc"
#include "../stdlib/gen/neg_binomial.inc"
#include "../stdlib/gen/neg_binomial_2.inc"
#include "../stdlib/gen/neg_binomial_2_log.inc"
#include "../stdlib/gen/poisson.inc"
#include "../stdlib/gen/poisson_log.inc"
#include "../stdlib/gen/yule_simon.inc"

#define STANLI_CHECK_STDLIB_LPMF(code, fn, n_int, n_real, tier)    \
  static_assert(stdlib_args(#fn) &&                                \
                stdlib_args(#fn)->count() == (n_int) + (n_real) && \
                fn##_family::kArgs == (n_int) + (n_real) &&        \
                fn##_family::kIntArgs == (n_int));
STANLI_STDLIB_LPMF_LIST(STANLI_CHECK_STDLIB_LPMF)
#undef STANLI_CHECK_STDLIB_LPMF

// Fast path for vectorized propto poisson_lpmf(y | lambda): caches log(lambda)
// across equal consecutive rates (scalar or piecewise-constant lambda) and
// avoids per-element block dispatch overhead, falling back to density_fwd_impl
// on any domain/OOS/edge case for exact Stan Math semantics.
template <>
void density_fwd<poisson_lpmf_family>(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const int64_t ylen = ctx.n_idata;
  const int64_t llen = ctx.in[0].len;
  const int64_t N = std::max(ylen, llen);
  if (!mode.elementwise && mode.propto && mode.active == 1u && N > 1 &&
      (ylen == 1 || ylen == N) && (llen == 1 || llen == N)) {
    const int32_t* yptr = ctx.idata;
    const double* lptr = ctx.in[0].data;
    bool ok = true;
    for (int64_t i = 0; i < ylen; ++i) {
      if (yptr[i] < 0) {
        ok = false;
        break;
      }
    }
    if (ok) {
      for (int64_t i = 0; i < llen; ++i) {
        const double lam = lptr[i];
        if (!(lam > 0.0 && std::isfinite(lam))) {
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      const bool grad = !values_only(ctx);
      double prev_lam = -1.0;
      double log_lam = 0.0;
      double inv_lam = 0.0;
      double lp = 0.0;
      double g_scalar = 0.0;
      double* g_out = grad ? ctx.scratch : nullptr;
      for (int64_t i = 0; i < N; ++i) {
        const int32_t yi = ylen == 1 ? yptr[0] : yptr[i];
        const double lam = llen == 1 ? lptr[0] : lptr[i];
        if (lam != prev_lam) {
          prev_lam = lam;
          log_lam = std::log(lam);
          inv_lam = 1.0 / lam;
        }
        const double yd = static_cast<double>(yi);
        lp += (yi == 0 ? 0.0 : yd * log_lam) - lam;
        if (grad) {
          const double g = (yi == 0 ? 0.0 : yd * inv_lam) - 1.0;
          if (llen == 1)
            g_scalar += g;
          else
            g_out[i] = g;
        }
      }
      ctx.out.data[0] = lp;
      if (grad) {
        if (llen == 1) {
          g_out[0] = g_scalar;
          g_out[1] = 1.0;
        } else {
          g_out[N] = 1.0;
        }
      }
      return;
    }
  }
  static constexpr DensityDesc kDesc =
      make_density_desc_impl<poisson_lpmf_family>(
          std::make_integer_sequence<int, poisson_lpmf_family::kChecks>{});
  density_fwd_impl<poisson_lpmf_family::kArgs,
                   detail::IntArgsTrait<poisson_lpmf_family>::value>(ctx,
                                                                     kDesc);
}

}  // namespace stdlib

void register_stdlib_lpmf_kernels() {
#define STANLI_REGISTER_STDLIB_LPMF(code, fn, n_int, n_real, tier)             \
  register_kernel(                                                             \
      code, with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>, \
                                     dens::density_bwd<n_real>,                \
                                     dens::density_scratch<n_real>, nullptr,   \
                                     backward_reads_none},                     \
                              dens::density_micro<n_real>));
  STANLI_STDLIB_LPMF_LIST(STANLI_REGISTER_STDLIB_LPMF)
#undef STANLI_REGISTER_STDLIB_LPMF
}

}  // namespace stanli
