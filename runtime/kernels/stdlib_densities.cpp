// The densities of the Stan standard library (runtime/stdlib): shard A of the
// continuous LPDFs plus the top-level registrar calling the other four shards.
#include "densities_impl.hpp"
#include "stdlib_density.hpp"

namespace stanli {
namespace stdlib {

#include "../stdlib/gen/cauchy.inc"
#include "../stdlib/gen/chi_square.inc"
#include "../stdlib/gen/double_exponential.inc"
#include "../stdlib/gen/exponential.inc"
#include "../stdlib/gen/frechet.inc"
#include "../stdlib/gen/inv_chi_square.inc"
#include "../stdlib/gen/inv_gamma.inc"
#include "../stdlib/gen/logistic.inc"
#include "../stdlib/gen/lognormal.inc"
#include "../stdlib/gen/normal.inc"
#include "../stdlib/gen/pareto_type_2.inc"
#include "../stdlib/gen/scaled_inv_chi_square.inc"
#include "../stdlib/gen/skew_double_exponential.inc"
#include "../stdlib/gen/std_normal.inc"
#include "../stdlib/gen/uniform.inc"
#include "../stdlib/gen/weibull.inc"

#define STANLI_CHECK_STDLIB(code, fn, n, tier)                        \
  static_assert(stdlib_args(#fn) && stdlib_args(#fn)->count() == n && \
                fn##_family::kArgs == n);
STANLI_STDLIB_DENSITY_LIST_A(STANLI_CHECK_STDLIB)
#undef STANLI_CHECK_STDLIB

// Fast path for vectorized elementwise normal_lpdf with scalar sigma: hoists
// log(sigma) and 1/sigma once per call instead of recomputing per block/lane,
// falling back to density_fwd_impl on any non-finite or non-positive input.
template <>
void density_fwd<normal_lpdf_family>(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const int64_t N = ctx.out.len;
  if (mode.elementwise && N > 1 && ctx.in[2].len == 1 &&
      (!mode.propto || mode.active != 0u)) {
    const double sigma = ctx.in[2].data[0];
    const int64_t ylen = ctx.in[0].len;
    const int64_t mlen = ctx.in[1].len;
    if (sigma > 0.0 && std::isfinite(sigma) && (ylen == 1 || ylen == N) &&
        (mlen == 1 || mlen == N)) {
      const double* yptr = ctx.in[0].data;
      const double* mptr = ctx.in[1].data;
      bool finite_ok = true;
      for (int64_t i = 0; i < ylen; ++i) {
        if (!std::isfinite(yptr[i])) {
          finite_ok = false;
          break;
        }
      }
      if (finite_ok) {
        for (int64_t i = 0; i < mlen; ++i) {
          if (!std::isfinite(mptr[i])) {
            finite_ok = false;
            break;
          }
        }
      }
      if (finite_ok) {
        const bool grad = !values_only(ctx);
        const unsigned act = mode.active;
        const bool keep_quad = !mode.propto || (act & 7u) != 0u;
        const bool keep_log_sigma = !mode.propto || (act & 4u) != 0u;
        constexpr double kNegHalfLog2Pi = -0x1.d67f1c864beb5p-1;
        const double inv_sigma = 1.0 / sigma;
        const double neg_log_sigma = keep_log_sigma ? -std::log(sigma) : 0.0;
        const double base =
            mode.propto ? neg_log_sigma : (kNegHalfLog2Pi + neg_log_sigma);
        double* out = ctx.out.data;
        double* s0 = grad ? ctx.scratch : nullptr;
        double* s1 = grad ? ctx.scratch + N : nullptr;
        double* s2 = grad ? ctx.scratch + 2 * N : nullptr;
        double* conn = grad ? ctx.scratch + 3 * N : nullptr;
        const bool add_base = !mode.propto || keep_log_sigma;
        for (int64_t i = 0; i < N; ++i) {
          const double yi = ylen == 1 ? yptr[0] : yptr[i];
          const double mi = mlen == 1 ? mptr[0] : mptr[i];
          const double d = (yi - mi) / sigma;
          const double q = keep_quad ? (-0.5 * (d * d)) : 0.0;
          out[i] = add_base ? (q + base) : q;
          if (grad) {
            const double g_mu = d / sigma;
            s0[i] = (act & 1u) ? (0.0 - g_mu) : 0.0;
            s1[i] = (act & 2u) ? (0.0 + g_mu) : 0.0;
            s2[i] = (act & 4u) ? ((d * g_mu) - inv_sigma) : 0.0;
            conn[i] = act != 0u ? 1.0 : 0.0;
          }
        }
        return;
      }
    }
  }
  static constexpr DensityDesc kDesc =
      make_density_desc_impl<normal_lpdf_family>(
          std::make_integer_sequence<int, normal_lpdf_family::kChecks>{});
  density_fwd_impl<normal_lpdf_family::kArgs,
                   detail::IntArgsTrait<normal_lpdf_family>::value>(ctx, kDesc);
}

}  // namespace stdlib

void register_stdlib_density_b_kernels();
void register_stdlib_lpmf_kernels();
void register_stdlib_cdf_a_kernels();
void register_stdlib_cdf_b_kernels();

void register_stdlib_density_kernels() {
#define STANLI_REGISTER_STDLIB(code, fn, n, tier)                              \
  register_kernel(                                                             \
      code,                                                                    \
      with_cached_micro(Kernel{stdlib::density_fwd<stdlib::fn##_family>,       \
                               dens::density_bwd<n>, dens::density_scratch<n>, \
                               nullptr, backward_reads_none},                  \
                        dens::density_micro<n>));
  STANLI_STDLIB_DENSITY_LIST_A(STANLI_REGISTER_STDLIB)
#undef STANLI_REGISTER_STDLIB
  register_stdlib_density_b_kernels();
  register_stdlib_lpmf_kernels();
  register_stdlib_cdf_a_kernels();
  register_stdlib_cdf_b_kernels();
}

}  // namespace stanli
