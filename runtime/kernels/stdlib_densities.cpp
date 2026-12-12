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

}  // namespace stdlib

void register_stdlib_density_b_kernels();
void register_stdlib_lpmf_kernels();
void register_stdlib_cdf_a_kernels();
void register_stdlib_cdf_b_kernels();

#if defined(__EMSCRIPTEN__)
// Fast scalar-sigma path for vectorized normal_lpdf on WASM (where there is no
// JIT to inline normal_lpdf and hoist log(sigma) / (1/sigma)). Computes
// log(sigma) and 1/sigma once per call instead of N times, and fuses the
// finiteness check with the single SIMD128 pass (falling back to the generic
// stdlib kernel on any non-finite input or edge case for identical errors).
template <>
void stdlib::density_fwd<stdlib::normal_lpdf_family>(KernelCtx& ctx) {
  static constexpr stdlib::DensityDesc kDesc =
      stdlib::make_density_desc_impl<stdlib::normal_lpdf_family>(
          std::make_integer_sequence<int,
                                     stdlib::normal_lpdf_family::kChecks>{});
  const auto fallback = [&]() {
    stdlib::density_fwd_impl<stdlib::normal_lpdf_family::kArgs, 0>(ctx, kDesc);
  };
  const DensityMode mode = density_mode(ctx);
  const int64_t y_len = ctx.in[0].len;
  const int64_t mu_len = ctx.in[1].len;
  const int64_t s_len = ctx.in[2].len;
  const int64_t N = std::max(y_len, mu_len);
  if (mode.elementwise || s_len != 1 || N <= 1 || y_len == 0 || mu_len == 0 ||
      (y_len != 1 && mu_len != 1 && y_len != mu_len) ||
      (mode.propto && (mode.active & 7u) == 0)) {
    fallback();
    return;
  }
  const double sigma = ctx.in[2].data[0];
  if (!(sigma > 0.0) || !std::isfinite(sigma)) {
    fallback();
    return;
  }
  const double inv_sigma = 1.0 / sigma;
  if (!(inv_sigma >= 1e-150 && inv_sigma <= 1e150)) {
    fallback();
    return;
  }
  const double* __restrict y = ctx.in[0].data;
  const double* __restrict mu = ctx.in[1].data;
  const bool grad = !values_only(ctx);
  const bool act_y = grad && ((mode.active & 1u) != 0);
  const bool act_mu = grad && ((mode.active & 2u) != 0);
  const bool act_s = grad && ((mode.active & 4u) != 0);
  const int64_t off_y = 0;
  const int64_t off_mu = y_len;
  const int64_t off_s = y_len + mu_len;
  const int64_t n_partials = off_s + 1;
  double* __restrict gy = ctx.scratch + off_y;
  double* __restrict gmu = ctx.scratch + off_mu;

  stdlib::CompensatedSum sum_z2;
  stdlib::CompensatedSum sum_z;
  stdlib::CompensatedSum sum_gs;
  constexpr int64_t kBlk = stdlib::kB;
  alignas(64) double z2_buf[kBlk];
  alignas(64) double gs_buf[kBlk];
  alignas(64) double z_buf[kBlk];
  if (y_len == N && mu_len == N) {
    for (int64_t n0 = 0; n0 < N; n0 += kBlk) {
      const int m = static_cast<int>(std::min<int64_t>(kBlk, N - n0));
      const double* __restrict yp = y + n0;
      const double* __restrict mp = mu + n0;
      if (!act_y && act_mu) {
        double* __restrict gmp = gmu + n0;
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double z = (yp[i] - mp[i]) * inv_sigma;
          const double z2 = z * z;
          z2_buf[i] = z2;
          if (act_s) gs_buf[i] = z2 - 1.0;
          gmp[i] = z * inv_sigma;
        }
      } else if (!act_y && !act_mu) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double z = (yp[i] - mp[i]) * inv_sigma;
          const double z2 = z * z;
          z2_buf[i] = z2;
          if (act_s) gs_buf[i] = z2 - 1.0;
        }
      } else {
        double* __restrict gyp = gy + n0;
        double* __restrict gmp = gmu + n0;
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double z = (yp[i] - mp[i]) * inv_sigma;
          const double z2 = z * z;
          z2_buf[i] = z2;
          if (act_s) gs_buf[i] = z2 - 1.0;
          const double g = z * inv_sigma;
          if (act_y) gyp[i] = -g;
          if (act_mu) gmp[i] = g;
        }
      }
      sum_z2.add(stdlib::block_sum(z2_buf, m));
      if (act_s) sum_gs.add(stdlib::block_sum(gs_buf, m));
    }
  } else if (y_len == N && mu_len == 1) {
    const double m0 = mu[0];
    if (!std::isfinite(m0)) {
      fallback();
      return;
    }
    for (int64_t n0 = 0; n0 < N; n0 += kBlk) {
      const int m = static_cast<int>(std::min<int64_t>(kBlk, N - n0));
      const double* __restrict yp = y + n0;
      double* __restrict gyp = gy + n0;
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double z = (yp[i] - m0) * inv_sigma;
        const double z2 = z * z;
        z2_buf[i] = z2;
        if (act_mu) z_buf[i] = z;
        if (act_s) gs_buf[i] = z2 - 1.0;
        if (act_y) gyp[i] = -z * inv_sigma;
      }
      sum_z2.add(stdlib::block_sum(z2_buf, m));
      if (act_mu) sum_z.add(stdlib::block_sum(z_buf, m));
      if (act_s) sum_gs.add(stdlib::block_sum(gs_buf, m));
    }
  } else {
    // y_len == 1 && mu_len == N
    const double y0 = y[0];
    if (!std::isfinite(y0)) {
      fallback();
      return;
    }
    for (int64_t n0 = 0; n0 < N; n0 += kBlk) {
      const int m = static_cast<int>(std::min<int64_t>(kBlk, N - n0));
      const double* __restrict mp = mu + n0;
      double* __restrict gmp = gmu + n0;
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double z = (y0 - mp[i]) * inv_sigma;
        const double z2 = z * z;
        z2_buf[i] = z2;
        if (act_y) z_buf[i] = z;
        if (act_s) gs_buf[i] = z2 - 1.0;
        if (act_mu) gmp[i] = z * inv_sigma;
      }
      sum_z2.add(stdlib::block_sum(z2_buf, m));
      if (act_y) sum_z.add(stdlib::block_sum(z_buf, m));
      if (act_s) sum_gs.add(stdlib::block_sum(gs_buf, m));
    }
  }

  const double total_z2 = sum_z2.value();
  const double total_z = sum_z.value();
  const double total_gs = sum_gs.value();
  if (!std::isfinite(total_z2) || !std::isfinite(total_z) ||
      !std::isfinite(total_gs)) {
    fallback();
    return;
  }

  double lp = -0.5 * total_z2;
  if (!mode.propto || ((mode.active & 4u) != 0))
    lp -= static_cast<double>(N) * std::log(sigma);
  if (!mode.propto)
    lp += static_cast<double>(N) * (-0.918938533204672741780329736405617639);
  ctx.out.data[0] = lp;
  if (!grad) return;
  if (y_len == 1) ctx.scratch[off_y] = act_y ? -total_z * inv_sigma : 0.0;
  if (mu_len == 1) ctx.scratch[off_mu] = act_mu ? total_z * inv_sigma : 0.0;
  ctx.scratch[off_s] = act_s ? total_gs * inv_sigma : 0.0;
  ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
}
#endif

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
