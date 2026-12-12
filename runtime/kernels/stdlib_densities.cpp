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
  const auto fallback = [&]() {
    density_fwd_impl<normal_lpdf_family::kArgs,
                     detail::IntArgsTrait<normal_lpdf_family>::value>(ctx,
                                                                      kDesc);
  };
#if defined(__EMSCRIPTEN__)
  // Fast scalar-sigma path for vectorized summed normal_lpdf on WASM (where
  // there is no JIT to inline normal_lpdf and hoist log(sigma) / (1/sigma)).
  // Computes log(sigma) and 1/sigma once per call instead of N times, and
  // fuses the finiteness check with the single SIMD128 pass (falling back to
  // the generic stdlib kernel on any non-finite input or edge case).
  const int64_t y_len = ctx.in[0].len;
  const int64_t mu_len = ctx.in[1].len;
  const int64_t s_len = ctx.in[2].len;
  const int64_t N_sum = std::max(y_len, mu_len);
  if (!mode.elementwise && s_len == 1 && N_sum > 1 && y_len != 0 &&
      mu_len != 0 && (y_len == 1 || mu_len == 1 || y_len == mu_len) &&
      !(mode.propto && (mode.active & 7u) == 0)) {
    const double sigma = ctx.in[2].data[0];
    if (sigma > 0.0 && std::isfinite(sigma)) {
      const double inv_sigma = 1.0 / sigma;
      if (inv_sigma >= 1e-150 && inv_sigma <= 1e150) {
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

        CompensatedSum sum_z2;
        CompensatedSum sum_z;
        CompensatedSum sum_gs;
        constexpr int64_t kBlk = kB;
        alignas(64) double z2_buf[kBlk];
        alignas(64) double gs_buf[kBlk];
        alignas(64) double z_buf[kBlk];
        bool ok_scalar = true;
        if (y_len == N_sum && mu_len == N_sum) {
          for (int64_t n0 = 0; n0 < N_sum; n0 += kBlk) {
            const int m = static_cast<int>(std::min<int64_t>(kBlk, N_sum - n0));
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
            sum_z2.add(block_sum(z2_buf, m));
            if (act_s) sum_gs.add(block_sum(gs_buf, m));
          }
        } else if (y_len == N_sum && mu_len == 1) {
          const double m0 = mu[0];
          if (!std::isfinite(m0)) {
            ok_scalar = false;
          } else {
            for (int64_t n0 = 0; n0 < N_sum; n0 += kBlk) {
              const int m =
                  static_cast<int>(std::min<int64_t>(kBlk, N_sum - n0));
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
              sum_z2.add(block_sum(z2_buf, m));
              if (act_mu) sum_z.add(block_sum(z_buf, m));
              if (act_s) sum_gs.add(block_sum(gs_buf, m));
            }
          }
        } else {
          // y_len == 1 && mu_len == N_sum
          const double y0 = y[0];
          if (!std::isfinite(y0)) {
            ok_scalar = false;
          } else {
            for (int64_t n0 = 0; n0 < N_sum; n0 += kBlk) {
              const int m =
                  static_cast<int>(std::min<int64_t>(kBlk, N_sum - n0));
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
              sum_z2.add(block_sum(z2_buf, m));
              if (act_y) sum_z.add(block_sum(z_buf, m));
              if (act_s) sum_gs.add(block_sum(gs_buf, m));
            }
          }
        }

        if (ok_scalar) {
          const double total_z2 = sum_z2.value();
          const double total_z = sum_z.value();
          const double total_gs = sum_gs.value();
          if (std::isfinite(total_z2) && std::isfinite(total_z) &&
              std::isfinite(total_gs)) {
            double lp = -0.5 * total_z2;
            if (!mode.propto || ((mode.active & 4u) != 0))
              lp -= static_cast<double>(N_sum) * std::log(sigma);
            if (!mode.propto)
              lp += static_cast<double>(N_sum) *
                    (-0.918938533204672741780329736405617639);
            ctx.out.data[0] = lp;
            if (!grad) return;
            if (y_len == 1)
              ctx.scratch[off_y] = act_y ? -total_z * inv_sigma : 0.0;
            if (mu_len == 1)
              ctx.scratch[off_mu] = act_mu ? total_z * inv_sigma : 0.0;
            ctx.scratch[off_s] = act_s ? total_gs * inv_sigma : 0.0;
            ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
            return;
          }
        }
      }
    }
  }
#endif
  fallback();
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
