// The short log_sum_exp: log_sum_exp of n <= kShortLogSumExp (8) elements
// (stanlir_ops.hpp), over one row or over many rows at once.
//
// The value of x[0, n): n == 0 gives -inf. Otherwise m is x[0], replaced in
// order of k by each x[k] > m. When m is not finite, the value is the first
// NaN element, or m when there is none (a NaN m means x[0] is one). Else, with
// e_k = lse_exp(x[k] - m):
//   n == 2: m + log1p(u), u the e_k of the element that is not m;
//   other n: m + log(s), where s adds e_k in order of k starting from 0.
// log and log1p are libm's. The pullback with result y and seed t adds
// t * lse_exp(x[k] - y) to element k, in order of k.
//
// lse_exp(d) is exp_tab (block_math_prim.hpp, within 1 ULP) where
// |d| <= 700, and libm's exp elsewhere (infinities, NaN, underflow). It is a
// branch-free function of one lane, so a tile of rows takes it in one
// vectorized loop with the same bits that a lone row gets from it scalar.
// Every engine computes these bits: the interpreter and the JIT through
// reduce_row_value and reduce_row_pullback (stanlir.hpp) and the short-reduce
// kernels, and OP_REDUCE_ROWS through short_lse_rows directly.
//
// Speed: on an Apple M-series core a row of 5 takes about 16 ns with
// exp_tab and 20 ns with five libm exp calls; a tile of rows, where the
// exponentials vectorize, takes about 1 ns per element for them. log stays
// libm's: one call per row, and faster than log_normal's division chain.
#ifndef STANLI_SHORT_LSE_HPP
#define STANLI_SHORT_LSE_HPP

#include <stanli/block_math_prim.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace stanli {
namespace ir {

// Rows per tile, and the longest row (kShortLogSumExp).
inline constexpr int64_t kShortLseTileRows = 64;
inline constexpr int64_t kShortLseMaxLen = 8;

// exp(d) for every d.
STANLI_BLOCK_ALWAYS_INLINE double lse_exp(double d) noexcept {
  return std::fabs(d) <= 700.0 ? block_math::exp_tab(d) : std::exp(d);
}

// e[i] = lse_exp(d[i]) for i in [0, n), vectorized: exp_tab where
// |d| <= 700, 0 where d < -746 (libm's exp rounds to 0 below about -745.13,
// -inf included), then libm for the lanes left (NaN, [-746, -700), > 700).
// Mixtures often hold components hundreds of log units below the largest,
// so the zero lanes stay in the vector loop.
inline void lse_exp_lanes(const double* __restrict d, double* __restrict e,
                          int64_t n) noexcept {
  int special = 0;
  STANLI_LANES
  for (int64_t i = 0; i < n; ++i) {
    const double v = d[i];
    const bool ok = std::fabs(v) <= 700.0;
    const bool zero = v < -746.0;
    special |= (ok | zero) ? 0 : 1;
    const double y = block_math::exp_tab(ok ? v : 0.0);
    e[i] = zero ? 0.0 : y;
  }
  if (special) [[unlikely]] {
    for (int64_t i = 0; i < n; ++i)
      if (!(std::fabs(d[i]) <= 700.0) && !(d[i] < -746.0))
        e[i] = std::exp(d[i]);
  }
}

// The first NaN of x[0, n), or m when there is none.
inline double short_lse_nonfinite(const double* x, int64_t n,
                                  double m) noexcept {
  for (int64_t k = 0; k < n; ++k)
    if (std::isnan(x[k])) return x[k];
  return m;
}

#if defined(__aarch64__) || defined(_M_ARM64)
// 2-lane NEON exp_tab matching block_math::exp_tab bit-for-bit for |x| <= 700.
STANLI_BLOCK_ALWAYS_INLINE float64x2_t
lse_exp_tab_f64x2(float64x2_t x) noexcept {
  const float64x2_t shift = vdupq_n_f64(block_math::kRoundShift);
  const float64x2_t z =
      vaddq_f64(vmulq_f64(x, vdupq_n_f64(block_math::kExpInvLn2N)), shift);
  const float64x2_t kd = vsubq_f64(z, shift);
  const uint64x2_t ki =
      vsubq_u64(vreinterpretq_u64_f64(z),
                vdupq_n_u64(veclift::math_tables::kRoundShiftBits));
  const float64x2_t r =
      vsubq_f64(vsubq_f64(x, vmulq_f64(kd, vdupq_n_f64(block_math::kExpTabHi))),
                vmulq_f64(kd, vdupq_n_f64(block_math::kExpTabLo)));
  const uint64x2_t idx = vandq_u64(ki, vdupq_n_u64(127));
  const auto* e0 = &block_math::kExpTab[vgetq_lane_u64(idx, 0)];
  const auto* e1 = &block_math::kExpTab[vgetq_lane_u64(idx, 1)];
  const float64x2_t row0 = vld1q_f64(reinterpret_cast<const double*>(e0));
  const float64x2_t row1 = vld1q_f64(reinterpret_cast<const double*>(e1));
  const float64x2_t tail = vtrn1q_f64(row0, row1);
  const uint64x2_t sbits = vreinterpretq_u64_f64(vtrn2q_f64(row0, row1));
  const float64x2_t s =
      vreinterpretq_f64_u64(vaddq_u64(sbits, vshlq_n_u64(ki, 45)));
  const float64x2_t r2 = vmulq_f64(r, r);
  const float64x2_t r4 = vmulq_f64(r2, r2);
  const float64x2_t c23 = vfmaq_f64(vdupq_n_f64(block_math::kExpC2), r,
                                    vdupq_n_f64(block_math::kExpC3));
  const float64x2_t c45 = vfmaq_f64(vdupq_n_f64(block_math::kExpC4), r,
                                    vdupq_n_f64(block_math::kExpC5));
  const float64x2_t p = vaddq_f64(
      vaddq_f64(vaddq_f64(tail, r), vmulq_f64(r2, c23)), vmulq_f64(r4, c45));
  return vfmaq_f64(s, s, p);
}

// Evaluate lse_exp on 2 lanes matching lse_exp(d) bit-for-bit, keeping
// d < -746 (0.0) in-register and setting ok=false only if a lane needs std::exp
// (NaN, [-746, -700), or > 700).
STANLI_BLOCK_ALWAYS_INLINE float64x2_t
lse_exp_f64x2_checked(float64x2_t d, uint64x2_t& all_ok) noexcept {
  const float64x2_t max_abs = vdupq_n_f64(700.0);
  const float64x2_t zero_cut = vdupq_n_f64(-746.0);
  const float64x2_t zero = vdupq_n_f64(0.0);
  const uint64x2_t ok = vcaleq_f64(d, max_abs);
  const uint64x2_t is_zero = vcltq_f64(d, zero_cut);
  all_ok = vandq_u64(all_ok, vorrq_u64(ok, is_zero));
  const float64x2_t y = lse_exp_tab_f64x2(vbslq_f64(ok, d, zero));
  return vbslq_f64(is_zero, zero, y);
}
#endif

STANLI_BLOCK_NOINLINE inline double short_lse_row_n4_slow(const double* x,
                                                          double m) noexcept {
  double s = 0.0;
  for (int64_t k = 0; k < 4; ++k) s += lse_exp(x[k] - m);
  return m + std::log(s);
}

STANLI_BLOCK_NOINLINE inline double short_lse_row_other(const double* x,
                                                        int64_t n) noexcept {
  if (n == 0) return -std::numeric_limits<double>::infinity();
  double m = x[0];
  for (int64_t k = 1; k < n; ++k)
    if (x[k] > m) m = x[k];
  if (!std::isfinite(m)) [[unlikely]]
    return short_lse_nonfinite(x, n, m);
  if (n == 2) return m + std::log1p(lse_exp((x[1] > x[0] ? x[0] : x[1]) - m));
#if defined(__aarch64__) || defined(_M_ARM64)
  if (n >= 3) {
    alignas(16) double ev[kShortLseMaxLen];
    const float64x2_t mv = vdupq_n_f64(m);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    int64_t k = 0;
    for (; k + 2 <= n; k += 2) {
      const float64x2_t dk = vsubq_f64(vld1q_f64(x + k), mv);
      vst1q_f64(ev + k, lse_exp_f64x2_checked(dk, all_ok));
    }
    if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0)
        [[likely]] {
      if (k < n) ev[k] = lse_exp(x[k] - m);
      double s = 0.0;
      for (int64_t j = 0; j < n; ++j) s += ev[j];
      return m + std::log(s);
    }
  }
#endif
  double s = 0;
  for (int64_t k = 0; k < n; ++k) s += lse_exp(x[k] - m);
  return m + std::log(s);
}

STANLI_BLOCK_NOINLINE inline void short_lse_row_pullback_n4_slow(
    const double* x, double y, double t, double* c) noexcept {
  for (int64_t k = 0; k < 4; ++k) c[k] += t * lse_exp(x[k] - y);
}

STANLI_BLOCK_NOINLINE inline void short_lse_row_pullback_other(
    const double* x, int64_t n, double y, double t, double* c) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  if (n >= 2) {
    alignas(16) double ev[kShortLseMaxLen];
    const float64x2_t yv = vdupq_n_f64(y);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    int64_t k = 0;
    for (; k + 2 <= n; k += 2) {
      const float64x2_t dk = vsubq_f64(vld1q_f64(x + k), yv);
      vst1q_f64(ev + k, lse_exp_f64x2_checked(dk, all_ok));
    }
    if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0)
        [[likely]] {
      if (k < n) ev[k] = lse_exp(x[k] - y);
      for (int64_t j = 0; j < n; ++j) c[j] += t * ev[j];
      return;
    }
  }
#endif
  for (int64_t k = 0; k < n; ++k) c[k] += t * lse_exp(x[k] - y);
}

// The short log_sum_exp of one row x[0, n), n <= kShortLseMaxLen.
inline double short_lse_row(const double* x, int64_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  if (n == 4) {
    const float64x2_t v0 = vld1q_f64(x);
    const float64x2_t v1 = vld1q_f64(x + 2);
    // Preserve exact left-to-right max selection order (including NaN in x[0]).
    double m = vgetq_lane_f64(v0, 0);
    const double x1 = vgetq_lane_f64(v0, 1);
    const double x2 = vgetq_lane_f64(v1, 0);
    const double x3 = vgetq_lane_f64(v1, 1);
    if (x1 > m) m = x1;
    if (x2 > m) m = x2;
    if (x3 > m) m = x3;
    if (!std::isfinite(m)) [[unlikely]]
      return short_lse_nonfinite(x, 4, m);
    const float64x2_t mv = vdupq_n_f64(m);
    const float64x2_t d0 = vsubq_f64(v0, mv);
    const float64x2_t d1 = vsubq_f64(v1, mv);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    const float64x2_t e0 = lse_exp_f64x2_checked(d0, all_ok);
    const float64x2_t e1 = lse_exp_f64x2_checked(d1, all_ok);
    if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0)
        [[likely]] {
      // Preserve exact ascending left-to-right sum order.
      double s = vgetq_lane_f64(e0, 0);
      s += vgetq_lane_f64(e0, 1);
      s += vgetq_lane_f64(e1, 0);
      s += vgetq_lane_f64(e1, 1);
      return m + std::log(s);
    }
    return short_lse_row_n4_slow(x, m);
  }
#endif
  return short_lse_row_other(x, n);
}

// Its pullback: c[k] += t * exp(x[k] - y), k in [0, n).
inline void short_lse_row_pullback(const double* x, int64_t n, double y,
                                   double t, double* c) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  if (n == 4) {
    const float64x2_t yv = vdupq_n_f64(y);
    const float64x2_t tv = vdupq_n_f64(t);
    const float64x2_t d0 = vsubq_f64(vld1q_f64(x), yv);
    const float64x2_t d1 = vsubq_f64(vld1q_f64(x + 2), yv);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    const float64x2_t e0 = lse_exp_f64x2_checked(d0, all_ok);
    const float64x2_t e1 = lse_exp_f64x2_checked(d1, all_ok);
    if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0)
        [[likely]] {
      const float64x2_t c0 = vaddq_f64(vld1q_f64(c), vmulq_f64(tv, e0));
      const float64x2_t c1 = vaddq_f64(vld1q_f64(c + 2), vmulq_f64(tv, e1));
      vst1q_f64(c, c0);
      vst1q_f64(c + 2, c1);
      return;
    }
    short_lse_row_pullback_n4_slow(x, y, t, c);
    return;
  }
#endif
  short_lse_row_pullback_other(x, n, y, t, c);
}

// out[r] = short_lse_row(x + r * rs, K) for r in [0, R), K <=
// kShortLseMaxLen, with the exponentials of a tile of rows in one
// vectorized loop.
inline void short_lse_rows(const double* x, int64_t rs, int64_t K, int64_t R,
                           double* out) noexcept {
  constexpr int64_t kT = kShortLseTileRows;
  if (K <= 1) {
    for (int64_t r = 0; r < R; ++r) out[r] = short_lse_row(x + r * rs, K);
    return;
  }
  alignas(64) double m[kT], d[kT * kShortLseMaxLen], e[kT * kShortLseMaxLen];
  for (int64_t r0 = 0; r0 < R; r0 += kT) {
    const int64_t n = R - r0 < kT ? R - r0 : kT;
    const double* xt = x + r0 * rs;
    for (int64_t r = 0; r < n; ++r) {
      const double* row = xt + r * rs;
      double mr = row[0];
      for (int64_t k = 1; k < K; ++k)
        if (row[k] > mr) mr = row[k];
      m[r] = mr;
      for (int64_t k = 0; k < K; ++k) d[r * K + k] = row[k] - mr;
    }
    lse_exp_lanes(d, e, n * K);
    for (int64_t r = 0; r < n; ++r) {
      const double* row = xt + r * rs;
      const double mr = m[r];
      if (!std::isfinite(mr)) [[unlikely]] {
        out[r0 + r] = short_lse_nonfinite(row, K, mr);
      } else if (K == 2) {
        out[r0 + r] = mr + std::log1p(e[r * 2 + (row[1] > row[0] ? 0 : 1)]);
      } else {
        double s = 0;
        for (int64_t k = 0; k < K; ++k) s += e[r * K + k];
        out[r0 + r] = mr + std::log(s);
      }
    }
  }
}

// short_lse_row_pullback(x + r * rs, K, y[r], t[r], c + r * rs) for r in
// [0, R), K <= kShortLseMaxLen, with the exponentials of a tile of rows in
// one vectorized loop.
inline void short_lse_rows_pullback(const double* x, int64_t rs, int64_t K,
                                    int64_t R, const double* y, const double* t,
                                    double* c) noexcept {
  constexpr int64_t kT = kShortLseTileRows;
  alignas(64) double d[kT * kShortLseMaxLen], e[kT * kShortLseMaxLen];
  for (int64_t r0 = 0; r0 < R; r0 += kT) {
    const int64_t n = R - r0 < kT ? R - r0 : kT;
    const double* xt = x + r0 * rs;
    for (int64_t r = 0; r < n; ++r)
      for (int64_t k = 0; k < K; ++k) d[r * K + k] = xt[r * rs + k] - y[r0 + r];
    lse_exp_lanes(d, e, n * K);
    double* ct = c + r0 * rs;
    for (int64_t r = 0; r < n; ++r) {
      const double tr = t[r0 + r];
      for (int64_t k = 0; k < K; ++k) ct[r * rs + k] += tr * e[r * K + k];
    }
  }
}

}  // namespace ir
}  // namespace stanli

#endif
