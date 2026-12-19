// The short log_sum_exp: log_sum_exp of n <= kShortLogSumExp (8) elements
// (stanlir_ops_gen.hpp), over one row or over many rows at once.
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

// The short log_sum_exp of one row x[0, n), n <= kShortLseMaxLen.
inline double short_lse_row(const double* x, int64_t n) noexcept {
  if (n == 0) return -std::numeric_limits<double>::infinity();
  double m = x[0];
  for (int64_t k = 1; k < n; ++k)
    if (x[k] > m) m = x[k];
  if (!std::isfinite(m)) [[unlikely]]
    return short_lse_nonfinite(x, n, m);
  if (n == 2) return m + std::log1p(lse_exp((x[1] > x[0] ? x[0] : x[1]) - m));
  double s = 0;
  for (int64_t k = 0; k < n; ++k) s += lse_exp(x[k] - m);
  return m + std::log(s);
}

// Its pullback: c[k] += t * exp(x[k] - y), k in [0, n).
inline void short_lse_row_pullback(const double* x, int64_t n, double y,
                                   double t, double* c) noexcept {
  for (int64_t k = 0; k < n; ++k) c[k] += t * lse_exp(x[k] - y);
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
