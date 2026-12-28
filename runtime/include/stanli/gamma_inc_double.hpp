// Pure-double regularized incomplete gamma functions (P, Q), their parameter
// derivatives (dP/da, dQ/da), and combined helpers for poisson_lcdf,
// poisson_lccdf, gamma_lcdf, and gamma_lccdf.
//
// Zero Eigen, Boost, or Stan Math headers: reuses block_math_special.hpp.
// Extreme asymptotic / deep-underflow / near-pole corners return false from
// the try_* helpers so callers fall back cleanly to Stan Math / Boost without
// losing accuracy.
#ifndef STANLI_GAMMA_INC_DOUBLE_HPP
#define STANLI_GAMMA_INC_DOUBLE_HPP

#include <stanli/block_math_special.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace stanli {
namespace gamma_inc {

using block_math::Dd;
using block_math::dd_add;
using block_math::dd_div_scalar;
using block_math::dd_mul;
using block_math::quick_two_sum;
using block_math::two_prod;
using block_math::two_sum;

// High/low log(y) (~90+ bits) for finite normal y > 0 via bit-exact reduction
// y = m * 2^k with m in [sqrt(2)/2, sqrt(2)) and atanh series in s=(m-1)/(m+1).
inline Dd dd_log_normal(double y) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  if (y >= veclift::math_tables::kMinNorm &&
      y <= veclift::math_tables::kMaxNorm &&
      std::fabs(y - 1.0) >= veclift::math_tables::kPowOneDelta) {
    return block_math::log_dd_pow_lane(y);
  }
  constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
  constexpr double kLn2Lo = 0x1.abc9e3b39803fp-56;
  const uint64_t ix = block_math::double_bits(y);
  const int64_t k =
      static_cast<int64_t>((ix + veclift::math_tables::kLogMagic) >> 52) - 1023;
  const double m =
      block_math::bits_double(ix - (static_cast<uint64_t>(k) << 52));
  const double num = m - 1.0;  // exact by Sterbenz
  const Dd den = two_sum(m, 1.0);
  const double inv_den = 1.0 / den.hi;
  const double s1 = num * inv_den;
  const Dd sp = dd_mul({s1, 0.0}, den);
  const Dd srem = dd_add({num, 0.0}, {-sp.hi, -sp.lo});
  const Dd s = quick_two_sum(s1, (srem.hi + srem.lo) * inv_den);
  const Dd t = dd_mul(s, s);
  const double th = t.hi;
  // Series 1 + t/3 + t^2/5 + ... (|s| <= 0.172, t <= 0.0296).
  // Keep 1/3 and 1/5 in double-double; higher terms fit in double for >75 bits.
  const double high =
      1.0 / 7.0 +
      th * (1.0 / 9.0 +
            th * (1.0 / 11.0 +
                  th * (1.0 / 13.0 +
                        th * (1.0 / 15.0 +
                              th * (1.0 / 17.0 +
                                    th * (1.0 / 19.0 + th * (1.0 / 21.0)))))));
  constexpr Dd kInv3 = {0x1.5555555555555p-2, 0x1.5555555555555p-56};
  constexpr Dd kInv5 = {0x1.999999999999ap-3, -0x1.999999999999ap-57};
  Dd acc = dd_add(kInv5, {th * high, 0.0});
  acc = dd_add(kInv3, dd_mul(t, acc));
  acc = dd_add({1.0, 0.0}, dd_mul(t, acc));
  const Dd log_m = dd_mul({2.0 * s.hi, 2.0 * s.lo}, acc);
  const Dd dk = {static_cast<double>(k), 0.0};
  const Dd kln2 = dd_mul(dk, {kLn2Hi, kLn2Lo});
  return dd_add(kln2, log_m);
}

// High/low log(1 + u) - u for |u| <= 0.25 without cancellation near u = 0:
// with s = u / (2 + u), log(1+u) - u = -u^2 / (2+u) + 2 s^3 sum_{k>=1}
// s^{2k-2} / (2k+1).
inline Dd log1pm_small_dd(Dd u) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const Dd two_p_u = dd_add({2.0, 0.0}, u);
  // s = u / (2 + u) in double-double using a single reciprocal.
  const double inv_2pu = 1.0 / two_p_u.hi;
  const double s1 = u.hi * inv_2pu;
  const Dd prod = dd_mul({s1, 0.0}, two_p_u);
  const Dd rem = dd_add(u, {-prod.hi, -prod.lo});
  const Dd s = quick_two_sum(s1, (rem.hi + rem.lo) * inv_2pu);
  const Dd u2 = dd_mul(u, u);
  const Dd p_inv = two_prod(u2.hi, inv_2pu);
  const double q_lead = p_inv.hi;
  // Refine -u^2 / (2 + u)
  const Dd q_prod = dd_mul({q_lead, 0.0}, two_p_u);
  const Dd q_rem = dd_add(u2, {-q_prod.hi, -q_prod.lo});
  const Dd lead = quick_two_sum(-q_lead, -(q_rem.hi + q_rem.lo) * inv_2pu);

  // Series 2 s^3 * (1/3 + s^2/5 + s^4/7 + ...). Since |u| <= 0.25, |s| <= 1/7,
  // s^2 <= 0.0205, so 9 terms reach < 1e-18 of the tail (~1e-21 abs).
  const Dd s2 = dd_mul(s, s);
  const Dd s3 = dd_mul(s2, s);
  const double z = s2.hi;
  const double poly =
      1.0 / 3.0 +
      z * (1.0 / 5.0 +
           z * (1.0 / 7.0 +
                z * (1.0 / 9.0 +
                     z * (1.0 / 11.0 +
                          z * (1.0 / 13.0 +
                               z * (1.0 / 15.0 +
                                    z * (1.0 / 17.0 + z * (1.0 / 19.0))))))));
  const Dd tail = dd_mul({2.0 * s3.hi, 2.0 * s3.lo}, {poly, 0.0});
  return dd_add(lead, tail);
}

// Evaluates exp(e_hi + e_lo) for e_hi + e_lo in [-700, 700] with |e_lo| small
// (<= 1 ULP). Uses block_math::exp_tab on e_hi multiplied by (1 + e_lo).
STANLI_BLOCK_ALWAYS_INLINE double exp_dd_normal(double e_hi,
                                                double e_lo) noexcept {
  const double base = block_math::exp_tab(e_hi);
  return block_math::madd(base, e_lo, base);
}

// Computes log_prefix = log(x^a e^{-x} / Gamma(a)) and prefix = exp(log_prefix)
// accurately for finite a > 0, x > 0.
//
// For a >= 8, uses Stirling's exact quotient:
//   x^a e^{-x} / Gamma(a) = sqrt(a / (2*pi)) * exp(a * (log(x/a) - (x-a)/a) -
//   S(a))
// which completely avoids the massive cancellation of a*log(x) - x - lgamma(a).
// Returns false when the fast path cannot guarantee full precision (e.g.
// extreme subnormal underflow or |E| out of normal range).
template <bool NeedLogPrefix = true>
inline bool try_gamma_prefix_impl(double a, double x, double& prefix,
                                  double& log_prefix) noexcept {
  constexpr double kInvSqrtTwoPi = 0.39894228040143267793994605993438;
  constexpr double kHalfLogTwoPi = 0.91893853320467274178032973640562;
  if (!(a > 0.0 && x > 0.0 && std::isfinite(a) && std::isfinite(x))) {
    return false;
  }
  if (a >= 8.0) {
    if (a > 1e8) return false;
    const double ratio = x / a;
    if (!(ratio > 0.0 && std::isfinite(ratio))) return false;
    Dd log1pm;
    if (std::fabs(x - a) <= 0.25 * a) {
      const Dd u = dd_div_scalar(x - a, a);
      log1pm = log1pm_small_dd(u);
    } else {
      const Dd r = dd_div_scalar(x, a);
      if (!(r.hi >= std::numeric_limits<double>::min() &&
            std::isfinite(r.hi))) {
        return false;
      }
      const Dd lr = dd_add(dd_log_normal(r.hi), {r.lo / r.hi, 0.0});
      const Dd u = dd_add(r, {-1.0, 0.0});
      log1pm = dd_add(lr, {-u.hi, -u.lo});
    }
    double stir = block_math::lbeta_stirling_diff(a);
    if (a < 12.0) {
      const double inv_a = 1.0 / a;
      const double z = inv_a * inv_a;
      const double z6 = (z * z * z) * (z * z * z);
      // B_14 is already included in lbeta_stirling_diff; add only B_16 here.
      stir -= 0.02955065359477124183 * (z * z6) * inv_a;
    }
    const Dd a_log = dd_mul({a, 0.0}, log1pm);
    const Dd e = dd_add(a_log, {-stir, 0.0});
    if (e.hi < -695.0 || e.hi > 695.0 || !std::isfinite(e.hi)) {
      return false;
    }
    const double sq = std::sqrt(a) * kInvSqrtTwoPi;
    prefix = sq * exp_dd_normal(e.hi, e.lo);
    if constexpr (NeedLogPrefix) {
      log_prefix =
          0.5 * block_math::log_scalar(a) - kHalfLogTwoPi + (e.hi + e.lo);
      return prefix > 0.0 && std::isfinite(prefix) && std::isfinite(log_prefix);
    } else {
      return prefix > 0.0 && std::isfinite(prefix);
    }
  }
  // Small/moderate a in (0, 12): double-double log(x) avoids cancellation
  // when x is moderate (up to ~650).
  if (a < 1e-6 || x < std::numeric_limits<double>::min() || x > 650.0) {
    return false;
  }
  const Dd lx = dd_log_normal(x);
  const Dd ax = dd_mul({a, 0.0}, lx);
  const double lg = block_math::lgamma_scalar(a);
  const Dd e = dd_add(dd_add(ax, {-x, 0.0}), {-lg, 0.0});
  if (e.hi < -695.0 || e.hi > 695.0 || !std::isfinite(e.hi)) {
    return false;
  }
  prefix = exp_dd_normal(e.hi, e.lo);
  if constexpr (NeedLogPrefix) {
    log_prefix = e.hi + e.lo;
    return prefix > 0.0 && std::isfinite(prefix) && std::isfinite(log_prefix);
  } else {
    return prefix > 0.0 && std::isfinite(prefix);
  }
}

STANLI_BLOCK_ALWAYS_INLINE bool try_gamma_prefix(double a, double x,
                                                 double& prefix,
                                                 double& log_prefix) noexcept {
  return try_gamma_prefix_impl<true>(a, x, prefix, log_prefix);
}

// Evaluates the lower incomplete gamma series factor:
//   S(a, x) = (1/a) * sum_{n=0}^{inf} x^n / ((a+1)...(a+n))
// so that P(a, x) = prefix(a, x) * S(a, x).
// Returns false if max_iter is exceeded or non-finite.
inline bool try_lower_gamma_series(double a, double x, double& sum_out,
                                   int max_iter = 500) noexcept {
  double term = 1.0 / a;
  double sum = term;
  double comp = 0.0;
  constexpr double kEps = 2.2204460492503131e-16;  // 2^-52
  // Batch four terms per division when overflow-safe to cut serial fdiv
  // latency on the common regime (e.g. a < 1e30, x < 1e30).
  if (a < 1e30 && x < 1e30) {
    const double x2 = x * x;
    const double x3 = x2 * x;
    const double x4 = x2 * x2;
    int n = 1;
    for (; n + 3 <= max_iter; n += 4) {
      const double d0 = a + static_cast<double>(n);
      const double d1 = d0 + 1.0;
      const double d2 = d0 + 2.0;
      const double d3 = d0 + 3.0;
      const double d01 = d0 * d1;
      const double d23 = d2 * d3;
      const double inv = 1.0 / (d01 * d23);
      // t_1 = term*x/d0, t_2 = term*x^2/d01, t_3 = term*x^3/(d01*d2),
      // t_4 = term*x^4/(d01*d23).
      const double num = term * (d23 * (x * d1 + x2) + x3 * d3 + x4);
      const double add = num * inv;
      term = (term * x4) * inv;
      if (!std::isfinite(add) || !std::isfinite(term)) return false;
      const double y = add - comp;
      const double u = sum + y;
      comp = (u - sum) - y;
      sum = u;
      if (term <= sum * kEps && d3 > x) {
        sum_out = sum;
        return std::isfinite(sum);
      }
    }
    if (n <= max_iter) {
      for (; n <= max_iter; ++n) {
        const double an = a + static_cast<double>(n);
        term *= x / an;
        const double y = term - comp;
        const double u = sum + y;
        comp = (u - sum) - y;
        sum = u;
        if (term <= sum * kEps && an > x) {
          sum_out = sum;
          return std::isfinite(sum);
        }
      }
    }
    return false;
  }
  // Pair two terms per division when overflow-safe to halve serial fdiv
  // latency on moderate-large regimes (e.g. a <= 1e60, x <= 1e60).
  if (a < 1e60 && x < 1e60) {
    const double x2 = x * x;
    int n = 1;
    for (; n + 1 <= max_iter; n += 2) {
      const double d0 = a + static_cast<double>(n);
      const double d1 = d0 + 1.0;
      const double inv = 1.0 / (d0 * d1);
      const double num = (term * x) * (d1 + x);
      const double add = num * inv;
      term = (term * x2) * inv;
      const double y = add - comp;
      const double u = sum + y;
      comp = (u - sum) - y;
      sum = u;
      if (term <= sum * kEps && d1 > x) {
        sum_out = sum;
        return std::isfinite(sum);
      }
    }
    return false;
  }
  for (int n = 1; n <= max_iter; ++n) {
    const double an = a + static_cast<double>(n);
    term *= x / an;
    const double y = term - comp;
    const double u = sum + y;
    comp = (u - sum) - y;
    sum = u;
    if (term <= sum * kEps && an > x) {
      sum_out = sum;
      return std::isfinite(sum);
    }
  }
  return false;
}

// Evaluates the upper incomplete gamma continued fraction factor:
//   C(a, x) = 1 / (x + 1 - a - 1(1-a) / (x + 3 - a - 2(2-a) / (...)))
// so that Q(a, x) = prefix(a, x) * C(a, x).
// Uses modified Lentz's algorithm. Returns false if max_iter is exceeded or
// non-finite.
inline bool try_upper_gamma_cf(double a, double x, double& cf_out,
                               int max_iter = 500) noexcept {
  constexpr double kTiny = 1e-30;
  constexpr double kEps = 2.2204460492503131e-16;
  const double b0 = x + 1.0 - a;
  double f = (std::fabs(b0) < kTiny) ? kTiny : b0;
  double C = f;
  double D = 0.0;
  for (int i = 1; i <= max_iter; ++i) {
    const double di = static_cast<double>(i);
    const double ak = di * (a - di);
    const double bk = b0 + 2.0 * di;
    D = bk + ak * D;
    if (std::fabs(D) < kTiny) D = kTiny;
    C = bk + ak / C;
    if (std::fabs(C) < kTiny) C = kTiny;
    D = 1.0 / D;
    const double delta = C * D;
    f *= delta;
    if (std::fabs(delta - 1.0) <= kEps) {
      cf_out = 1.0 / f;
      return cf_out > 0.0 && std::isfinite(cf_out);
    }
  }
  return false;
}

// Evaluates the upper incomplete gamma CF AND its logarithmic derivative
//   g_cf = d/da log(C(a, x)) = C'(a, x) / C(a, x)
// in one pass using forward-mode dual numbers.
// Returns false if any denominator hits the tiny clamp, max_iter is exceeded,
// or any result is non-finite.
STANLI_BLOCK_NOINLINE inline bool try_upper_gamma_cf_with_grad(
    double a, double x, double& cf_out, double& dlog_cf_da,
    int max_iter = 500) noexcept {
  constexpr double kTiny = 1e-24;
  constexpr double kEps = 2.2204460492503131e-16;
  const double b0 = x + 1.0 - a;
  if (std::fabs(b0) < kTiny) return false;
  double f = b0;
  double inv_C = 1.0 / b0;
  double gC = -inv_C;  // dC / C
  double D = 0.0;
  double gD = 0.0;  // dD / D
  double g = gC;    // f' / f
  for (int i = 1; i <= max_iter; ++i) {
    const double di = static_cast<double>(i);
    const double ak = di * (a - di);
    const double bk = b0 + 2.0 * di;
    const double den = bk + ak * D;
    const double new_C = bk + ak * inv_C;
    if (std::fabs(den) < kTiny || std::fabs(new_C) < kTiny) return false;
    const double dden = -1.0 + (di + ak * gD) * D;
    const double new_dC = -1.0 + (di - ak * gC) * inv_C;
    // Issue 1/den and 1/new_C independently (no cross-dependency) and reuse
    // 1/new_C next step, removing the 3rd division ddelta/delta entirely.
    const double new_D = 1.0 / den;
    const double new_inv_C = 1.0 / new_C;
    const double new_gD = -dden * new_D;
    const double new_gC = new_dC * new_inv_C;
    const double delta = new_C * new_D;
    const double dlog_delta = new_gC + new_gD;
    D = new_D;
    gD = new_gD;
    inv_C = new_inv_C;
    gC = new_gC;
    f *= delta;
    g += dlog_delta;
    if (std::fabs(delta - 1.0) <= kEps &&
        std::fabs(delta * dlog_delta) <= kEps * (1.0 + std::fabs(g))) {
      cf_out = 1.0 / f;
      dlog_cf_da = -g;
      return cf_out > 0.0 && std::isfinite(cf_out) && std::isfinite(dlog_cf_da);
    }
  }
  return false;
}

// Computes P(a, x) and optionally dP(a, x)/da simultaneously using the lower
// power series in a SINGLE loop (no exp/log1p per term!).
// Returns false outside the fast accurate regime so the caller falls back to
// Stan Math / Boost.
STANLI_BLOCK_NOINLINE inline bool try_gamma_p_series_with_grad(
    double a, double x, double prefix, double log_x, double& p_out,
    double& dp_da_out, int max_iter = 500) noexcept {
  double t = prefix / a;
  if (!(t > 0.0 && std::isfinite(t))) return false;
  // psi(a + 1) = digamma(a + 1).
  double d = log_x - block_math::digamma_scalar(a + 1.0);
  double sum_t = t;
  double comp_t = 0.0;
  double sum_d = t * d;
  double comp_d = 0.0;
  constexpr double kEps = 2.2204460492503131e-16;
  constexpr double kGradEps = 2.2204460492503131e-15;
  for (int n = 1; n <= max_iter; ++n) {
    const double an = a + static_cast<double>(n);
    const double inv_an = 1.0 / an;
    t *= x * inv_an;
    d -= inv_an;
    const double yt = t - comp_t;
    const double ut = sum_t + yt;
    comp_t = (ut - sum_t) - yt;
    sum_t = ut;
    const double td = t * d;
    const double yd = td - comp_d;
    const double ud = sum_d + yd;
    comp_d = (ud - sum_d) - yd;
    sum_d = ud;
    if (an > x && t <= kEps * sum_t &&
        std::fabs(td) <= kGradEps * (std::fabs(sum_d) + sum_t)) {
      if (!std::isfinite(sum_t) || !std::isfinite(sum_d)) return false;
      p_out = sum_t;
      dp_da_out = sum_d;
      return true;
    }
  }
  return false;
}

// Fast pure-double gamma_p(a, x) for finite a > 0, x >= 0.
// Returns false when falling back to Stan Math / Boost is safer.
STANLI_BLOCK_ALWAYS_INLINE bool try_gamma_p(double a, double x,
                                            double& p_out) noexcept {
  if (!(a > 0.0 && x >= 0.0 && std::isfinite(a) && std::isfinite(x))) {
    return false;
  }
  if (x == 0.0) {
    p_out = 0.0;
    return true;
  }
  // Large-a near x == a uses Temme expansion in Boost; avoid slow series/CF.
  if (a > 250.0 && x > 0.7 * a && x < 1.3 * a) return false;

  double prefix, log_prefix_unused;
  if (!try_gamma_prefix_impl<false>(a, x, prefix, log_prefix_unused))
    return false;

  if (x < a + 1.0) {
    double s;
    if (!try_lower_gamma_series(a, x, s)) return false;
    const double p = prefix * s;
    if (!(p >= 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    p_out = p;
    return true;
  }
  double cf;
  if (!try_upper_gamma_cf(a, x, cf)) return false;
  const double q = prefix * cf;
  if (!(q >= 0.0 && q <= 1.0 && std::isfinite(q))) return false;
  // Avoid cancellation in 1 - q when q is close to 1.
  if (q > 0.5) {
    double s;
    if (!try_lower_gamma_series(a, x, s)) return false;
    const double p = prefix * s;
    if (!(p >= 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    p_out = p;
    return true;
  }
  p_out = 1.0 - q;
  return true;
}

// Fast pure-double gamma_q(a, x) for finite a > 0, x >= 0.
// Returns false when falling back to Stan Math / Boost is safer.
STANLI_BLOCK_ALWAYS_INLINE bool try_gamma_q(double a, double x,
                                            double& q_out) noexcept {
  if (!(a > 0.0 && x >= 0.0 && std::isfinite(a) && std::isfinite(x))) {
    return false;
  }
  if (x == 0.0) {
    q_out = 1.0;
    return true;
  }
  if (a > 250.0 && x > 0.7 * a && x < 1.3 * a) return false;

  double prefix, log_prefix_unused;
  if (!try_gamma_prefix_impl<false>(a, x, prefix, log_prefix_unused))
    return false;

  if (x < a + 1.0) {
    double s;
    if (!try_lower_gamma_series(a, x, s)) return false;
    const double p = prefix * s;
    if (!(p >= 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    // Stay on the strictly-positive lower series until p is near 1: the upper
    // CF alternates for x < a and loses precision (and iterations) when p is
    // only moderately above 0.5.
    if (p > 0.9) {
      double cf;
      if (!try_upper_gamma_cf(a, x, cf)) return false;
      const double q = prefix * cf;
      if (!(q >= 0.0 && q <= 1.0 && std::isfinite(q))) return false;
      q_out = q;
      return true;
    }
    q_out = 1.0 - p;
    return true;
  }
  double cf;
  if (!try_upper_gamma_cf(a, x, cf)) return false;
  const double q = prefix * cf;
  if (!(q >= 0.0 && q <= 1.0 && std::isfinite(q))) return false;
  q_out = q;
  return true;
}

// Combined pure-double (P, dP/da, prefix, optional log_P) for gamma_lcdf and
// GammaPRule. Computes log_P via log1p(-Q) when Q <= 0.5 (including small-a
// where x < a + 1 yet P is near 1) to avoid cancellation. Returns false if
// the fast path cannot handle (a, x) accurately.
inline bool try_gamma_p_with_grad_a(double a, double x, bool need_grad_a,
                                    double& p_out, double& dp_da_out,
                                    double& prefix_out,
                                    double* log_p_out = nullptr) noexcept {
  if (!(a > 0.0 && x > 0.0 && std::isfinite(a) && std::isfinite(x))) {
    return false;
  }
  if (a > 250.0 && x > 0.7 * a && x < 1.3 * a) return false;

  double prefix, log_prefix_unused;
  if (!try_gamma_prefix_impl<false>(a, x, prefix, log_prefix_unused))
    return false;
  prefix_out = prefix;

  auto finish_from_q = [&](double q, double dq, bool use_log1p) -> bool {
    if (!(q >= 0.0 && q <= 0.5 && std::isfinite(q))) return false;
    p_out = 1.0 - q;
    if (log_p_out) {
      *log_p_out = use_log1p ? block_math::log1p_scalar(-q)
                             : block_math::log_scalar(p_out);
    }
    dp_da_out = -dq;
    return !need_grad_a || std::isfinite(dp_da_out);
  };

  if (x < a + 1.0) {
    if (!need_grad_a) {
      double s;
      if (!try_lower_gamma_series(a, x, s)) return false;
      const double p = prefix * s;
      if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
      if (p > 0.9) {
        double cf;
        if (!try_upper_gamma_cf(a, x, cf)) return false;
        return finish_from_q(prefix * cf, 0.0, true);
      }
      p_out = p;
      if (log_p_out) *log_p_out = block_math::log_scalar(p);
      dp_da_out = 0.0;
      return true;
    }
    const double log_x = block_math::log_scalar(x);
    double p, dp;
    if (!try_gamma_p_series_with_grad(a, x, prefix, log_x, p, dp)) return false;
    if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    if (p > 0.9) {
      double cf, dlog_cf;
      if (!try_upper_gamma_cf_with_grad(a, x, cf, dlog_cf)) return false;
      const double q = prefix * cf;
      const double dq = q * ((log_x - block_math::digamma_scalar(a)) + dlog_cf);
      if (!std::isfinite(dq)) return false;
      return finish_from_q(q, dq, true);
    }
    p_out = p;
    if (log_p_out) *log_p_out = block_math::log_scalar(p);
    dp_da_out = dp;
    return true;
  }
  if (!need_grad_a) {
    double cf;
    if (!try_upper_gamma_cf(a, x, cf)) return false;
    const double q = prefix * cf;
    if (!(q >= 0.0 && q < 1.0 && std::isfinite(q))) return false;
    if (q > 0.5) {
      double s;
      if (!try_lower_gamma_series(a, x, s)) return false;
      const double p = prefix * s;
      if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
      p_out = p;
      if (log_p_out) *log_p_out = block_math::log_scalar(p);
      dp_da_out = 0.0;
      return true;
    }
    // Match stan::math::gamma_lcdf's log(1 - q) rounding in the x >= a + 1
    // regime so ill-conditioned log_diff_exp callers (e.g.
    // epinow2_estimate_infections) match CmdStan within 1e-9.
    return finish_from_q(q, 0.0, false);
  }
  double cf, dlog_cf;
  if (!try_upper_gamma_cf_with_grad(a, x, cf, dlog_cf)) return false;
  const double q = prefix * cf;
  if (!(q >= 0.0 && q < 1.0 && std::isfinite(q))) return false;
  const double log_x = block_math::log_scalar(x);
  const double dlog_q = (log_x - block_math::digamma_scalar(a)) + dlog_cf;
  const double dq = q * dlog_q;
  if (!std::isfinite(dq)) return false;
  if (q > 0.5) {
    double s;
    if (!try_lower_gamma_series(a, x, s)) return false;
    const double p = prefix * s;
    if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    p_out = p;
    if (log_p_out) *log_p_out = block_math::log_scalar(p);
    dp_da_out = -dq;
    return true;
  }
  return finish_from_q(q, dq, false);
}

// Combined pure-double (log_Q, d/da log_Q, hazard_factor = f/Q) for
// gamma_lccdf. Returns false when falling back to Stan Math is safer.
inline bool try_log_gamma_q_with_grad(double a, double x, bool need_grad_a,
                                      double& log_q_out, double& dlog_q_da_out,
                                      double& q_inv_prefix_out) noexcept {
  if (!(a > 0.0 && x > 0.0 && std::isfinite(a) && std::isfinite(x))) {
    return false;
  }
  if (a > 250.0 && x > 0.7 * a && x < 1.3 * a) return false;

  double prefix, log_prefix;
  if (!try_gamma_prefix(a, x, prefix, log_prefix)) return false;

  if (x >= a + 1.0) {
    if (!need_grad_a) {
      double cf;
      if (!try_upper_gamma_cf(a, x, cf)) return false;
      log_q_out = log_prefix + block_math::log_scalar(cf);
      dlog_q_da_out = 0.0;
      q_inv_prefix_out = 1.0 / cf;
      return std::isfinite(log_q_out) && std::isfinite(q_inv_prefix_out);
    }
    double cf, dlog_cf;
    if (!try_upper_gamma_cf_with_grad(a, x, cf, dlog_cf)) return false;
    log_q_out = log_prefix + block_math::log_scalar(cf);
    const double log_x = block_math::log_scalar(x);
    dlog_q_da_out = (log_x - block_math::digamma_scalar(a)) + dlog_cf;
    q_inv_prefix_out = 1.0 / cf;
    return std::isfinite(log_q_out) && std::isfinite(dlog_q_da_out) &&
           std::isfinite(q_inv_prefix_out);
  }
  if (!need_grad_a) {
    double s;
    if (!try_lower_gamma_series(a, x, s)) return false;
    const double p = prefix * s;
    if (!(p >= 0.0 && p < 1.0 && std::isfinite(p))) return false;
    if (p > 0.9) {
      double cf;
      if (!try_upper_gamma_cf(a, x, cf)) return false;
      log_q_out = log_prefix + block_math::log_scalar(cf);
      dlog_q_da_out = 0.0;
      q_inv_prefix_out = 1.0 / cf;
      return std::isfinite(log_q_out) && std::isfinite(q_inv_prefix_out);
    }
    const double q = 1.0 - p;
    if (!(q > 0.0)) return false;
    log_q_out = block_math::log1p_scalar(-p);
    dlog_q_da_out = 0.0;
    q_inv_prefix_out = prefix / q;
    return std::isfinite(log_q_out) && std::isfinite(q_inv_prefix_out);
  }
  const double log_x = block_math::log_scalar(x);
  double p, dp;
  if (!try_gamma_p_series_with_grad(a, x, prefix, log_x, p, dp)) return false;
  if (!(p >= 0.0 && p < 1.0 && std::isfinite(p))) return false;
  if (p > 0.9) {
    double cf, dlog_cf;
    if (!try_upper_gamma_cf_with_grad(a, x, cf, dlog_cf)) return false;
    log_q_out = log_prefix + block_math::log_scalar(cf);
    dlog_q_da_out = (log_x - block_math::digamma_scalar(a)) + dlog_cf;
    q_inv_prefix_out = 1.0 / cf;
    return std::isfinite(log_q_out) && std::isfinite(dlog_q_da_out) &&
           std::isfinite(q_inv_prefix_out);
  }
  const double q = 1.0 - p;
  if (!(q > 0.0)) return false;
  log_q_out = block_math::log1p_scalar(-p);
  dlog_q_da_out = -dp / q;
  q_inv_prefix_out = prefix / q;
  return std::isfinite(log_q_out) && std::isfinite(dlog_q_da_out) &&
         std::isfinite(q_inv_prefix_out);
}

// Shared far-tail shortcut for poisson_lcdf (common in truncated Poisson
// models): when 17 <= n < kLgammaIntTableN - 1, 1e-11 <= lam <= 0.9 * (n + 1)
// (finite), and lp_pmf = n * log(lam) - lam - log(n!) < -45, P(n+1, lam) <
// 3e-20, so Q == 1.0 and log(Q) == 0.0 to double precision without invoking the
// double-double Stirling prefix or power series.
STANLI_BLOCK_ALWAYS_INLINE bool try_poisson_lcdf_far_tail(
    int n, double lam, bool need_grad, double& log_p_out, double& dlam_out,
    const double* lgamma_tbl = nullptr) noexcept {
  if (n < 17 || n >= block_math::kLgammaIntTableN - 1 ||
      !(lam >= 1e-11 && std::isfinite(lam)))
    return false;
  const double nd = static_cast<double>(n);
  if (lam > 0.9 * (nd + 1.0)) return false;
  const double* tbl = lgamma_tbl ? lgamma_tbl : block_math::lgamma_int_table();
  const double lp_pmf =
      nd * std::log(lam) - lam - tbl[static_cast<size_t>(n + 1)];
  if (lp_pmf >= -45.0) return false;
  log_p_out = 0.0;
  if (need_grad) {
    dlam_out = lp_pmf < -750.0 ? 0.0 : -std::exp(lp_pmf);
    if (!std::isfinite(dlam_out)) return false;
  }
  return true;
}

// Combined pure-double (log_Q(n+1, lam), d/dlam log_Q(n+1, lam)) for
// poisson_lcdf with integer n >= 0 and finite lam > 0.
// Returns false on extreme/underflow corners so caller falls back to Stan Math.
STANLI_BLOCK_ALWAYS_INLINE bool try_poisson_lcdf_term(
    int n, double lam, bool need_grad, double& log_p_out,
    double& dlam_out) noexcept {
  if (n < 0 || !(lam > 0.0 && std::isfinite(lam))) return false;
  // Fall back to Stan Math for tiny rates where Boost rounds gamma_q(n+1, lam)
  // to 1.0 (log == 0.0, so 0.0 * Inf == NaN), preserving baseline boundary
  // semantics (e.g. poisson_lcdf(0, denorm_min) == 0.0).
  if (lam < 1e-11) return false;
  if (n == 0) {
    // Q(1, lam) = exp(-lam) => log Q = -lam, d/dlam log Q = -1.
    // Beyond ~700, fall back to Stan Math so exp(-lam) underflow to -inf/NaN
    // matches Boost's gamma_q(1, lam).
    if (lam > 700.0) return false;
    log_p_out = -lam;
    dlam_out = -1.0;
    return true;
  }
  // Small-integer finite Poisson sum Q(n+1, lam) = exp(-lam) * sum_{k=0}^n
  // lam^k / k! avoids log/lgamma/Stirling completely.
  // When Q <= 0.95 (log Q <= -0.05), use log(sum) - lam directly (exp(-lam)
  // cancels in -t / sum). When Q > 0.95, compute the tiny lower tail
  // P(n+1, lam) = exp(-lam) * sum_{k>=n+1} lam^k / k! directly from t =
  // lam^n / n! and take log1p(-P) with zero cancellation.
  if (n <= 16 && lam <= 100.0) {
    static constexpr double kInv[18] = {
        0.0,        1.0,        1.0 / 2.0,  1.0 / 3.0,  1.0 / 4.0,  1.0 / 5.0,
        1.0 / 6.0,  1.0 / 7.0,  1.0 / 8.0,  1.0 / 9.0,  1.0 / 10.0, 1.0 / 11.0,
        1.0 / 12.0, 1.0 / 13.0, 1.0 / 14.0, 1.0 / 15.0, 1.0 / 16.0, 1.0 / 17.0};
    double t = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= n; ++k) {
      t *= lam * kInv[k];
      sum += t;
    }
    const double lp = block_math::log_scalar(sum) - lam;
    if (lp <= -0.05 && std::isfinite(lp)) {
      log_p_out = lp;
      if (need_grad) dlam_out = -t / sum;
      return !need_grad || std::isfinite(dlam_out);
    }
    // Lower tail directly when lam is small/moderate (e.g. lam <= n + 1).
    if (lam <= static_cast<double>(n + 1)) {
      const double pmf_term = t;
      double lt = t * lam * kInv[n + 1];
      double lsum = lt;
      constexpr double kEps = 2.2204460492503131e-16;
      for (int k = n + 2; k <= n + 80; ++k) {
        lt *= lam / static_cast<double>(k);
        lsum += lt;
        if (lt <= lsum * kEps) break;
      }
      const double em = block_math::exp_scalar(-lam);
      const double p = em * lsum;
      if (p >= 0.0 && p < 0.5 && std::isfinite(p)) {
        // Fall back to Stan Math when P(X > n) is tiny so Boost's gamma_q
        // rounding to 1.0 (log == 0.0, Inf * 0.0 == NaN) is preserved.
        if (p < 1e-12 || (1.0 - p) == 1.0) return false;
        log_p_out = block_math::log1p_scalar(-p);
        if (need_grad) dlam_out = -(em * pmf_term) / (1.0 - p);
        return !need_grad || std::isfinite(dlam_out);
      }
    }
  }
  const double a = static_cast<double>(n) + 1.0;
  if (a > 250.0 && lam > 0.7 * a && lam < 1.3 * a) return false;

  if (try_poisson_lcdf_far_tail(n, lam, need_grad, log_p_out, dlam_out))
    return true;

  // Fast tiny-prefix check for small lam << a: when a >= 8 and log(prefix) <
  // -45 with lam <= 0.9 * a, P(a, lam) <= prefix / (a * (1 - lam/a)) < 3e-20,
  // so Q == 1.0 and log(Q) == 0.0 to IEEE-754 double precision.
  double prefix = 0.0, log_prefix = 0.0;
  if (!try_gamma_prefix(a, lam, prefix, log_prefix)) {
    // Deep underflow of prefix when lam << a means Q == 1.0 and pmf == 0.0.
    if (a >= 8.0 && lam >= 1e-6 && lam < 0.5 * a) {
      const double u = (lam - a) / a;
      const double e_approx = a * (block_math::log_scalar(lam / a) - u);
      if (e_approx + 0.5 * block_math::log_scalar(a) -
              block_math::log_scalar(lam) <
          -760.0) {
        log_p_out = 0.0;
        dlam_out = 0.0;
        return true;
      }
    }
    return false;
  }

  // Match stan::math::gamma_p's domain behavior: return false on corner cases
  // so callers fall back.
  if (lam >= a + 1.0) {
    double cf;
    if (!try_upper_gamma_cf(a, lam, cf)) return false;
    const double q = prefix * cf;
    if (!(q > 0.0 && q <= 1.0 && std::isfinite(q))) return false;
    log_p_out = log_prefix + block_math::log_scalar(cf);
    if (need_grad) {
      dlam_out = -1.0 / (lam * cf);
    }
    return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
  }

  // lam < a + 1.0: fast skip when P is provably below 2^-54.
  if (lam <= 0.9 * a && log_prefix < -45.0) {
    log_p_out = 0.0;
    if (need_grad) dlam_out = -(prefix / lam);
    return !need_grad || std::isfinite(dlam_out);
  }

  double s;
  if (!try_lower_gamma_series(a, lam, s)) return false;
  const double p = prefix * s;
  if (!(p >= 0.0 && p < 1.0 && std::isfinite(p))) return false;
  if (p < 1e-12 || (1.0 - p) == 1.0) return false;
  const double q = 1.0 - p;
  if (p > 0.9) {
    // Avoid cancellation in 1 - p using upper CF.
    double cf;
    if (!try_upper_gamma_cf(a, lam, cf)) return false;
    const double q_cf = prefix * cf;
    if (!(q_cf > 0.0 && q_cf <= 1.0 && std::isfinite(q_cf))) return false;
    log_p_out = log_prefix + block_math::log_scalar(cf);
    if (need_grad) dlam_out = -1.0 / (lam * cf);
    return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
  }
  log_p_out = block_math::log1p_scalar(-p);
  if (need_grad) {
    dlam_out = -(prefix / lam) / q;
  }
  return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
}

// Combined pure-double (log_P(n+1, lam), d/dlam log_P(n+1, lam)) for
// poisson_lccdf with integer n >= 0 and finite lam > 0.
inline bool try_poisson_lccdf_term(int n, double lam, bool need_grad,
                                   double& log_p_out,
                                   double& dlam_out) noexcept {
  if (n < 0 || !(lam > 0.0 && std::isfinite(lam))) return false;
  if (n == 0) {
    // P(1, lam) = 1 - exp(-lam) = -expm1(-lam).
    const double p = -block_math::expm1_scalar(-lam);
    if (!(p > 0.0 && std::isfinite(p))) return false;
    log_p_out = block_math::log_scalar(p);
    if (need_grad) {
      dlam_out = block_math::exp_scalar(-lam) / p;
    }
    return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
  }
  const double a = static_cast<double>(n) + 1.0;
  if (a > 250.0 && lam > 0.7 * a && lam < 1.3 * a) return false;

  double prefix, log_prefix;
  if (!try_gamma_prefix(a, lam, prefix, log_prefix)) return false;

  if (lam < a + 1.0) {
    double s;
    if (!try_lower_gamma_series(a, lam, s)) return false;
    const double p = prefix * s;
    if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    log_p_out = log_prefix + block_math::log_scalar(s);
    if (need_grad) {
      dlam_out = 1.0 / (lam * s);
    }
    return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
  }

  double cf;
  if (!try_upper_gamma_cf(a, lam, cf)) return false;
  const double q = prefix * cf;
  if (!(q >= 0.0 && q < 1.0 && std::isfinite(q))) return false;
  if (q > 0.5) {
    double s;
    if (!try_lower_gamma_series(a, lam, s)) return false;
    const double p = prefix * s;
    if (!(p > 0.0 && p <= 1.0 && std::isfinite(p))) return false;
    log_p_out = log_prefix + block_math::log_scalar(s);
    if (need_grad) dlam_out = 1.0 / (lam * s);
    return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
  }
  log_p_out = block_math::log1p_scalar(-q);
  if (need_grad) {
    dlam_out = (prefix / lam) / (1.0 - q);
  }
  return std::isfinite(log_p_out) && (!need_grad || std::isfinite(dlam_out));
}

}  // namespace gamma_inc
}  // namespace stanli

#endif
