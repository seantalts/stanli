// Partial derivatives of log P in z, a and b, where P is the regularized
// incomplete beta function I_z(a, b) or its complement 1 - I_z(a, b).
//
// Stan Math's grad_reg_inc_beta sums the 2F1(a + b, 1; a + 1; z) series in
// log space, with several exp/log calls per term for each of four partials
// (two of which it discards), and always on the I side. Near z = 1 it needs
// hundreds of terms, and where I is close to 1 its result cancels to a small
// difference of large terms. log_inc_beta_grad
//   * sums the same series in linear space;
//   * may sum the series of the complement 1 - I = I_{1-z}(b, a) instead,
//     choosing the side with the smaller error estimate (below);
//   * returns the partials of log P directly. It scales by a ratio of
//     regularized values (from Boost's ibeta and ibetac) only when it sums
//     the other side's series, so no partial passes through a product with a
//     subnormal P;
//   * forms differences of digamma values from the exact offset between
//     their arguments (digamma_diff_less_log), so psi(b + a) - psi(b) keeps
//     a even where b + a rounds to b, and takes the log of x together with
//     the log that psi(p + q) - psi(p + 1) approaches (log_mul1p), which
//     would otherwise cancel against it;
//   * where the series of both sides would be long (large a and b near the
//     mean of the distribution, where it needs on the order of
//     sqrt(a + b) terms and loses accuracy with each), integrates by
//     tanh-sinh quadrature instead;
//   * where quadrature fails too, sums a series that provably stops, first
//     one whose terms decay from the start, then one whose terms grow
//     before they fall (log_inc_beta_grad lists the steps).
// It returns false when no step gives finite partials in a and b; the
// caller then uses Stan Math's formulas. After the last step the partial in
// z may be non-finite while the others are kept. Accuracy and timing:
// notes/performance/2026-12-14-beta-lcdf-gradient.md.
#ifndef STANLI_KERNELS_INC_BETA_GRAD_HPP
#define STANLI_KERNELS_INC_BETA_GRAD_HPP

#include <stan/math/prim/fun/boost_policy.hpp>

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/log1p.hpp>

#include <array>
#include <cfloat>
#include <cmath>

namespace stanli {
namespace dens {

// psi(x + d) - psi(x) - log1p(d/x), for x > 0 and d >= 0: the difference
// of digamma values less that of logs. Callers add log1p(d/x), or fold it
// into a log that would otherwise cancel against it (log_mul1p below).
// Taking the offset d, not x + d, keeps it exact where x + d rounds to x.
inline double digamma_diff_less_log(double x, double d) {
  const double x0 = x;
  double y = x + d;
  // psi(x + 1) = psi(x) + 1/x, so each shift adds 1/x - 1/y = d/(x y) >= 0.
  // x y is normal throughout once it is at the start (both only grow, and
  // y < 2^1000 leaves room for ten shifts); otherwise divide twice.
  double shifted = 0.0, n = 0.0;
  if (x < 10.0) {
    if (x * y >= DBL_MIN && y < 0x1p1000) {
      for (; x < 10.0; x += 1.0, y += 1.0, n += 1.0) shifted += d / (x * y);
    } else {
      for (; x < 10.0; x += 1.0, y += 1.0, n += 1.0) shifted += (d / x) / y;
    }
  }
  // psi(y) ~ log y - 1/(2y) - sum_k B_2k / (2k y^2k). For x >= 10 the first
  // omitted term (k = 9) is below 2^-54 relative to the difference. Measured
  // against mpmath on 3000 random pairs: 0.7 ULP median, 5.9 ULP worst.
  static constexpr double kCoef[8] = {1.0 / 12,   -1.0 / 120,    1.0 / 252,
                                      -1.0 / 240, 1.0 / 132,     -691.0 / 32760,
                                      1.0 / 12,   -3617.0 / 8160};
  const double r = x / y, one_minus_r = d / y;
  // x^-2 underflows to 0 only where every term of the tail is negligible.
  const double inv_x2 = x < 0x1p500 ? 1.0 / (x * x) : 0.0;
  // c_k (x^-2k - y^-2k) = c_k x^-2k (1 - r^2k), and
  // 1 - r^2k = (1 - r)(1 + r + ... + r^(2k-1)) has no cancellation.
  double tail = 0.0, x_pow = 1.0, r_pow = 1.0, geometric = 0.0;
  for (double c : kCoef) {
    geometric += r_pow;
    r_pow *= r;
    geometric += r_pow;
    r_pow *= r;
    x_pow *= inv_x2;
    tail += c * x_pow * (one_minus_r * geometric);
  }
  // After n shifts the logs differ by log1p(d/x) - log1p(d/x0)
  // = -log1p(n d / (x0 y)), with x and y shifted and x0 the argument.
  const double logs = n > 0.0 ? -std::log1p(n * (d / x0) / y) : 0.0;
  return shifted + logs + (d / x) / (2.0 * y) + tail;
}

// log(v) + log1p(c) for v > 0 and c > -1. Where |log v| is large the two
// can cancel, so it takes the log of the product instead (an absolute error
// of about 2 ULP); near v = 1 it adds them, keeping the exact offset c.
inline double log_mul1p(double v, double log_v, double c) {
  if (std::fabs(log_v) >= 0.5) {
    const double prod = v * (1.0 + c);
    if (std::isnormal(prod)) return std::log(prod);
  }
  return log_v + std::log1p(c);
}

namespace inc_beta_detail {

// Pure-double log1pmx(u) = log(1 + u) - u.
// For |u| <= 0.1 uses an 18-term Horner polynomial (< 2^-58 relative error);
// for larger |u| evaluates log1p(u) - u directly without Boost policy dispatch.
inline double fast_log1pmx(double u) {
  if (std::fabs(u) <= 0.1) {
    static constexpr double kC[18] = {
        -1.0 / 2.0,  1.0 / 3.0,   -1.0 / 4.0,  1.0 / 5.0,   -1.0 / 6.0,
        1.0 / 7.0,   -1.0 / 8.0,  1.0 / 9.0,   -1.0 / 10.0, 1.0 / 11.0,
        -1.0 / 12.0, 1.0 / 13.0,  -1.0 / 14.0, 1.0 / 15.0,  -1.0 / 16.0,
        1.0 / 17.0,  -1.0 / 18.0, 1.0 / 19.0};
    double p = kC[17];
    for (int i = 16; i >= 0; --i) p = std::fma(p, u, kC[i]);
    return p * (u * u);
  }
  return std::log1p(u) - u;
}

// Precomputed tanh-sinh quadrature nodes for tau in [0, 6.5] at spacing 2^-7
// (covers levels 0..7 without per-node sinh/cosh/exp calls; higher levels
// evaluate live).
struct TanhSinhNode {
  double f_near;  // q / (1 + q)
  double f_far;   // 1 / (1 + q)
  double w_unit;  // (pi/2) cosh(tau) * 2 q / (1 + q)^2
};

struct TanhSinhTable {
  static constexpr int kMaxLevel = 7;
  static constexpr int kStride = 1 << kMaxLevel;
  static constexpr double kTauMax = 6.5;
  static constexpr int kCount = static_cast<int>(kTauMax * kStride) + 1;
  std::array<TanhSinhNode, kCount> nodes;

  TanhSinhTable() {
    constexpr double kHalfPi = 1.5707963267948966;
    for (int i = 0; i < kCount; ++i) {
      const double tau = static_cast<double>(i) / static_cast<double>(kStride);
      const double q = std::exp(-2.0 * kHalfPi * std::sinh(tau));
      const double inv1pq = 1.0 / (1.0 + q);
      nodes[static_cast<size_t>(i)] = {
          q * inv1pq, inv1pq,
          kHalfPi * std::cosh(tau) * 2.0 * q * inv1pq * inv1pq};
    }
  }
};

inline const TanhSinhTable& tanh_sinh_table() {
  static const TanhSinhTable kTable;
  return kTable;
}

// The series stops at 2^-56 of each sum, and gives up after kMaxTerms terms
// (grad_2F1's limit).
constexpr double kTol = 0x1p-56;
constexpr double kMaxTerms = 1e6;

// Bounds on the length of the series of 2F1(A, 1; P1; x), whose term ratio
// (A + k) x / (P1 + k) moves monotonically from its k = 0 value to x.
// rho = max(A x / P1, x) is its largest value. Where rho < 1 the terms decay
// at least as fast as rho^k from the start, and mean_terms = rho / (1 - rho)
// is the mean term index of that geometric series, which sets the rounding
// error of the sum (series_log_inc_beta_grad). Where rho is above
// r = (1 + x) / 2, the ratio falls to r by k0 = (A x - r P1) / (r - x), and
// from there the terms decay at least as fast as r^k. Where rho >= 1
// (grows: the terms rise before they fall) that is the only bound, and
// mean_terms is k0 + r / (1 - r). At x = 1e-15, A = 1e16 + 1, P1 = 2, rho
// is 5 and the ratio is below 1/2 from k = 18.
struct SeriesBound {
  double rho, x, k0 = INFINITY, mean_terms = INFINITY;
  bool grows;
};
inline SeriesBound series_bound(double A, double P1, double x) {
  SeriesBound out;
  out.x = x;
  out.rho = std::fmax(A * x / P1, x);
  out.grows = !(out.rho < 1.0);
  if (!out.grows) out.mean_terms = out.rho / (1.0 - out.rho);
  const double r = 0.5 * (1.0 + x);
  if (out.rho > r && r < 1.0) {
    out.k0 = std::ceil((A * x - r * P1) / (r - x));
    if (out.grows) out.mean_terms = out.k0 + r / (1.0 - r);
  }
  return out;
}

// Whether the series provably stops (by the test in series_log_grad, once
// a ratio r bounds the later terms: r^k r / (1 - r) <= kTol) within
// kMaxTerms terms: from the start with ratio rho, or, where late is true,
// also after k0 terms with ratio (1 + x) / 2.
inline bool series_stops(const SeriesBound& s, bool late) {
  const auto terms = [](double r) {
    return r == 0.0 ? 1.0 : std::log(kTol * (1.0 - r) / r) / std::log(r);
  };
  if (!s.grows && terms(s.rho) < kMaxTerms) return true;
  return late && s.k0 + terms(0.5 * (1.0 + s.x)) < kMaxTerms;
}

// d log V / dx, d log V / dp and d log V / dq for V = I_x(p, q), from
//   V = x^p (1 - x)^q / (p B(p, q)) F,  F = 2F1(p + q, 1; p + 1; x),
// whose term ratio (p + q + k) x / (p + 1 + k) moves monotonically from its
// k = 0 value to x. rho is SeriesBound::rho, and the series must provably
// stop within kMaxTerms (series_stops). x + x_lo is x to
// twice the precision (x_lo is 0 on the I side), and u = 1 - x. The parts
// that do not depend on F are passed in:
//   lead_p = log x + psi(p + q) - psi(p + 1),
//   lead_q = log(1 - x) + psi(p + q) - psi(q).
// mag_p is |lead_p| + |F's part of d_p|, the scale of the rounding error in
// d_p where those parts cancel; mag_q is the same for d_q.
// Returns false if the series did not stop.
inline bool series_log_grad(double p, double q, double x, double x_lo, double u,
                            double rho, double lead_p, double lead_q,
                            double& d_x, double& d_p, double& d_q,
                            double& mag_p, double& mag_q, double& F_out) {
  // t_{k+1} = t_k (A + k) x / (P1 + k), A = p + q, P1 = p + 1.
  // dF/dA = sum_k t_k S_k with S_k = sum_{j<k} 1/(A + j); dF/dP1 = -sum_k
  // t_k sum_{j<k} 1/(P1 + j). Their sum dF/dp is (1 - q) * sum_k t_k D_k
  // with D_k = sum_{j<k} 1/((A + j)(P1 + j)), which has no cancellation.
  // D_k is kept as P1 D_k, whose terms P1/(P1 + j) * 1/(A + j) stay normal
  // where 1/((A + j)(P1 + j)) would underflow.
  const double A = p + q, P1 = p + 1.0;
  double t = 1.0, F = 1.0, dF_dA = 0.0, dF_dD = 0.0;
  double s_A = 0.0, s_D = 0.0;
  // Tail bounds after term k with all later ratios <= rho:
  //   sum_{m>0} t rho^m                    = t g,        g = rho/(1-rho)
  //   sum_{m>0} t rho^m (s + m inc)        = t (s g + inc g2), g2 = g/(1-rho)
  // where inc bounds each later increment of s. Where the terms grow
  // (rho >= 1) no ratio bounds them all from the start; there rho is the
  // larger of x and the next ratio, which bounds every later one once the
  // ratios fall.
  bool grows = !(rho < 1.0);
  double g = 0.0, g2 = 0.0;
  if (!grows) {
    const double inv_1mr = 1.0 / (1.0 - rho);
    g = rho * inv_1mr;
    g2 = g * inv_1mr;
  }
  bool converged = false;
  double k = 0.0;
  const auto term_r = [&](double a_j, double ib_j) {
    const double rat = a_j * ib_j;
    return x_lo == 0.0 ? rat * x : (rat * x + rat * x_lo);
  };
  // Advance past the initial growing prefix (if any) until all remaining
  // term ratios are provably bounded by next < 1.
  while (grows && k < kMaxTerms) {
    const double ak = A + k, bk = P1 + k;
    const double inv_a = 1.0 / ak;
    const double inv_b = 1.0 / bk;
    const double inc_d = (P1 * inv_b) * inv_a;
    s_A += inv_a;
    s_D += inc_d;
    t *= term_r(ak, inv_b);
    F += t;
    dF_dA += t * s_A;
    dF_dD += t * s_D;
    const double next = std::fmax((A + (k + 1.0)) / (P1 + (k + 1.0)) * x, x);
    k += 1.0;
    if (next < 1.0) {
      const double inv_1mn = 1.0 / (1.0 - next);
      g = next * inv_1mn;
      g2 = g * inv_1mn;
      grows = false;
      if (t * g <= kTol * F && t * (s_A * g + inv_a * g2) <= kTol * dF_dA &&
          t * (s_D * g + inc_d * g2) <= kTol * dF_dD)
        converged = true;
    }
  }
  // Unroll 4 terms with 8 independent divisions once ratios are bounded so
  // hardware pipelines overlap fdiv latencies without product overflow.
  if (!converged && !grows && k + 3.0 < kMaxTerms) {
    double ak = A + k, bk = P1 + k;
    for (; k + 3.0 < kMaxTerms; k += 4.0, ak += 4.0, bk += 4.0) {
      const double a0 = ak, a1 = ak + 1.0, a2 = ak + 2.0, a3 = ak + 3.0;
      const double b0 = bk, b1 = bk + 1.0, b2 = bk + 2.0, b3 = bk + 3.0;
      const double ia0 = 1.0 / a0, ib0 = 1.0 / b0;
      const double ia1 = 1.0 / a1, ib1 = 1.0 / b1;
      const double ia2 = 1.0 / a2, ib2 = 1.0 / b2;
      const double ia3 = 1.0 / a3, ib3 = 1.0 / b3;
      const double r0 = term_r(a0, ib0), r1 = term_r(a1, ib1);
      const double r2 = term_r(a2, ib2), r3 = term_r(a3, ib3);
      const double d0 = (P1 * ib0) * ia0, d1 = (P1 * ib1) * ia1;
      const double d2 = (P1 * ib2) * ia2, d3 = (P1 * ib3) * ia3;
      const double t0 = t * r0, t1 = t0 * r1, t2 = t1 * r2, t3 = t2 * r3;
      const double sa0 = s_A + ia0, sa1 = sa0 + ia1;
      const double sa2 = sa1 + ia2, sa3 = sa2 + ia3;
      const double sd0 = s_D + d0, sd1 = sd0 + d1;
      const double sd2 = sd1 + d2, sd3 = sd2 + d3;
      F += (t0 + t1) + (t2 + t3);
      dF_dA += (t0 * sa0 + t1 * sa1) + (t2 * sa2 + t3 * sa3);
      dF_dD += (t0 * sd0 + t1 * sd1) + (t2 * sd2 + t3 * sd3);
      t = t3;
      s_A = sa3;
      s_D = sd3;
      if (t * g <= kTol * F && t * (s_A * g + ia3 * g2) <= kTol * dF_dA &&
          t * (s_D * g + d3 * g2) <= kTol * dF_dD) {
        converged = true;
        break;
      }
    }
  }
  for (; !converged && !grows && k < kMaxTerms; k += 1.0) {
    const double ak = A + k, bk = P1 + k;
    const double inv_a = 1.0 / ak;  // 1/(A + k)
    const double inv_b = 1.0 / bk;
    const double inc_d = (P1 * inv_b) * inv_a;  // P1/((A + k)(P1 + k))
    s_A += inv_a;
    s_D += inc_d;
    t *= term_r(ak, inv_b);
    F += t;
    dF_dA += t * s_A;
    dF_dD += t * s_D;
    if (t * g <= kTol * F && t * (s_A * g + inv_a * g2) <= kTol * dF_dA &&
        t * (s_D * g + inc_d * g2) <= kTol * dF_dD) {
      converged = true;
      break;
    }
  }
  if (!converged) return false;
  // d V / dx is the density x^(p-1) (1-x)^(q-1) / B(p, q) = V p / (x u F).
  d_x = p / (x * u * F);
  const double f_p = ((1.0 - q) / P1) * (dF_dD / F), f_q = dF_dA / F;
  d_p = lead_p + f_p;
  d_q = lead_q + f_q;
  mag_p = std::fabs(lead_p) + std::fabs(f_p);
  mag_q = std::fabs(lead_q) + std::fabs(f_q);
  F_out = F;
  return true;
}

// Returns d * (v / p) for v, p > 0 without overflow or underflow in v / p.
// Where v / p or the product is not normal, the exponents are split off
// (frexp) and added, so the result has two roundings, not the error of
// exp(log |d| + log v - log p), which grows with |log v| (about 700 ULP at
// v = 1e-310).
inline double scale_by_ratio(double d, double v, double p) {
  const double r = v / p;
  if (std::isnormal(r)) {
    const double out = d * r;
    if (std::isnormal(out) || out == 0.0) return out;
  }
  int ed, ev, ep;
  const double md = std::frexp(d, &ed), mv = std::frexp(v, &ev),
               mp = std::frexp(p, &ep);
  return std::ldexp(md * mv / mp, ed + ev - ep);
}

// Sums of tanh-sinh quadrature: of w(t) = (t/t0)^(a-1) ((1-t)/(1-t0))^(b-1),
// of w log(t/t0) and of w log((1-t)/(1-t0)), with the magnitudes of the
// last two for the convergence test.
struct QuadSums {
  double w = 0.0, w_l1 = 0.0, w_l2 = 0.0, abs_l1 = 0.0, abs_l2 = 0.0;
  void add(const QuadSums& o, double scale_self, double scale_o) {
    w = w * scale_self + o.w * scale_o;
    w_l1 = w_l1 * scale_self + o.w_l1 * scale_o;
    w_l2 = w_l2 * scale_self + o.w_l2 * scale_o;
    abs_l1 = abs_l1 * scale_self + o.abs_l1 * scale_o;
    abs_l2 = abs_l2 * scale_self + o.abs_l2 * scale_o;
  }
};

// The integrand of QuadSums for shapes a, b, normalized at t0 (u0 = 1 - t0).
// Its exponent (a-1) log(t/t0) + (b-1) log((1-t)/u0) is small where its two
// terms are large (near the mode for large a and b), so it is summed as
//   v c1 + (a-1) (log(t/t0) - v/t0) + (b-1) (log((1-t)/u0) + v/u0)
// with v = t - t0, the brackets from log1pmx, and c1 = (a-1)/t0 - (b-1)/u0
// (the slope at t0) with a numerator formed with one rounding. 1 - t0 is
// exact at or above 1/2. Below that u0 is rounded, which the relative
// terms above tolerate, but log_u0 is taken from t0: the partials in b
// add it to E[log((1-t)/u0)], and at t0 = 1e-15 the rounding of u0
// (5e-17) is a 5% error in log u0.
struct BetaIntegrand {
  double a, b, t0, u0, log_t0, log_u0, am1, bm1, c1, inv_t0, inv_u0;
  BetaIntegrand(double a_, double b_, double t0_)
      : a(a_),
        b(b_),
        t0(t0_),
        u0(1.0 - t0_),
        log_t0(std::log(t0_)),
        log_u0(t0_ < 0.5 ? std::log1p(-t0_) : std::log(1.0 - t0_)),
        am1(a_ - 1.0),
        bm1(b_ - 1.0),
        inv_t0(1.0 / t0_),
        inv_u0(1.0 / u0) {
    const double bt = bm1 * t0, bt_err = std::fma(bm1, t0, -bt);
    c1 = (std::fma(am1, u0, -bt) - bt_err) / (t0 * u0);
  }
  // log(w), log(t/t0) and log((1-t)/u0) at offset v = t - t0. t_edge and
  // u_edge are t and 1 - t when they are known more precisely than from v
  // (next to t = 0 or t = 1), and otherwise negative.
  void at(double v, double t_edge, double u_edge, double& log_w, double& l1,
          double& l2) const {
    double m1, m2;  // l1 - v/t0 and l2 + v/u0
    const double r1 = v * inv_t0;
    if (std::fabs(v) <= 0.5 * t0) {
      m1 = fast_log1pmx(r1);
      l1 = m1 + r1;
    } else {
      l1 = std::log(t_edge >= 0.0 ? t_edge : t0 + v) - log_t0;
      m1 = l1 - r1;
    }
    const double r2 = -v * inv_u0;
    if (std::fabs(v) <= 0.5 * u0) {
      m2 = fast_log1pmx(r2);
      l2 = m2 + r2;
    } else {
      l2 = std::log(u_edge >= 0.0 ? u_edge : u0 - v) - log_u0;
      m2 = l2 - r2;
    }
    log_w = v * c1 + am1 * m1 + bm1 * m2;
  }
};

// Adds to `out` the QuadSums over t0 + [v_lo, v_hi] by tanh-sinh. t_lo is t
// at v_lo and u_hi is 1 - t at v_hi, as exactly as the caller has them (0
// at an end of [0, 1]). Each node is placed by its distance from the nearer
// end, so t (near the low end) and 1 - t (near the high end) keep their
// relative precision. Returns false if the sums did not converge or are not
// finite.
inline bool tanh_sinh_interval(const BetaIntegrand& f, double v_lo, double v_hi,
                               double t_lo, double u_hi, QuadSums& out) {
  if (!(v_hi - v_lo > 0.0)) return true;
  // Where a < 1 at t = 0 (b < 1 at t = 1) the density is unbounded there,
  // and the share of the integral within s of that end falls only as s^a:
  // at a = 0.05, 1e-15 of it lies within 1e-300 of the length, beyond the
  // last node. That end's first c is integrated exactly instead. With
  // c <= 2^-56 / |b - 1|, the factor (1 - t)^(b-1) changes by at most 2^-56
  // over [0, c], so the integral is that of the power law,
  //   int_0^c (t/t0)^(a-1) dt = w(c) c / a,
  // with w l1 adding the factor l1(c) - 1/a and w l2 the factor l2(c)
  // (likewise at t = 1 with a and b, l1 and l2 swapped). With c <= 2^-56
  // times the length, l2 changes over [0, c] by at most 2^-56 of its change
  // over the interval.
  QuadSums ends;
  const auto power_end = [&](bool low, double shape, double other_m1) {
    const double c =
        0x1p-56 * std::fmin(v_hi - v_lo, 1.0 / std::fabs(other_m1));
    if (!(c > 0.0)) return;
    double log_w, l1, l2;
    f.at(low ? v_lo + c : v_hi - c, low ? c : -1.0, low ? -1.0 : c, log_w, l1,
         l2);
    QuadSums e;
    e.w = std::exp(log_w) * c / shape;
    e.w_l1 = e.w * (low ? l1 - 1.0 / shape : l1);
    e.w_l2 = e.w * (low ? l2 : l2 - 1.0 / shape);
    e.abs_l1 = std::fabs(e.w_l1);
    e.abs_l2 = std::fabs(e.w_l2);
    ends.add(e, 1.0, 1.0);
    if (low) {
      v_lo += c;
      t_lo = c;
    } else {
      v_hi -= c;
      u_hi = c;
    }
  };
  if (t_lo == 0.0 && f.am1 < 0.0) power_end(true, f.a, f.bm1);
  if (u_hi == 0.0 && f.bm1 < 0.0) power_end(false, f.b, f.am1);
  const double L = v_hi - v_lo;
  // Nodes tau = k h map to s = L (1 + tanh(pi/2 sinh tau)) / 2 from the low
  // end. With q = exp(-pi |sinh tau|), the distance to the nearer end is
  // L q/(1+q), and ds/dtau = L pi/2 cosh tau * 2 q / (1 + q)^2.
  // log_term(tau, log_w) is the log of the node's term w ds/dtau, which
  // does not underflow.
  constexpr double kHalfPi = 1.5707963267948966;
  const auto log_term = [L](double tau, double log_w) {
    const double log_q = -2.0 * kHalfPi * std::fabs(std::sinh(tau));
    return log_w + std::log(L * kHalfPi * std::cosh(tau) * 2.0) + log_q -
           2.0 * std::log1p(std::exp(log_q));
  };
  const TanhSinhTable& tab = tanh_sinh_table();
  const auto eval_node = [&](const TanhSinhNode& nd, bool neg, double& log_w) {
    const double to_near_end = L * nd.f_near, to_far_end = L * nd.f_far;
    const double s = neg ? to_near_end : to_far_end;
    const double r = neg ? to_far_end : to_near_end;
    const double v = s <= r ? v_lo + s : v_hi - r;
    double l1, l2;
    f.at(v, s <= r ? t_lo + s : -1.0, r < s ? u_hi + r : -1.0, log_w, l1, l2);
    QuadSums n;
    n.w = std::exp(log_w) * (L * nd.w_unit);
    n.w_l1 = n.w * l1;
    n.w_l2 = n.w * l2;
    n.abs_l1 = std::fabs(n.w_l1);
    n.abs_l2 = std::fabs(n.w_l2);
    return n;
  };
  const auto at = [&](double tau, double& log_w) {
    const double q = std::exp(-2.0 * kHalfPi * std::fabs(std::sinh(tau)));
    const double inv1pq = 1.0 / (1.0 + q);
    const TanhSinhNode nd{q * inv1pq, inv1pq,
                          kHalfPi * std::cosh(tau) * 2.0 * q * inv1pq * inv1pq};
    return eval_node(nd, tau < 0.0, log_w);
  };
  // At |tau| = 6.5 the distance to the nearer end is below L * 1e-300. A
  // term that is not negligible there means the integrand is too singular at
  // that end for this rule (power_end above takes the power-law ends).
  constexpr double kTauMax = 6.5;
  constexpr double kNegligible = 0x1p-60;
  QuadSums total;
  double h = 1.0;
  for (int level = 0; level <= 10; ++level, h *= 0.5) {
    // Level 0 has every tau = k h; later levels add the odd multiples of h.
    QuadSums add;
    const double step = level == 0 ? h : 2.0 * h;
    const bool use_tab = level <= TanhSinhTable::kMaxLevel;
    const int k_start_stride = use_tab ? (TanhSinhTable::kStride >> level) : 0;
    const int k_step =
        use_tab ? (level == 0 ? k_start_stride : 2 * k_start_stride) : 0;
    for (int dir = -1; dir <= 1; dir += 2) {
      // The previous term in this direction, and the log of its w.
      double prev_w = INFINITY, prev_log_w = 0.0;
      if (use_tab) {
        int idx = (level == 0 && dir < 0) ? 0 : k_start_stride;
        for (;; idx += k_step) {
          double log_w;
          const QuadSums n =
              eval_node(tab.nodes[static_cast<size_t>(idx)], dir < 0, log_w);
          add.add(n, 1.0, 1.0);
          bool falling = n.w < prev_w;
          const double tau = static_cast<double>(idx) /
                             static_cast<double>(TanhSinhTable::kStride);
          if (n.w == 0.0 && prev_w == 0.0 && tau > 3.0) {
            const double prev_tau = static_cast<double>(idx - k_step) /
                                    static_cast<double>(TanhSinhTable::kStride);
            falling = log_term(dir * tau, log_w) <
                      log_term(dir * prev_tau, prev_log_w);
          }
          prev_w = n.w;
          prev_log_w = log_w;
          if (tau > 3.0 && falling &&
              (n.w == 0.0 ||
               (n.w < kNegligible * (total.w + add.w) &&
                n.abs_l1 <= kNegligible * (total.abs_l1 + add.abs_l1) &&
                n.abs_l2 <= kNegligible * (total.abs_l2 + add.abs_l2))))
            break;
          if (idx + k_step >= TanhSinhTable::kCount) return false;
        }
      } else {
        for (double tau = h;; tau += step) {
          double log_w;
          const QuadSums n = at(dir * tau, log_w);
          add.add(n, 1.0, 1.0);
          // The direction stops at a negligible term only where the terms
          // fall. Where w has a layer much thinner than L next to the end
          // (of width 1/b at z = 1e-15, a = 1, b = 1e16 on [z, 1]), the
          // terms before it are negligible but rising, and stopping there
          // misses the layer. A zero term (exp underflow, as in a far tail)
          // is negligible too; between two of them the logs decide.
          bool falling = n.w < prev_w;
          if (n.w == 0.0 && prev_w == 0.0 && tau > 3.0)
            falling = log_term(dir * tau, log_w) <
                      log_term(dir * (tau - step), prev_log_w);
          prev_w = n.w;
          prev_log_w = log_w;
          if (tau > 3.0 && falling &&
              (n.w == 0.0 ||
               (n.w < kNegligible * (total.w + add.w) &&
                n.abs_l1 <= kNegligible * (total.abs_l1 + add.abs_l1) &&
                n.abs_l2 <= kNegligible * (total.abs_l2 + add.abs_l2))))
            break;
          if (tau + step > kTauMax) return false;
        }
      }
    }
    // total holds the sums at spacing 2h, already times 2h.
    QuadSums next = total;
    next.add(add, level == 0 ? 0.0 : 0.5, h);
    // The relative error of tanh-sinh at spacing h is about the square of
    // the change from spacing 2h, so a change below 2^-30 leaves about 2^-60.
    const bool done =
        level >= 3 && std::fabs(next.w - total.w) <= 0x1p-30 * next.w &&
        std::fabs(next.w_l1 - total.w_l1) <= 0x1p-30 * next.abs_l1 &&
        std::fabs(next.w_l2 - total.w_l2) <= 0x1p-30 * next.abs_l2;
    total = next;
    if (done) {
      total.add(ends, 1.0, 1.0);
      if (!(std::isfinite(total.w) && std::isfinite(total.w_l1) &&
            std::isfinite(total.w_l2)))
        return false;
      out.add(total, 1.0, 1.0);
      return true;
    }
  }
  return false;
}

// The partials of log P by quadrature, where P is the integral of
// t^(a-1) (1-t)^(b-1) / B(a, b) over [0, z] (upper false) or [z, 1]:
//   d log P / da = E[log t - (psi(a) - psi(a + b)) | region],
// and likewise for b with log(1 - t). Both regions are integrated. The one
// that holds t0 (below) is split there and normalized there; the other is
// normalized at z, where it is largest, so that its exponents stay small.
// Since E[log t - psi(a) + psi(a + b)] = 0 over [0, 1], P's partials are
// also -(V/P) E[... | other region], with V the other region's integral;
// that form is taken when V < P, where the first one would cancel.
inline bool quadrature_log_grad(double a, double b, double z, bool upper,
                                double& d_z, double& d_a, double& d_b) {
  // t0 is the mode where there is one. Otherwise it is z, moved toward the
  // end where the density is unbounded until the factor that decays away
  // from that end is within e of 1, so that w stays below e on the far side
  // and cannot overflow.
  double t0 = z;
  if (a > 1.0 && b > 1.0) {
    t0 = (a - 1.0) / ((a - 1.0) + (b - 1.0));
  } else if (a > 1.0) {
    t0 = std::fmax(z, 1.0 - 1.0 / (a - 1.0));
  } else if (b > 1.0) {
    t0 = std::fmin(z, 1.0 / (b - 1.0));
  }
  if (!(t0 > 0.0 && t0 < 1.0)) return false;
  const BetaIntegrand f0(a, b, t0), fz(a, b, z);
  const double vz = z - t0;
  // log of w(z)/w(t0), the ratio of the two normalizations.
  double log_wz = 0.0;
  if (vz != 0.0) {
    double l1, l2;
    f0.at(vz, z, 1.0 - z, log_wz, l1, l2);
  }
  QuadSums lower, upper_sums;
  bool ok;
  if (t0 < z) {
    ok = tanh_sinh_interval(f0, -t0, 0.0, 0.0, f0.u0, lower) &&
         tanh_sinh_interval(f0, 0.0, vz, t0, fz.u0, lower) &&
         tanh_sinh_interval(fz, 0.0, fz.u0, z, 0.0, upper_sums);
  } else {
    ok = tanh_sinh_interval(fz, -z, 0.0, 0.0, fz.u0, lower) &&
         tanh_sinh_interval(f0, vz, 0.0, z, f0.u0, upper_sums) &&
         tanh_sinh_interval(f0, 0.0, f0.u0, t0, 0.0, upper_sums);
  }
  if (!ok) return false;
  // Which normalization each region has: at t0 (holds_t0) or at z.
  const bool lower_at_t0 = t0<z, upper_at_t0 = t0> z;
  const QuadSums& own = upper ? upper_sums : lower;
  const QuadSums& other = upper ? lower : upper_sums;
  const bool own_at_t0 = upper ? upper_at_t0 : lower_at_t0;
  const bool other_at_t0 = upper ? lower_at_t0 : upper_at_t0;
  const BetaIntegrand& f_own = own_at_t0 ? f0 : fz;
  const BetaIntegrand& f_other = other_at_t0 ? f0 : fz;
  if (!(own.w > 0.0)) return false;
  // log t - (psi(a) - psi(A)) = k_a + log(t / anchor) with
  // k_a = log(anchor) + psi(A) - psi(a), which is small near the mean.
  const double dl_ab = digamma_diff_less_log(a, b);
  const double dl_ba = digamma_diff_less_log(b, a);
  const auto k_a = [&](const BetaIntegrand& f) {
    return log_mul1p(f.t0, f.log_t0, b / a) + dl_ab;
  };
  const auto k_b = [&](const BetaIntegrand& f) {
    return log_mul1p(f.u0, f.log_u0, a / b) + dl_ba;
  };
  // log(V / P) with both regions on one normalization. The products below
  // are formed in logs, since the factors can be subnormal (exp(-723) at
  // y = 2.5e-10, a = 42, b = 2336) while the products are not.
  const double log_ratio = (other_at_t0 ? 0.0 : log_wz) -
                           (own_at_t0 ? 0.0 : log_wz) + std::log(other.w) -
                           std::log(own.w);
  const auto times_ratio = [log_ratio](double e) {
    return e == 0.0
               ? e
               : std::copysign(std::exp(log_ratio + std::log(std::fabs(e))), e);
  };
  if (log_ratio < 0.0) {
    d_a = -times_ratio(k_a(f_other) + other.w_l1 / other.w);
    d_b = -times_ratio(k_b(f_other) + other.w_l2 / other.w);
  } else {
    d_a = k_a(f_own) + own.w_l1 / own.w;
    d_b = k_b(f_own) + own.w_l2 / own.w;
  }
  // The density at z over P.
  d_z = (upper ? -1.0 : 1.0) *
        std::exp((own_at_t0 ? log_wz : 0.0) - std::log(own.w));
  return std::isfinite(d_z) && std::isfinite(d_a) && std::isfinite(d_b);
}

// The partials of log P from the series of one side (see log_inc_beta_grad),
// choosing among the sides that use_i and use_c allow. Returns false if
// neither is allowed or the partials are not finite. bound_i and bound_c are
// the sides' SeriesBound. late marks step 4 of log_inc_beta_grad, where the
// partial in z need not be finite, but the estimated rounding error of the
// others must be within kLateRelErr of the larger of them. last_resort
// says that the
// caller has no other method left, so a V of 0 or a subnormal from Boost is
// used as it is (below).
inline bool series_log_inc_beta_grad(double a, double b, double z, bool upper,
                                     double I, const SeriesBound& bound_i,
                                     const SeriesBound& bound_c, bool use_i,
                                     bool use_c, bool last_resort, bool late,
                                     double& d_z, double& d_a, double& d_b) {
  if (!use_i && !use_c) return false;
  const double A = a + b;
  const double log_z = std::log(z), log1m_z = std::log1p(-z);
  // Take the side with the smaller estimate of the absolute rounding error
  // of dI/da and dI/db, V * (sum of the magnitudes of the bracket's terms +
  // rounding of the series). V is that side's regularized value; the series
  // terms carry a relative error of about their index, whose mean is
  // kbar (SeriesBound::mean_terms), on a d(log F) of about
  // kbar log1p(kbar / A). Compute digamma_diff_less_log only for the chosen
  // side below (2 calls instead of 3-4).
  bool complement = use_c;
  if (use_i && use_c) {
    const auto series_error = [A](double kbar) {
      return kbar * std::log1p(kbar / A);
    };
    const double dpsi_a1 = std::log1p(b / (a + 1.0)) - 1.0 / A;
    const double dpsi_b = std::log1p(a / b);
    const double logs = std::fabs(log_z) + std::fabs(log1m_z);
    const double error_i = I * (logs + std::fabs(dpsi_a1) + std::fabs(dpsi_b) +
                                series_error(bound_i.mean_terms));
    const double error_c = (1.0 - I) * (logs + std::fabs(dpsi_b - 1.0 / b) +
                                        std::fabs(dpsi_a1 + 1.0 / a) +
                                        series_error(bound_c.mean_terms));
    complement = error_c < error_i;
  }
  // The series of the side other than P gives P's partials through
  // P = 1 - V: d log P = -(V / P) d log V. Where Boost gives 0 or a
  // subnormal for V or P, sum P's own series if it is allowed. Otherwise
  // give up (quadrature is more accurate than a subnormal V, and Boost can
  // return 0 for a complement far above the smallest double: ibetac at
  // y = 0.5, a = 1e-200, b = 1e-150 is 0, against about 1e-50), unless the
  // caller has no better method left (last_resort) and P > 0; then
  // V is taken as it is, and scale_by_ratio splits off the exponents.
  double V = 0.0, P = 0.0;
  bool need_vp = (complement != upper);
  bool have_vp = false;
  // Note: when complement != upper we first run the series and try deriving V
  // directly from F = 2F1(p + q, 1; p + 1; x) via lgamma, avoiding Boost's
  // ibetac call in the common moderate-shape regime.
  const double x = complement ? 1.0 - z : z;
  // 1 - x is exact for x >= 1/2, and then (1 - x) - z is exact too, so
  // x + x_lo is 1 - z to twice the precision. Without it the rounding of x
  // would grow linearly with the term index.
  const double x_lo = complement ? (1.0 - x) - z : 0.0;
  // log x + psi(A) - psi(p + 1) and log(1 - x) + psi(A) - psi(q), with the
  // logs of x and of A/(p + 1) taken together (log_mul1p): near rho = 1
  // they cancel.
  double dx, dp, dq, mag_p, mag_q, F_val = 1.0;
  const bool ok =
      complement
          ? series_log_grad(
                b, a, x, x_lo, z, bound_c.rho,
                log_mul1p(x, log1m_z, a / (b + 1.0)) +
                    digamma_diff_less_log(b + 1.0, a) - 1.0 / A,
                log_mul1p(z, log_z, b / a) + digamma_diff_less_log(a, b), dx,
                dp, dq, mag_p, mag_q, F_val)
          : series_log_grad(a, b, x, 0.0, 1.0 - z, bound_i.rho,
                            log_mul1p(z, log_z, b / (a + 1.0)) +
                                digamma_diff_less_log(a + 1.0, b) - 1.0 / A,
                            log_mul1p(1.0 - z, log1m_z, a / b) +
                                digamma_diff_less_log(b, a),
                            dx, dp, dq, mag_p, mag_q, F_val);
  if (!ok) return false;
  if (need_vp) {
    // Avoid boost::math::ibetac without introducing lgamma cancellation:
    //   * When summing the lower series for an upper-tail result (!complement),
    //     reuse the supplied I directly for V (and 1 - I for P when away from
    //     cancellation).
    //   * When summing the upper series for a lower-tail result (complement),
    //     compute V = z^a (1 - z)^b / B(a, b) * F / b via pow + tgamma only for
    //     small A <= 20 where 1 - z is exact (x_lo == 0), with zero lgamma
    //     cancellation.
    // Otherwise fall back to boost::math::ibetac.
    if (!complement) {
      const double p_est = 1.0 - I;
      if (std::isnormal(I) && I <= 0.95 && std::isnormal(p_est) &&
          p_est >= 0.05) {
        V = I;
        P = p_est;
        have_vp = true;
      }
    } else if (A <= 20.0 && x_lo == 0.0 && std::isfinite(F_val)) {
      const double bt = std::pow(z, a) * std::pow(1.0 - z, b) *
                        (std::tgamma(A) / (std::tgamma(a) * std::tgamma(b)));
      if (std::isnormal(bt)) {
        const double v_est = bt * (F_val / b);
        if (std::isnormal(v_est) && std::isnormal(I) && v_est <= 0.9999 &&
            I >= 0.05) {
          V = v_est;
          P = I;
          have_vp = true;
        }
      }
    }
    if (!have_vp) {
      const double Ic =
          boost::math::ibetac(a, b, z, stan::math::boost_policy_t<>());
      V = complement ? Ic : I;
      P = complement ? I : Ic;
      if (!(std::isnormal(V) && std::isnormal(P))) {
        if (upper ? use_c : use_i) {
          // Retry with P's own side.
          return series_log_inc_beta_grad(a, b, z, upper, I, bound_i, bound_c,
                                          !upper && use_i, upper && use_c,
                                          last_resort, late, d_z, d_a, d_b);
        }
        if (!(P > 0.0 && last_resort)) return false;
      }
    }
  }
  // d log V / dz, / da and / db; dx/dz = -1 on the complement side.
  double gz = complement ? -dx : dx;
  double ga = complement ? dq : dp;
  double gb = complement ? dp : dq;
  // The rounding errors of d log P / da and / db: about 2^-53 times the
  // magnitude of each one's terms in d log V, times V / P.
  double err_a = 0x1p-53 * (complement ? mag_q : mag_p);
  double err_b = 0x1p-53 * (complement ? mag_p : mag_q);
  if (complement != upper) {
    gz = -scale_by_ratio(gz, V, P);
    ga = -scale_by_ratio(ga, V, P);
    gb = -scale_by_ratio(gb, V, P);
    err_a = scale_by_ratio(err_a, V, P);
    err_b = scale_by_ratio(err_b, V, P);
  }
  // 1e-9 is the corpus gate's bound on relative error, and each partial
  // must meet it on its own. err_a and err_b are estimates, not bounds,
  // and they do not order the errors: at z = 0.99995798, a = 215486.5,
  // b = 0.0104 the estimate for d_a was 1.6e-9 with 2.6e-9 measured, and
  // at z = 1.1e-13, a = 0.05, b = 1e14 the estimate for d_b was 2.5e-9
  // with 4.5e-10 measured (both points now take quadrature). A test
  // against the larger of the two partials let through 2.6e-9 relative
  // error in d_a at the first point, where d_b is 2e3 times larger. On 52
  // random points that the earlier test accepted, the measured error
  // (against mpmath) reached 1.2e-9 of the larger partial.
  constexpr double kLateRelErr = 1e-9;
  if (late && !(err_a <= kLateRelErr * std::fabs(ga) &&
                err_b <= kLateRelErr * std::fabs(gb)))
    return false;
  if (!(std::isfinite(ga) && std::isfinite(gb) && (std::isfinite(gz) || late)))
    return false;
  d_z = gz;
  d_a = ga;
  d_b = gb;
  return true;
}

}  // namespace inc_beta_detail

// Sets d_z, d_a and d_b to the partials of log P in z, a and b, where
// P = I_z(a, b) (upper false) or 1 - I_z(a, b) (upper true), given I, the
// value of ibeta(a, b, z). Requires a and b positive and finite (the callers
// check this first). Returns false, leaving the outputs unspecified, at z = 0
// and z = 1 (where callers keep Stan Math's partials) and wherever it cannot
// give finite partials in a and b. d_z may be infinite or NaN where only the
// last method below succeeds; callers that need it then take the density
// over P.
inline bool log_inc_beta_grad(double a, double b, double z, bool upper,
                              double I, double& d_z, double& d_a, double& d_b) {
  using namespace inc_beta_detail;  // NOLINT(build/namespaces)
  if (!(z > 0.0 && z < 1.0)) return false;
  // Both sides are B_x(p, q) = x^p (1-x)^q / p * F with
  // F = 2F1(p + q, 1; p + 1; x). I side: (p, q, x) = (a, b, z).
  // Complement: (b, a, 1 - z).
  const double A = a + b;
  const SeriesBound bound_i = series_bound(A, a + 1.0, z);
  const SeriesBound bound_c = series_bound(A, b + 1.0, 1.0 - z);
  // In order:
  //   1. the series where its mean term index is at most kSeriesMeanTerms;
  //   2. quadrature (large a and b near the mean of the distribution);
  //   3. the series where its terms decay from the start and it provably
  //      stops within kMaxTerms;
  //   4. the series where it stops within kMaxTerms after its terms first
  //      grow, accepting a partial in z that overflows.
  // The first three require all three partials finite: a non-finite one
  // marks a method that has failed (quadrature, before it integrated
  // power-law ends exactly, gave a non-finite d_z with d_a = -1.4e-14 at
  // z = 6.4e-5, a = 0.00118, b = 1.08e7, where the true d_a is about
  // -1e-303).
  // Step 4 runs only where the others fail, which would otherwise leave
  // Stan Math's partials. Growing series are not taken earlier: at z = 1e-3,
  // a = 1, b = 1e4 the I side's series gives d log I / db to 4.9e-12
  // relative error, quadrature to 1.5e-15, and at z = 1e-15, a = 1,
  // b = 1e16, where I is 1 - e^-10 and the partials of log I are
  // differences of terms about e^10 times larger, the series keeps about 11
  // digits and quadrature 14. Step 4 still serves where d_z overflows:
  //   * at z = 1e-310, a = b = 1, d log I / dz = 1/z overflows, while
  //     d_a = log z and d_b = 1 are finite and needed whether or not z is a
  //     parameter.
  // Against mpmath, on 71 points near the mean with a + b from 30 to 1e6
  // and 40 with a + b from 1e5 to 1e9, no partial missed the default tier
  // with kSeriesMeanTerms = 100, while with 300 eight did (by up to 50
  // times 2^-53 of the larger partial), and with the series wherever it
  // converges 44 did (up to 4.5e3). There the series takes 2 to 9 us a call
  // and quadrature 26 to 98 us
  // (notes/performance/2026-12-14-beta-lcdf-gradient.md).
  constexpr double kSeriesMeanTerms = 100.0;
  const auto short_series = [](const SeriesBound& s) {
    return !s.grows && s.mean_terms <= kSeriesMeanTerms;
  };
  constexpr bool kLastResort = true, kLate = true;
  return series_log_inc_beta_grad(a, b, z, upper, I, bound_i, bound_c,
                                  short_series(bound_i), short_series(bound_c),
                                  !kLastResort, !kLate, d_z, d_a, d_b) ||
         quadrature_log_grad(a, b, z, upper, d_z, d_a, d_b) ||
         series_log_inc_beta_grad(a, b, z, upper, I, bound_i, bound_c,
                                  series_stops(bound_i, !kLate),
                                  series_stops(bound_c, !kLate), kLastResort,
                                  !kLate, d_z, d_a, d_b) ||
         series_log_inc_beta_grad(
             a, b, z, upper, I, bound_i, bound_c, series_stops(bound_i, kLate),
             series_stops(bound_c, kLate), kLastResort, kLate, d_z, d_a, d_b);
}

}  // namespace dens
}  // namespace stanli

#endif  // STANLI_KERNELS_INC_BETA_GRAD_HPP
