// Partial derivatives of the regularized incomplete beta function
// I_z(a, b) with respect to a and b.
//
// Stan Math's grad_reg_inc_beta sums the 2F1(a + b, 1; a + 1; z) series in
// log space, with several exp/log calls per term for each of four partials
// (two of which it discards), and always on the I side. Near z = 1 it needs
// hundreds of terms, and where I is close to 1 its result cancels to a small
// difference of large terms. This version
//   * sums the same series in linear space (one division per term);
//   * may sum the series of the complement 1 - I = I_{1-z}(b, a) instead,
//     choosing the side with the smaller error estimate (below);
//   * takes the regularized value from Boost (ibeta or ibetac) rather than
//     from exp(a log z + b log1m z) / B(a, b), whose rounding grows with the
//     size of the exponent;
//   * forms psi(p + q) - psi(q) and psi(p + q) - psi(p + 1) directly
//     (digamma_diff) instead of subtracting two rounded digamma values.
// Values of the CDFs that use it are unchanged; only these partials change.
// On 651 random points (a, b log-uniform in [1e-3, 1e4]) its error against
// mpmath was 1 ULP at the median and below 3.6e3 ULP at the 99th percentile,
// against 7e3 ULP and unbounded for grad_reg_inc_beta, and it met the default
// tier at every point (notes/performance/2026-12-14-beta-lcdf-gradient.md).
#ifndef STANLI_KERNELS_INC_BETA_GRAD_HPP
#define STANLI_KERNELS_INC_BETA_GRAD_HPP

#include <stan/math/prim.hpp>

#include <cmath>
#include <cstdint>

namespace stanli {
namespace dens {

// psi(y) - psi(x) for x, y > 0. Taking both arguments, rather than x and an
// offset, keeps y exactly the value the caller passes (for example the same
// p + q that its series uses): recomputing it as x + (y - x) would round, and
// near 0 the error is multiplied by psi'(y) ~ 1/y^2.
inline double digamma_diff(double x, double y) {
  if (y < x) return -digamma_diff(y, x);
  const double d = y - x;
  // psi(x + 1) = psi(x) + 1/x, so each shift adds 1/x - 1/y = d/(x y) >= 0.
  double shifted = 0.0;
  while (x < 10.0) {
    shifted += d / (x * y);
    x += 1.0;
    y += 1.0;
  }
  // psi(y) ~ log y - 1/(2y) - sum_k B_2k / (2k y^2k). For x >= 10 the first
  // omitted term (k = 9) is below 2^-54 relative to the difference. Measured
  // against mpmath on 3000 random pairs: 0.7 ULP median, 5.9 ULP worst.
  static constexpr double kCoef[8] = {1.0 / 12,   -1.0 / 120,    1.0 / 252,
                                      -1.0 / 240, 1.0 / 132,     -691.0 / 32760,
                                      1.0 / 12,   -3617.0 / 8160};
  const double r = x / y, one_minus_r = d / y;
  const double inv_x2 = 1.0 / (x * x);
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
  return shifted + std::log1p(d / x) + d / (2.0 * x * y) + tail;
}

// Sets ga = dI/da and gb = dI/db for I = I_z(a, b), given that I. Requires
// a and b positive and finite (the callers check this first).
inline void inc_beta_grad_ab(double a, double b, double z, double I, double& ga,
                             double& gb) {
  if (!(z > 0.0 && z < 1.0)) {
    // At z = 0 and z = 1 keep Stan Math's result, including its non-finite
    // partials, so these endpoints behave as they do in CmdStan. No series
    // runs there.
    stan::math::grad_reg_inc_beta(
        ga, gb, a, b, z, stan::math::digamma(a), stan::math::digamma(b),
        stan::math::digamma(a + b), stan::math::beta(a, b));
    return;
  }
  // Both sides are B_x(p, q) = x^p (1-x)^q / p * F with
  // F = 2F1(p + q, 1; p + 1; x) = sum_k t_k, whose term ratio
  // (p + q + k) x / (p + 1 + k) moves monotonically from its k = 0 value to
  // x. I side: (p, q, x) = (a, b, z). Complement: (b, a, 1 - z). rho is the
  // largest term ratio; with rho < 1 the terms only decrease. At least one
  // side has rho < 1, since both failing would need a + b >= a + b + 2.
  const double A = a + b;
  const double rho_i = std::fmax(A * z / (a + 1.0), z);
  const double rho_c = std::fmax(A * (1.0 - z) / (b + 1.0), 1.0 - z);
  const double log_z = std::log(z), log1m_z = std::log1p(-z);
  // psi(A) - psi(a + 1) and psi(A) - psi(b), which the I side uses.
  const double dpsi_a1 = digamma_diff(a + 1.0, A);
  const double dpsi_b = digamma_diff(b, A);
  // Take the side with the smaller estimate of the absolute rounding error
  // of its partials, V * (sum of the magnitudes of the bracket's terms +
  // rounding of the series). V is that side's regularized value; the series
  // terms carry a relative error of about their index, whose mean is
  // kbar = rho / (1 - rho), on a d(log F) of about kbar log1p(kbar / A). The
  // complement's psi differences follow from psi(y + 1) = psi(y) + 1/y; they
  // are only estimates here, and are recomputed below if that side is taken.
  // A side with rho >= 1 (growing terms) is never taken.
  const auto series_error = [A](double rho) {
    const double kbar = rho / (1.0 - rho);
    return kbar * std::log1p(kbar / A);
  };
  const double logs = std::fabs(log_z) + std::fabs(log1m_z);
  bool complement;
  if (rho_i >= 1.0) {
    complement = true;
  } else if (rho_c >= 1.0) {
    complement = false;
  } else {
    const double error_i = I * (logs + std::fabs(dpsi_a1) + std::fabs(dpsi_b) +
                                series_error(rho_i));
    const double error_c =
        (1.0 - I) * (logs + std::fabs(dpsi_b - 1.0 / b) +
                     std::fabs(dpsi_a1 + 1.0 / a) + series_error(rho_c));
    complement = error_c < error_i;
  }
  const double p = complement ? b : a;
  const double q = complement ? a : b;
  const double x = complement ? 1.0 - z : z;
  // 1 - x is exact for x >= 1/2, and then (1 - x) - z is exact too, so
  // x + x_lo is 1 - z to twice the precision. Without it the rounding of x
  // would grow linearly with the term index.
  const double x_lo = complement ? (1.0 - x) - z : 0.0;
  const double log_x = complement ? log1m_z : log_z;
  const double log1m_x = complement ? log_z : log1m_z;
  const double rho = complement ? rho_c : rho_i;

  // t_{k+1} = t_k (A + k) x / (P1 + k), A = p + q, P1 = p + 1.
  // dF/dA = sum_k t_k S_k with S_k = sum_{j<k} 1/(A + j); dF/dP1 = -sum_k
  // t_k sum_{j<k} 1/(P1 + j). Their sum dF/dp is (1 - q) * sum_k t_k D_k
  // with D_k = sum_{j<k} 1/((A + j)(P1 + j)), which has no cancellation.
  const double P1 = p + 1.0;
  double t = 1.0, F = 1.0, dF_dA = 0.0, dF_dD = 0.0;
  double s_A = 0.0, s_D = 0.0;
  // Tail bounds after term k with all later ratios <= rho:
  //   sum_{m>0} t rho^m                    = t g,        g = rho/(1-rho)
  //   sum_{m>0} t rho^m (s + m inc)        = t (s g + inc g2), g2 = g/(1-rho)
  // where inc bounds each later increment of s. Stop once each is below
  // 2^-56 of its sum.
  const double g = rho / (1.0 - rho), g2 = g / (1.0 - rho);
  constexpr double kTol = 0x1p-56;
  // grad_2F1 stops after 1e6 terms without raising an error; so does this.
  constexpr int64_t kMaxTerms = 1000000;
  for (int64_t k = 0; k < kMaxTerms; ++k) {
    const double ak = A + static_cast<double>(k);
    const double bk = P1 + static_cast<double>(k);
    const double inv = 1.0 / (ak * bk);
    const double inv_a = bk * inv;  // 1/(A + k)
    s_A += inv_a;
    s_D += inv;
    const double ratio = ak * ak * inv;  // (A + k)/(P1 + k)
    t *= ratio * x + ratio * x_lo;
    F += t;
    dF_dA += t * s_A;
    dF_dD += t * s_D;
    if (t * g <= kTol * F && t * (s_A * g + inv_a * g2) <= kTol * dF_dA &&
        t * (s_D * g + inv * g2) <= kTol * dF_dD)
      break;
  }
  const double V =
      complement ? boost::math::ibetac(a, b, z, stan::math::boost_policy_t<>())
                 : I;
  // d log V / dp and d log V / dq.
  const double dpsi_p1 = complement ? digamma_diff(P1, A) : dpsi_a1;
  const double dpsi_q = complement ? digamma_diff(q, A) : dpsi_b;
  const double dlog_dp = (log_x + dpsi_p1) + (1.0 - q) * dF_dD / F;
  const double dlog_dq = (log1m_x + dpsi_q) + dF_dA / F;
  if (complement) {
    ga = -V * dlog_dq;
    gb = -V * dlog_dp;
  } else {
    ga = V * dlog_dp;
    gb = V * dlog_dq;
  }
}

}  // namespace dens
}  // namespace stanli

#endif  // STANLI_KERNELS_INC_BETA_GRAD_HPP
