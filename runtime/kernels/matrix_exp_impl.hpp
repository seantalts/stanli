// Shared pure-double matrix exponential evaluation and reverse-mode pullback
// used by matrix_spectral.cpp (OP_MATRIX_EXP) and library_matrix_exp.cpp
// (OP_MATRIX_EXP_MULTIPLY, OP_SCALE_MATRIX_EXP_MULTIPLY).
//
// Provides:
//   - matrix_exp_eval(arena, a, out): exp(a) for all n (1x1, 2x2 real/complex
//     closed forms, and scaling-and-squaring Pade backed by ScratchArena).
//   - matrix_exp_pullback(arena, a, g, adj): adj += L(a^T, g) via the 1x1 and
//     2x2 closed forms or direct reverse-mode Pade differentiation with
//     power-of-two seed normalization.
//
// LU factorizations and solves delegate to dense_blas::getrf_or_portable /
// getrs_or_portable, using dense_blas::portable::getrs when info != 0 to
// preserve IEEE 0/0 -> NaN parity on singular Pade denominators.
#ifndef STANLI_KERNELS_MATRIX_EXP_IMPL_HPP
#define STANLI_KERNELS_MATRIX_EXP_IMPL_HPP

#include <stanli/dense_blas.hpp>
#include <stanli/eigen_instances.hpp>
#include <stanli/kernel_types.hpp>

#include <stan/math/prim/fun/Eigen.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace stanli {
namespace matrix_exp_detail {

using MatD = Eigen::MatrixXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;

// Pade coefficients b[0..m] for each order that Eigen uses with doubles.
inline const double* pade_coefficients(int order) {
  static constexpr double b3[] = {120., 60., 12., 1.};
  static constexpr double b5[] = {30240., 15120., 3360., 420., 30., 1.};
  static constexpr double b7[] = {17297280., 8648640., 1995840., 277200.,
                                  25200.,    1512.,    56.,      1.};
  static constexpr double b9[] = {
      17643225600., 8821612800., 2075673600., 302702400., 30270240.,
      2162160.,     110880.,     3960.,       90.,        1.};
  static constexpr double b13[] = {64764752532480000.,
                                   32382376266240000.,
                                   7771770303897600.,
                                   1187353796428800.,
                                   129060195264000.,
                                   10559470521600.,
                                   670442572800.,
                                   33522128640.,
                                   1323241920.,
                                   40840800.,
                                   960960.,
                                   16380.,
                                   182.,
                                   1.};
  switch (order) {
    case 3:
      return b3;
    case 5:
      return b5;
    case 7:
      return b7;
    case 9:
      return b9;
    default:
      return b13;
  }
}

// The Pade order and number of squarings that matrix_exp_computeUV picks
// for a matrix of 1-norm l1norm.
inline void pade_order(double l1norm, int* order, int* squarings) {
  *squarings = 0;
  if (l1norm < 1.495585217958292e-002) {
    *order = 3;
  } else if (l1norm < 2.539398330063230e-001) {
    *order = 5;
  } else if (l1norm < 9.504178996162932e-001) {
    *order = 7;
  } else if (l1norm < 2.097847961257068e+000) {
    *order = 9;
  } else {
    *order = 13;
    std::frexp(l1norm / 5.371920351148152, squarings);
    if (*squarings < 0) *squarings = 0;
  }
}

inline constexpr int64_t kSmallPadeMax = 6;

inline void swap_piv_row(int64_t n, double* b, int64_t k, int64_t p) noexcept {
  if (p != k)
    for (int64_t j = 0; j < n; ++j) std::swap(b[k + j * n], b[p + j * n]);
}
inline bool inv_safe(double d) noexcept {
  const double ad = std::abs(d);
  return ad >= 1e-290 && ad <= 1e290;
}

// Fast partial-pivot LU for small square Pade denominators (n <= 6),
// matching dense_blas::portable::getrf (0-based piv, no zero-skipping so
// IEEE 0*inf / 0*NaN propagation matches Eigen's PartialPivLU).
inline int small_getrf(int64_t n, double* __restrict a,
                       int64_t* __restrict piv) noexcept {
  int info = 0;
  for (int64_t k = 0; k < n; ++k) {
    int64_t max_row = k;
    double max_val = std::abs(a[k + k * n]);
    for (int64_t i = k + 1; i < n; ++i)
      if (const double v = std::abs(a[i + k * n]); v > max_val)
        max_val = v, max_row = i;
    piv[k] = max_row;
    swap_piv_row(n, a, k, max_row);
    double* __restrict col = a + k * n;
    const double d = col[k];
    if (d != 0.0 && inv_safe(d)) {
      const double inv = 1.0 / d;
      for (int64_t i = k + 1; i < n; ++i) col[i] *= inv;
    } else if (d != 0.0) {
      for (int64_t i = k + 1; i < n; ++i) col[i] /= d;
    } else if (info == 0) {
      info = static_cast<int>(k + 1);
    }
    for (int64_t j = k + 1; j < n; ++j) {
      double* __restrict aj = a + j * n;
      const double akj = aj[k];
      for (int64_t i = k + 1; i < n; ++i) aj[i] -= col[i] * akj;
    }
  }
  return info;
}

inline void small_getrs(bool trans, int64_t n, const double* __restrict a,
                        const int64_t* __restrict piv,
                        double* __restrict b) noexcept {
  double inv_d[kSmallPadeMax];
  for (int64_t k = 0; k < n; ++k) {
    const double d = a[k + k * n];
    if (!inv_safe(d)) {
      dense_blas::portable::getrs(trans, n, n, a, n, piv, b, n);
      return;
    }
    inv_d[k] = 1.0 / d;
  }
  if (!trans) {
    for (int64_t k = 0; k < n; ++k) swap_piv_row(n, b, k, piv[k]);
    for (int64_t j = 0; j < n; ++j) {
      double* __restrict bj = b + j * n;
      for (int64_t k = 0; k < n; ++k) {
        const double x = bj[k];
        const double* __restrict ak = a + k * n;
        for (int64_t i = k + 1; i < n; ++i) bj[i] -= ak[i] * x;
      }
      for (int64_t k = n; k-- > 0;) {
        const double x = (bj[k] *= inv_d[k]);
        const double* __restrict ak = a + k * n;
        for (int64_t i = 0; i < k; ++i) bj[i] -= ak[i] * x;
      }
    }
    return;
  }
  for (int64_t j = 0; j < n; ++j) {
    double* __restrict bj = b + j * n;
    for (int64_t k = 0; k < n; ++k) {
      double s = bj[k];
      const double* __restrict ak = a + k * n;
      for (int64_t i = 0; i < k; ++i) s -= ak[i] * bj[i];
      bj[k] = s * inv_d[k];
    }
    for (int64_t k = n; k-- > 0;) {
      double s = bj[k];
      const double* __restrict ak = a + k * n;
      for (int64_t i = k + 1; i < n; ++i) s -= ak[i] * bj[i];
      bj[k] = s;
    }
  }
  for (int64_t k = n; k-- > 0;) swap_piv_row(n, b, k, piv[k]);
}

// Straight-line partial-pivot LU solve for 3x3 Pade denominators, matching
// small_getrs bit-for-bit (falls back to portable::getrs if !inv_safe(d)).
inline void getrs_3x3(bool trans, const double* __restrict a,
                      const int64_t* __restrict piv,
                      double* __restrict b) noexcept {
  const double d0 = a[0], d1 = a[4], d2 = a[8];
  if (!inv_safe(d0) || !inv_safe(d1) || !inv_safe(d2)) {
    dense_blas::portable::getrs(trans, 3, 3, a, 3, piv, b, 3);
    return;
  }
  const double i0 = 1.0 / d0, i1 = 1.0 / d1, i2 = 1.0 / d2;
  const double l10 = a[1], l20 = a[2], l21 = a[5];
  const double u01 = a[3], u02 = a[6], u12 = a[7];
  if (!trans) {
    for (int64_t k = 0; k < 3; ++k) swap_piv_row(3, b, k, piv[k]);
    for (int64_t j = 0; j < 3; ++j) {
      double* bj = b + j * 3;
      double y0 = bj[0], y1 = bj[1] - l10 * y0, y2 = bj[2] - l20 * y0;
      y2 -= l21 * y1;
      const double x2 = y2 * i2;
      y1 -= u12 * x2;
      y0 -= u02 * x2;
      const double x1 = y1 * i1;
      bj[0] = (y0 - u01 * x1) * i0;
      bj[1] = x1;
      bj[2] = x2;
    }
    return;
  }
  for (int64_t j = 0; j < 3; ++j) {
    double* bj = b + j * 3;
    const double y0 = bj[0] * i0;
    const double y1 = (bj[1] - u01 * y0) * i1;
    const double y2 = ((bj[2] - u02 * y0) - u12 * y1) * i2;
    const double x1 = y1 - l21 * y2;
    bj[0] = (y0 - l10 * x1) - l20 * y2;
    bj[1] = x1;
    bj[2] = y2;
  }
  for (int64_t k = 3; k-- > 0;) swap_piv_row(3, b, k, piv[k]);
}

inline void lu_solve_checked(int info, bool trans, int64_t n, int64_t nrhs,
                             const double* lu, const int64_t* piv,
                             double* rhs) {
  if (info == 0) {
    if (n == 3 && nrhs == 3)
      getrs_3x3(trans, lu, piv, rhs);
    else if (n <= kSmallPadeMax && nrhs == n)
      small_getrs(trans, n, lu, piv, rhs);
    else
      dense_blas::getrs_or_portable(trans, n, nrhs, lu, n, piv, rhs, n);
  } else {
    dense_blas::portable::getrs(trans, n, nrhs, lu, n, piv, rhs, n);
  }
}

// f0(z) = cosh(sqrt(z)) and f1(z) = sinh(sqrt(z)) / sqrt(z), with
// cos and sin for z < 0, and f1'(z). All three are entire functions of z.
// Writing A = mu I + N with mu = (a + d) / 2 gives N^2 = z I for
// z = ((a - d) / 2)^2 + b c, so exp(A) = e^mu (f0(z) I + f1(z) N).
// f0'(z) = f1(z) / 2 and f1'(z) = (f0(z) - f1(z)) / (2 z). Near z = 0 that
// quotient cancels, so for |z| < 1 f1' is its Taylor series
// sum_k (k + 1) z^k / (2k + 3)!, whose terms fall below 1e-22 by k = 10.
inline void exp_2x2_coefs(double z, double* f0, double* f1, double* f1p) {
  if (z > 0) {
    const double r = std::sqrt(z);
    *f0 = std::cosh(r);
    *f1 = std::sinh(r) / r;
  } else if (z < 0) {
    const double r = std::sqrt(-z);
    *f0 = std::cos(r);
    *f1 = std::sin(r) / r;
  } else {
    *f0 = 1;
    *f1 = 1;
  }
  if (std::abs(z) >= 1) {
    *f1p = (*f0 - *f1) / (2 * z);
    return;
  }
  double sum = 0, zk = 1, fact = 6;  // fact = (2k + 3)!
  for (int k = 0; k <= 10; ++k) {
    sum += (k + 1) * zk / fact;
    zk *= z;
    fact *= (2 * k + 4) * (2 * k + 5);
  }
  *f1p = sum;
}

// Scales m in place by a power of 2 so that its largest magnitude lies in
// [0.5, 1), adding the exponent to *shift, when that magnitude is finite,
// nonzero and outside [1e-100, 1e100]. The scaling is exact, and the
// pullbacks are linear in the seed, so callers undo it with ldexp at the end.
template <typename M>
inline void normalize_pow2(M& m, int* shift) {
  const double mx = m.cwiseAbs().maxCoeff();
  if (!(mx > 0) || !std::isfinite(mx) || (mx >= 1e-100 && mx <= 1e100)) return;
  int k;
  std::frexp(mx, &k);
  m = m.unaryExpr([k](double x) { return std::ldexp(x, -k); });
  *shift += k;
}

inline bool matrix_exp_2x2_fwd(const double* m, double* out) {
  // Column-major: m = {a, c, b, d} for [[a, b], [c, d]].
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d))
    return false;
  if (b == 0.0 && c == 0.0) {
    out[0] = std::exp(a);
    out[1] = 0.0;
    out[2] = 0.0;
    out[3] = std::exp(d);
    return true;
  }
  const double half_diff = 0.5 * (a - d);
  const double bc = b * c;
  const double kMinNorm = std::numeric_limits<double>::min();
  if (b != 0.0 && c != 0.0 && !(std::abs(bc) >= kMinNorm)) return false;
  const double z = half_diff * half_diff + bc;
  if (!std::isfinite(z) || !(z > 0.0)) return false;
  double r00, r10, r01, r11;
  if (z >= 1.0) {
    // Spectral form exp(A) = e1 P1 + e2 P2 with Vieta-stabilized eigenvalues
    // to avoid catastrophic cancellation in delta*cosh - (a-d)*sinh when
    // eigenvalues are far apart (e.g. diag(100, 0) or skewed 2x2 matrices).
    const double delta = std::sqrt(z);
    const double mu = 0.5 * (a + d);
    const double bc_err = std::fma(-b, c, bc);
    const double det = std::fma(a, d, -bc) + bc_err;
    double lam1 = mu + delta, lam2 = mu - delta;
    if (std::isfinite(det)) {
      if (mu >= 0.0 && lam1 != 0.0)
        lam2 = det / lam1;
      else if (mu < 0.0 && lam2 != 0.0)
        lam1 = det / lam2;
    }
    const double e1 = std::exp(lam1), e2 = std::exp(lam2);
    const double dd = e1 * (-std::expm1(-2.0 * delta)) / (2.0 * delta);
    const double inv = 1.0 / (2.0 * delta);
    double p1_00, p1_11;
    if (half_diff >= 0.0) {
      p1_00 = 0.5 + half_diff * inv;
      p1_11 = bc / (2.0 * delta * (delta + half_diff));
    } else {
      p1_00 = bc / (2.0 * delta * (delta - half_diff));
      p1_11 = 0.5 - half_diff * inv;
    }
    if (b != 0.0 && c != 0.0 &&
        !(std::abs(p1_00) >= kMinNorm && std::abs(p1_11) >= kMinNorm))
      return false;
    r00 = e1 * p1_00 + e2 * p1_11;
    r11 = e1 * p1_11 + e2 * p1_00;
    r10 = c * dd;
    r01 = b * dd;
  } else {
    double f0, f1, f1p;
    exp_2x2_coefs(z, &f0, &f1, &f1p);
    const double mu = 0.5 * (a + d);
    const double e = std::exp(mu);
    const double ef1 = e * f1;
    r00 = e * (f0 + f1 * half_diff);
    r10 = ef1 * c;
    r01 = ef1 * b;
    r11 = e * (f0 - f1 * half_diff);
  }
  if (std::isnan(r00) || std::isnan(r10) || std::isnan(r01) || std::isnan(r11))
    return false;
  out[0] = r00;
  out[1] = r10;
  out[2] = r01;
  out[3] = r11;
  return true;
}

inline bool matrix_exp_2x2_complex_fwd(const double* m, double* out) {
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d))
    return false;
  const double half_diff = 0.5 * (a - d);
  const double z = half_diff * half_diff + b * c;
  if (!std::isfinite(z) || std::abs(z) > 1e12) return false;
  double f0, f1, f1p;
  exp_2x2_coefs(z, &f0, &f1, &f1p);
  const double mu = 0.5 * (a + d);
  const double e = std::exp(mu);
  if (std::abs(mu) >= 700.0 || !std::isfinite(e) ||
      !(e >= std::numeric_limits<double>::min()) || !std::isfinite(f0) ||
      !std::isfinite(f1))
    return false;
  const double ef1 = e * f1;
  const double r00 = e * (f0 + f1 * half_diff);
  const double r10 = ef1 * c;
  const double r01 = ef1 * b;
  const double r11 = e * (f0 - f1 * half_diff);
  if (!std::isfinite(r00) || !std::isfinite(r10) || !std::isfinite(r01) ||
      !std::isfinite(r11))
    return false;
  out[0] = r00;
  out[1] = r10;
  out[2] = r01;
  out[3] = r11;
  return true;
}

// The reverse of the forward's 2 x 2 closed form. Returns false, with no
// adjoint added, when the closed form gives a NaN and the forward fell back
// to the Pade approximant. For |z| < 1 this differentiates
// e^mu (f0(z) I + f1(z) N) in z to avoid dividing by delta = 2 sqrt(z).
inline bool matrix_exp_2x2_bwd(const double* m, const double* g_in,
                               double* adj) {
  // Column-major: m = {a, c, b, d} for [[a, b], [c, d]].
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d))
    return false;
  if (b == 0.0 && c == 0.0) {
    const double e0 = std::exp(a), e1 = std::exp(d);
    const double dd = (a == d)  ? e0
                      : (a > d) ? e0 * (-std::expm1(d - a)) / (a - d)
                                : e1 * (-std::expm1(a - d)) / (d - a);
    if (!std::isfinite(e0) || !(e0 > 0.0) || !std::isfinite(e1) ||
        !(e1 > 0.0) || !std::isfinite(dd))
      return false;
    adj[0] += g_in[0] * e0;
    adj[1] += g_in[1] * dd;
    adj[2] += g_in[2] * dd;
    adj[3] += g_in[3] * e1;
    return true;
  }
  // The pullback is linear in G, so a G near the double range limits runs
  // scaled by a power of 2 (1e308 I overflowed g00 + g11).
  const double half_diff = 0.5 * (a - d);
  const double bc = b * c;
  const double kMinNorm = std::numeric_limits<double>::min();
  if (b != 0.0 && c != 0.0 && !(std::abs(bc) >= kMinNorm)) return false;
  const double z = half_diff * half_diff + bc;
  if (!std::isfinite(z) || !(z > 0.0)) return false;
  Eigen::Matrix2d gs = Eigen::Map<const Eigen::Matrix2d>(g_in);
  int shift = 0;
  normalize_pow2(gs, &shift);
  const double* g = gs.data();
  const double g00 = g[0], g10 = g[1], g01 = g[2], g11 = g[3];
  Eigen::Matrix2d r;
  if (z >= 1) {
    // Distinct real eigenvalues lam1,2 = mu +- delta, delta = sqrt(z) >= 1.
    // Use the spectral form exp(A) = e1 P1 + e2 P2 to avoid cancellation when
    // eigenvalues are far apart.
    const double delta = std::sqrt(z);
    const double mu = 0.5 * (a + d);
    const double bc_err = std::fma(-b, c, bc);
    const double det = std::fma(a, d, -bc) + bc_err;
    double lam1 = mu + delta, lam2 = mu - delta;
    if (std::isfinite(det)) {
      if (mu >= 0)
        lam2 = det / lam1;
      else
        lam1 = det / lam2;
    }
    double e1 = std::exp(lam1), e2 = std::exp(lam2);
    double dd = e1 * (-std::expm1(-2 * delta)) / (2 * delta);
    // Keep exp(lam1) near unity so multiplying by normalized G and P1/P2
    // cannot overflow when lam1 ~ 708 and G was scaled up from a tiny seed.
    if (std::isfinite(e1) && e1 > 0) {
      int eshift = 0;
      (void)std::frexp(e1, &eshift);
      e1 = std::ldexp(e1, -eshift);
      e2 = std::ldexp(e2, -eshift);
      dd = std::ldexp(dd, -eshift);
      shift += eshift;
    }
    const double inv = 1 / (2 * delta);
    Eigen::Matrix2d p1;
    if (half_diff >= 0) {
      p1(0, 0) = 0.5 + half_diff * inv;
      p1(1, 1) = bc / (2 * delta * (delta + half_diff));
    } else {
      p1(0, 0) = bc / (2 * delta * (delta - half_diff));
      p1(1, 1) = 0.5 - half_diff * inv;
    }
    p1(0, 1) = b * inv;
    p1(1, 0) = c * inv;
    Eigen::Matrix2d p2;
    p2 << p1(1, 1), -p1(0, 1), -p1(1, 0), p1(0, 0);
    const Eigen::Matrix2d q1 = p1.transpose(), q2 = p2.transpose();
    r = e1 * (q1 * gs * q1) + e2 * (q2 * gs * q2) +
        dd * (q1 * gs * q2 + q2 * gs * q1);
  } else {
    double f0, f1, f1p;
    exp_2x2_coefs(z, &f0, &f1, &f1p);
    double e = std::exp(0.5 * (a + d));
    if (std::isfinite(e) && e > 0) {
      int eshift = 0;
      (void)std::frexp(e, &eshift);
      e = std::ldexp(e, -eshift);
      shift += eshift;
    }
    const double gd = g00 - g11;
    const double s = g00 + g11;
    const double t = half_diff * gd + b * g01 + c * g10;
    const double mu_b = e * (f0 * s + f1 * t);
    const double z_b = e * (0.5 * f1 * s + f1p * t);
    const double ef1 = e * f1;
    const double hd_b = 2 * half_diff * z_b + ef1 * gd;
    r << 0.5 * mu_b + 0.5 * hd_b, z_b * c + ef1 * g01, z_b * b + ef1 * g10,
        0.5 * mu_b - 0.5 * hd_b;
  }
  if (std::isnan(r.data()[0]) || std::isnan(r.data()[1]) ||
      std::isnan(r.data()[2]) || std::isnan(r.data()[3]))
    return false;
  for (int i = 0; i < 4; ++i) adj[i] += std::ldexp(r.data()[i], shift);
  return true;
}

// Zero-heap closed-form reverse for 2 x 2 matrices with disc <= 0 (complex
// conjugate or repeated eigenvalues). Returns false to fall back to Pade on
// non-finite inputs, extreme |z|, or underflowing/overflowing exp(mu).
inline bool matrix_exp_2x2_complex_bwd(const double* m, const double* g_in,
                                       double* adj) {
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
      !std::isfinite(d))
    return false;
  const double half_diff = 0.5 * (a - d);
  const double z = half_diff * half_diff + b * c;
  if (!std::isfinite(z) || std::abs(z) > 1e12) return false;
  double f0, f1, f1p;
  exp_2x2_coefs(z, &f0, &f1, &f1p);
  if (!std::isfinite(f0) || !std::isfinite(f1) || !std::isfinite(f1p))
    return false;
  const double mu = 0.5 * (a + d);
  double e = std::exp(mu);
  if (std::abs(mu) >= 700.0 || !std::isfinite(e) ||
      !(e >= std::numeric_limits<double>::min()))
    return false;
  Eigen::Matrix2d gs = Eigen::Map<const Eigen::Matrix2d>(g_in);
  int shift = 0;
  normalize_pow2(gs, &shift);
  int eshift = 0;
  (void)std::frexp(e, &eshift);
  e = std::ldexp(e, -eshift);
  shift += eshift;
  const double* g = gs.data();
  const double g00 = g[0], g10 = g[1], g01 = g[2], g11 = g[3];
  const double gd = g00 - g11;
  const double s = g00 + g11;
  const double t = half_diff * gd + b * g01 + c * g10;
  const double mu_b = e * (f0 * s + f1 * t);
  const double z_b = e * (0.5 * f1 * s + f1p * t);
  const double ef1 = e * f1;
  const double hd_b = 2 * half_diff * z_b + ef1 * gd;
  const double r0 = 0.5 * mu_b + 0.5 * hd_b;
  const double r1 = z_b * b + ef1 * g10;
  const double r2 = z_b * c + ef1 * g01;
  const double r3 = 0.5 * mu_b - 0.5 * hd_b;
  if (std::isnan(r0) || std::isnan(r1) || std::isnan(r2) || std::isnan(r3))
    return false;
  adj[0] += std::ldexp(r0, shift);
  adj[1] += std::ldexp(r1, shift);
  adj[2] += std::ldexp(r2, shift);
  adj[3] += std::ldexp(r3, shift);
  return true;
}

template <bool TransA, bool TransB>
inline void dgemm_3x3(double* __restrict out, const double* __restrict a,
                      const double* __restrict b, bool zero) noexcept {
  constexpr int64_t sai = TransA ? 3 : 1, sak = TransA ? 1 : 3;
  constexpr int64_t sbk = TransB ? 3 : 1, sbj = TransB ? 1 : 3;
  for (int64_t j = 0; j < 3; ++j) {
    const double b0 = b[0 * sbk + j * sbj];
    const double b1 = b[1 * sbk + j * sbj];
    const double b2 = b[2 * sbk + j * sbj];
    for (int64_t i = 0; i < 3; ++i) {
      const double s = a[i * sai + 0 * sak] * b0 + a[i * sai + 1 * sak] * b1 +
                       a[i * sai + 2 * sak] * b2;
      out[i + j * 3] = zero ? s : (out[i + j * 3] + s);
    }
  }
}

inline void dgemm_sq(double* __restrict out, int64_t n,
                     const double* __restrict a, bool trans_a,
                     const double* __restrict b, bool trans_b,
                     double beta = 0.0) {
  if (n <= kSmallPadeMax && (beta == 0.0 || beta == 1.0) &&
      !(trans_a && trans_b)) {
    const bool zero = beta == 0.0;
    if (n == 3) {
      if (!trans_a && !trans_b)
        dgemm_3x3<false, false>(out, a, b, zero);
      else if (!trans_a)
        dgemm_3x3<false, true>(out, a, b, zero);
      else
        dgemm_3x3<true, false>(out, a, b, zero);
      return;
    }
    if (!trans_a) {
      double acc[kSmallPadeMax];
      for (int64_t j = 0; j < n; ++j) {
        double* __restrict cj = out + j * n;
        if (zero)
          for (int64_t i = 0; i < n; ++i) acc[i] = 0.0;
        else
          for (int64_t i = 0; i < n; ++i) acc[i] = cj[i];
        for (int64_t k = 0; k < n; ++k) {
          const double bkj = trans_b ? b[j + k * n] : b[k + j * n];
          const double* __restrict ak = a + k * n;
          for (int64_t i = 0; i < n; ++i) acc[i] += ak[i] * bkj;
        }
        for (int64_t i = 0; i < n; ++i) cj[i] = acc[i];
      }
      return;
    }
    for (int64_t j = 0; j < n; ++j) {
      const double* __restrict bj = b + j * n;
      double* __restrict cj = out + j * n;
      for (int64_t i = 0; i < n; ++i) {
        const double* __restrict ai = a + i * n;
        double s = 0.0;
        for (int64_t k = 0; k < n; ++k) s += ai[k] * bj[k];
        cj[i] = zero ? s : (cj[i] + s);
      }
    }
    return;
  }
  stanli::eigen_dgemm_into(out, n, n, n, a, n, trans_a, b, n, trans_b, 1.0,
                           beta);
}

inline double col_l1_norm(const double* a, int64_t n) {
  double best = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    double s = 0.0;
    const double* col = a + j * n;
    for (int64_t i = 0; i < n; ++i) s += std::abs(col[i]);
    if (!(s <= best)) best = s;
  }
  return best;
}

inline void pade_lincomb2(double* dst, size_t nn, double c1, const double* m1,
                          double c2, const double* m2) {
  for (size_t i = 0; i < nn; ++i) dst[i] = c1 * m1[i] + c2 * m2[i];
}

inline void pade_axpy_lincomb2(double* dst, size_t nn, double c1,
                               const double* m1, double c2, const double* m2) {
  for (size_t i = 0; i < nn; ++i) dst[i] += c1 * m1[i] + c2 * m2[i];
}

inline void pade_lincomb3(double* dst, size_t nn, double c1, const double* m1,
                          double c2, const double* m2, double c3,
                          const double* m3) {
  for (size_t i = 0; i < nn; ++i)
    dst[i] = (c1 * m1[i] + c2 * m2[i]) + c3 * m3[i];
}

inline void pade_axpy_lincomb3(double* dst, size_t nn, double c1,
                               const double* m1, double c2, const double* m2,
                               double c3, const double* m3) {
  for (size_t i = 0; i < nn; ++i)
    dst[i] += (c1 * m1[i] + c2 * m2[i]) + c3 * m3[i];
}

inline void pade_add_diag(double* m, int64_t n, double d) {
  for (int64_t i = 0; i < n; ++i) m[i + i * n] += d;
}

struct PadeState {
  int64_t n = 0;
  size_t nn = 0;
  int order = 13;
  int s = 0;
  int top = 3;
  const double* b = nullptr;
  const double* a_ptr = nullptr;
  double* p_ptrs[5] = {};
  double* tmp_ptr = nullptr;
  double* v_ptr = nullptr;
  double* u_ptr = nullptr;
  double* t1_ptr = nullptr;
  double* t2_ptr = nullptr;
  double* denom_ptr = nullptr;
  int64_t* piv = nullptr;
  int info = 0;
};

// Shared Pade setup: computes A^(2j), U, V, LU(V - U), and stores r0 =
// (V - U)^-1 (U + V) in `r0_out`. Uses plain loops instead of Eigen sparse/
// matrix expression templates to avoid duplicate codegen in fwd and bwd.
inline PadeState pade_setup(ScratchMark& mark, const CMapM& a_in,
                            double* r0_out, bool save_t12) {
  PadeState st;
  st.n = a_in.rows();
  st.nn = static_cast<size_t>(st.n) * static_cast<size_t>(st.n);
  const double l1norm = col_l1_norm(a_in.data(), st.n);
  if (std::isfinite(l1norm)) pade_order(l1norm, &st.order, &st.s);
  st.b = pade_coefficients(st.order);
  st.top = st.order == 13 ? 3 : st.order / 2;

  st.a_ptr = a_in.data();
  if (st.s > 0) {
    double* a_scaled = mark.alloc<double>(st.nn);
    for (size_t i = 0; i < st.nn; ++i)
      a_scaled[i] = std::ldexp(a_in.data()[i], -st.s);
    st.a_ptr = a_scaled;
  }

  for (int j = 1; j <= st.top; ++j) st.p_ptrs[j] = mark.alloc<double>(st.nn);
  dgemm_sq(st.p_ptrs[1], st.n, st.a_ptr, false, st.a_ptr, false);
  for (int j = 2; j <= st.top; ++j)
    dgemm_sq(st.p_ptrs[j], st.n, st.p_ptrs[j - 1], false, st.p_ptrs[1], false);

  st.tmp_ptr = mark.alloc<double>(st.nn);
  st.v_ptr = mark.alloc<double>(st.nn);
  st.u_ptr = mark.alloc<double>(st.nn);
  const double* b = st.b;
  if (st.order == 13) {
    st.t1_ptr = mark.alloc<double>(st.nn);
    st.t2_ptr = save_t12 ? mark.alloc<double>(st.nn) : st.t1_ptr;
    pade_lincomb3(st.t1_ptr, st.nn, b[13], st.p_ptrs[3], b[11], st.p_ptrs[2],
                  b[9], st.p_ptrs[1]);
    dgemm_sq(st.tmp_ptr, st.n, st.p_ptrs[3], false, st.t1_ptr, false);
    pade_axpy_lincomb3(st.tmp_ptr, st.nn, b[7], st.p_ptrs[3], b[5],
                       st.p_ptrs[2], b[3], st.p_ptrs[1]);
    pade_lincomb3(st.t2_ptr, st.nn, b[12], st.p_ptrs[3], b[10], st.p_ptrs[2],
                  b[8], st.p_ptrs[1]);
    dgemm_sq(st.v_ptr, st.n, st.p_ptrs[3], false, st.t2_ptr, false);
    pade_axpy_lincomb3(st.v_ptr, st.nn, b[6], st.p_ptrs[3], b[4], st.p_ptrs[2],
                       b[2], st.p_ptrs[1]);
  } else {
    for (size_t i = 0; i < st.nn; ++i) {
      st.tmp_ptr[i] = b[3] * st.p_ptrs[1][i];
      st.v_ptr[i] = b[2] * st.p_ptrs[1][i];
    }
    for (int j = 2; j <= st.top; ++j) {
      const double* pj = st.p_ptrs[j];
      const double c_odd = b[2 * j + 1], c_even = b[2 * j];
      for (size_t i = 0; i < st.nn; ++i) {
        st.tmp_ptr[i] += c_odd * pj[i];
        st.v_ptr[i] += c_even * pj[i];
      }
    }
  }
  pade_add_diag(st.tmp_ptr, st.n, b[1]);
  pade_add_diag(st.v_ptr, st.n, b[0]);
  dgemm_sq(st.u_ptr, st.n, st.a_ptr, false, st.tmp_ptr, false);

  st.denom_ptr = mark.alloc<double>(st.nn);
  st.piv = mark.alloc<int64_t>(static_cast<size_t>(st.n));
  pade_lincomb2(st.denom_ptr, st.nn, 1.0, st.v_ptr, -1.0, st.u_ptr);
  st.info = st.n <= kSmallPadeMax ? small_getrf(st.n, st.denom_ptr, st.piv)
                                  : dense_blas::getrf_or_portable(
                                        st.n, st.n, st.denom_ptr, st.n, st.piv);

  pade_lincomb2(r0_out, st.nn, 1.0, st.u_ptr, 1.0, st.v_ptr);
  lu_solve_checked(st.info, /*trans=*/false, st.n, st.n, st.denom_ptr, st.piv,
                   r0_out);
  return st;
}

inline void matrix_exp_pade_fwd(ScratchArena* arena, const CMapM& a_in,
                                MapM out) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  ScratchMark mark(arena);
  double* r0_ptr = mark.alloc<double>(nn);
  const PadeState st = pade_setup(mark, a_in, r0_ptr, /*save_t12=*/false);
  if (st.s == 0) {
    std::copy_n(r0_ptr, nn, out.data());
    return;
  }
  double* cur_ptr = r0_ptr;
  double* next_ptr = mark.alloc<double>(nn);
  for (int k = 0; k < st.s; ++k) {
    if (k == st.s - 1) {
      dgemm_sq(out.data(), n, cur_ptr, false, cur_ptr, false);
    } else {
      dgemm_sq(next_ptr, n, cur_ptr, false, cur_ptr, false);
      std::swap(cur_ptr, next_ptr);
    }
  }
}

// adj(A) += the reverse of exp(A) by scaling and squaring, for output
// adjoint g, backed by the scratch arena (zero heap allocation).
inline void matrix_exp_pade_bwd(ScratchArena* arena, const CMapM& a_in,
                                const CMapM& g, MapM adj) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  ScratchMark mark(arena);
  double* r0_ptr = mark.alloc<double>(nn);
  const PadeState st = pade_setup(mark, a_in, r0_ptr, /*save_t12=*/true);

  // r[k]: the approximant squared k times; r[0] is always kept for R' in the
  // quotient pullback below.
  const int r_count = st.s > 0 ? st.s : 1;
  double** r_ptrs = mark.alloc<double*>(static_cast<size_t>(r_count));
  r_ptrs[0] = r0_ptr;
  for (int k = 1; k < r_count; ++k) r_ptrs[k] = mark.alloc<double>(nn);
  for (int k = 1; k < st.s; ++k)
    dgemm_sq(r_ptrs[k], n, r_ptrs[k - 1], false, r_ptrs[k - 1], false);

  // Reverse: r[k] = r[k-1]^2, so adj r[k-1] = G r[k-1]' + r[k-1]' G.
  // Renormalize at the start and after each step to preserve extreme scales
  // (e.g. diag(700, -700, 0)).
  int shift = -st.s;
  double* gk_ptr = mark.alloc<double>(nn);
  std::copy_n(g.data(), nn, gk_ptr);
  auto norm_buf = [&](double* p) {
    MapM view(p, n, n);
    normalize_pow2(view, &shift);
  };
  norm_buf(gk_ptr);
  if (st.s > 0) {
    double* gk_tmp = mark.alloc<double>(nn);
    for (int k = st.s; k >= 1; --k) {
      dgemm_sq(gk_tmp, n, gk_ptr, false, r_ptrs[k - 1], true, 0.0);
      dgemm_sq(gk_tmp, n, r_ptrs[k - 1], true, gk_ptr, false, 1.0);
      std::swap(gk_ptr, gk_tmp);
      norm_buf(gk_ptr);
    }
  }
  // R = D^-1 N, N = U + V, D = V - U: W = D^-T G, adj N = W, adj D = -W R'.
  lu_solve_checked(st.info, /*trans=*/true, n, n, st.denom_ptr, st.piv, gk_ptr);
  norm_buf(gk_ptr);
  double* w_rt = mark.alloc<double>(nn);
  double* u_b = mark.alloc<double>(nn);
  double* v_b = mark.alloc<double>(nn);
  dgemm_sq(w_rt, n, gk_ptr, false, r0_ptr, true);
  pade_lincomb2(u_b, nn, 1.0, gk_ptr, 1.0, w_rt);
  pade_lincomb2(v_b, nn, 1.0, gk_ptr, -1.0, w_rt);

  // U = A tmp.
  double* a_b = mark.alloc<double>(nn);
  double* tmp_b = mark.alloc<double>(nn);
  dgemm_sq(a_b, n, u_b, false, st.tmp_ptr, true);
  dgemm_sq(tmp_b, n, st.a_ptr, true, u_b, false);

  const double* b = st.b;
  double* pb_ptrs[5] = {};
  for (int j = 1; j <= st.top; ++j) {
    pb_ptrs[j] = mark.alloc<double>(nn);
    pade_lincomb2(pb_ptrs[j], nn, b[2 * j + 1], tmp_b, b[2 * j], v_b);
  }
  if (st.order == 13) {
    dgemm_sq(pb_ptrs[3], n, tmp_b, false, st.t1_ptr, true, 1.0);
    dgemm_sq(pb_ptrs[3], n, v_b, false, st.t2_ptr, true, 1.0);
    double* t1_b = w_rt;
    double* t2_b = u_b;
    dgemm_sq(t1_b, n, st.p_ptrs[3], true, tmp_b, false);
    dgemm_sq(t2_b, n, st.p_ptrs[3], true, v_b, false);
    pade_axpy_lincomb2(pb_ptrs[3], nn, b[13], t1_b, b[12], t2_b);
    pade_axpy_lincomb2(pb_ptrs[2], nn, b[11], t1_b, b[10], t2_b);
    pade_axpy_lincomb2(pb_ptrs[1], nn, b[9], t1_b, b[8], t2_b);
  }
  // p[j] = p[j-1] A2 for j >= 2.
  for (int j = st.top; j >= 2; --j) {
    dgemm_sq(pb_ptrs[j - 1], n, pb_ptrs[j], false, st.p_ptrs[1], true, 1.0);
    dgemm_sq(pb_ptrs[1], n, st.p_ptrs[j - 1], true, pb_ptrs[j], false, 1.0);
  }
  // A2 = A A.
  dgemm_sq(a_b, n, pb_ptrs[1], false, st.a_ptr, true, 1.0);
  dgemm_sq(a_b, n, st.a_ptr, true, pb_ptrs[1], false, 1.0);
  // Undo the power-of-2 scaling, including the 2^-s of A = 2^-s A_in.
  for (size_t i = 0; i < nn; ++i) adj.data()[i] += std::ldexp(a_b[i], shift);
}

// Closed-form exp(A) for lower block-triangular 3x3 A = [[a, 0], [u, B]]
// (m[3] == 0 && m[6] == 0): E = exp(B), w = (E - e^a I) (B - a I)^-1 u.
// Falls back to Pade on near-singular (B - a I), cancellation, or extreme a.
inline bool matrix_exp_3x3_block_fwd(const double* m, double* out) {
  const double a = m[0], u0 = m[1], u1 = m[2];
  const double b[4] = {m[4], m[5], m[7], m[8]};
  if (!std::isfinite(a) || !std::isfinite(u0) || !std::isfinite(u1) ||
      std::abs(a) >= 700.0)
    return false;
  const double ea = std::exp(a);
  if (!std::isfinite(ea) || !(ea > 0.0)) return false;
  double e[4];
  const double disc = (b[0] - b[3]) * (b[0] - b[3]) + 4.0 * b[2] * b[1];
  const bool ok2 =
      disc > 0 ? matrix_exp_2x2_fwd(b, e) : matrix_exp_2x2_complex_fwd(b, e);
  if (!ok2 || !std::isfinite(e[0]) || !std::isfinite(e[1]) ||
      !std::isfinite(e[2]) || !std::isfinite(e[3]))
    return false;
  double w0 = 0.0, w1 = 0.0;
  if (u0 != 0.0 || u1 != 0.0) {
    const double m00 = b[0] - a, m10 = b[1], m01 = b[2], m11 = b[3] - a;
    const double p = m01 * m10;
    const double det = std::fma(m00, m11, -p) + std::fma(-m01, m10, p);
    const double nm = std::max(std::max(std::abs(m00), std::abs(m10)),
                               std::max(std::abs(m01), std::abs(m11)));
    if (!(nm >= 1e-140) || !inv_safe(det) || !(std::abs(det) > 1e-4 * nm * nm))
      return false;
    constexpr double kMinNorm = std::numeric_limits<double>::min();
    const double idet = 1.0 / det;
    const double s00 = m11 * idet, s01 = -m01 * idet;
    const double s10 = -m10 * idet, s11 = m00 * idet;
    if ((m11 != 0.0 && !(std::abs(s00) >= kMinNorm)) ||
        (m01 != 0.0 && !(std::abs(s01) >= kMinNorm)) ||
        (m10 != 0.0 && !(std::abs(s10) >= kMinNorm)) ||
        (m00 != 0.0 && !(std::abs(s11) >= kMinNorm)))
      return false;
    const double x0 = s00 * u0 + s01 * u1;
    const double x1 = s10 * u0 + s11 * u1;
    w0 = (e[0] - ea) * x0 + e[2] * x1;
    w1 = e[1] * x0 + (e[3] - ea) * x1;
    const double b0 =
        (std::abs(e[0]) + ea) * std::abs(x0) + std::abs(e[2]) * std::abs(x1);
    const double b1 =
        std::abs(e[1]) * std::abs(x0) + (std::abs(e[3]) + ea) * std::abs(x1);
    const bool ok0 =
        b0 >= kMinNorm
            ? (std::abs(w0) >= 1e-3 * b0 && std::abs(w0) >= kMinNorm)
            : (b0 == 0.0 && (u0 == 0.0 || m11 == 0.0) &&
               (u1 == 0.0 || m01 == 0.0) && (e[2] == 0.0 || x1 == 0.0));
    const bool ok1 =
        b1 >= kMinNorm
            ? (std::abs(w1) >= 1e-3 * b1 && std::abs(w1) >= kMinNorm)
            : (b1 == 0.0 && (u0 == 0.0 || m10 == 0.0) &&
               (u1 == 0.0 || m00 == 0.0) && (e[1] == 0.0 || x0 == 0.0));
    if (!std::isfinite(s00) || !std::isfinite(s01) || !std::isfinite(s10) ||
        !std::isfinite(s11) || !std::isfinite(x0) || !std::isfinite(x1) ||
        !std::isfinite(w0) || !std::isfinite(w1) ||
        (x0 != 0.0 && std::abs(x0) < kMinNorm) ||
        (x1 != 0.0 && std::abs(x1) < kMinNorm) || !ok0 || !ok1)
      return false;
  }
  out[0] = ea;
  out[1] = w0;
  out[2] = w1;
  out[3] = 0.0;
  out[4] = e[0];
  out[5] = e[1];
  out[6] = 0.0;
  out[7] = e[2];
  out[8] = e[3];
  return true;
}

}  // namespace matrix_exp_detail

// Evaluates out = exp(a) for any square matrix dimension n backed by `arena`.
// `out` must not alias `a`.
inline void matrix_exp_eval(ScratchArena* arena,
                            Eigen::Map<const Eigen::MatrixXd> a,
                            Eigen::Map<Eigen::MatrixXd> out) {
  const int64_t n = a.rows();
  if (n == 0) return;
  const double* m = a.data();
  if (n == 1) {
    out.data()[0] = std::exp(m[0]);
    return;
  }
  if (n == 2) {
    const double disc = (m[0] - m[3]) * (m[0] - m[3]) + 4 * m[2] * m[1];
    if (disc > 0 && matrix_exp_detail::matrix_exp_2x2_fwd(m, out.data()))
      return;
    if (disc <= 0 &&
        matrix_exp_detail::matrix_exp_2x2_complex_fwd(m, out.data()))
      return;
  }
  if (n == 3 && m[3] == 0.0 && m[6] == 0.0 &&
      matrix_exp_detail::matrix_exp_3x3_block_fwd(m, out.data()))
    return;
  matrix_exp_detail::matrix_exp_pade_fwd(arena, a, out);
}

// Accumulates adj += D exp(a)^*[g] (equivalently the Frechet derivative
// L(a^T, g)) for any square matrix dimension n backed by `arena`.
inline void matrix_exp_pullback(ScratchArena* arena,
                                Eigen::Map<const Eigen::MatrixXd> a,
                                Eigen::Map<const Eigen::MatrixXd> g,
                                Eigen::Map<Eigen::MatrixXd> adj) {
  const int64_t n = a.rows();
  if (n == 0) return;
  const double* m = a.data();
  const double* gp = g.data();
  if (n == 1) {
    // Keep exact std::exp only well inside the double range; near or past
    // overflow/underflow fall through to scaled matrix_exp_pade_bwd so
    // representable gradients stay finite.
    const double e = std::exp(m[0]);
    if (std::abs(m[0]) < 700.0 && std::isfinite(e) && e > 0.0) {
      adj.data()[0] += gp[0] * e;
      return;
    }
  }
  if (n == 2) {
    const double disc = (m[0] - m[3]) * (m[0] - m[3]) + 4 * m[2] * m[1];
    if (disc > 0 && matrix_exp_detail::matrix_exp_2x2_bwd(m, gp, adj.data()))
      return;
    if (disc <= 0 &&
        matrix_exp_detail::matrix_exp_2x2_complex_bwd(m, gp, adj.data()))
      return;
  }
  matrix_exp_detail::matrix_exp_pade_bwd(arena, a, g, adj);
}

}  // namespace stanli

#endif  // STANLI_KERNELS_MATRIX_EXP_IMPL_HPP
