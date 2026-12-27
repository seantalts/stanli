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

inline void lu_solve_checked(int info, bool trans, int64_t n, int64_t nrhs,
                             const double* lu, const int64_t* piv,
                             double* rhs) {
  if (info == 0) {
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

inline void dgemm_sq(double* out, int64_t n, const double* a, bool trans_a,
                     const double* b, bool trans_b, double beta = 0.0) {
  stanli::eigen_dgemm_into(out, n, n, n, a, n, trans_a, b, n, trans_b, 1.0,
                           beta);
}

inline void matrix_exp_pade_fwd(ScratchArena* arena, const CMapM& a_in,
                                MapM out) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const double l1norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  int order = 13, s = 0;
  if (std::isfinite(l1norm)) pade_order(l1norm, &order, &s);
  const double* b = pade_coefficients(order);
  const int top = order == 13 ? 3 : order / 2;

  ScratchMark mark(arena);
  const double* a_ptr = a_in.data();
  if (s > 0) {
    double* a_scaled = mark.alloc<double>(nn);
    for (size_t i = 0; i < nn; ++i)
      a_scaled[i] = std::ldexp(a_in.data()[i], -s);
    a_ptr = a_scaled;
  }
  const CMapM a(a_ptr, n, n);

  double* p_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) p_ptrs[j] = mark.alloc<double>(nn);
  MapM p1(p_ptrs[1], n, n);
  dgemm_sq(p1.data(), n, a_ptr, false, a_ptr, false);
  for (int j = 2; j <= top; ++j) {
    dgemm_sq(p_ptrs[j], n, p_ptrs[j - 1], false, p_ptrs[1], false);
  }

  MapM tmp(mark.alloc<double>(nn), n, n);
  MapM v(mark.alloc<double>(nn), n, n);
  MapM u(mark.alloc<double>(nn), n, n);
  if (order == 13) {
    MapM p2(p_ptrs[2], n, n), p3(p_ptrs[3], n, n);
    MapM t(mark.alloc<double>(nn), n, n);
    t.noalias() = b[13] * p3 + b[11] * p2 + b[9] * p1;
    dgemm_sq(tmp.data(), n, p_ptrs[3], false, t.data(), false);
    tmp.noalias() += b[7] * p3 + b[5] * p2 + b[3] * p1;
    for (int64_t i = 0; i < n; ++i) tmp(i, i) += b[1];
    dgemm_sq(u.data(), n, a_ptr, false, tmp.data(), false);
    t.noalias() = b[12] * p3 + b[10] * p2 + b[8] * p1;
    dgemm_sq(v.data(), n, p_ptrs[3], false, t.data(), false);
    v.noalias() += b[6] * p3 + b[4] * p2 + b[2] * p1;
    for (int64_t i = 0; i < n; ++i) v(i, i) += b[0];
  } else {
    tmp.noalias() = b[3] * p1;
    v.noalias() = b[2] * p1;
    for (int j = 2; j <= top; ++j) {
      MapM pj(p_ptrs[j], n, n);
      tmp.noalias() += b[2 * j + 1] * pj;
      v.noalias() += b[2 * j] * pj;
    }
    for (int64_t i = 0; i < n; ++i) {
      tmp(i, i) += b[1];
      v(i, i) += b[0];
    }
    dgemm_sq(u.data(), n, a_ptr, false, tmp.data(), false);
  }

  double* denom_ptr = mark.alloc<double>(nn);
  int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
  MapM denom(denom_ptr, n, n);
  denom.noalias() = v - u;
  const int info = dense_blas::getrf_or_portable(n, n, denom_ptr, n, piv);

  double* cur_ptr = (s > 0) ? mark.alloc<double>(nn) : out.data();
  MapM(cur_ptr, n, n).noalias() = u + v;
  lu_solve_checked(info, /*trans=*/false, n, n, denom_ptr, piv, cur_ptr);
  if (s > 0) {
    double* next_ptr = mark.alloc<double>(nn);
    for (int k = 0; k < s; ++k) {
      if (k == s - 1) {
        dgemm_sq(out.data(), n, cur_ptr, false, cur_ptr, false);
      } else {
        dgemm_sq(next_ptr, n, cur_ptr, false, cur_ptr, false);
        std::swap(cur_ptr, next_ptr);
      }
    }
  }
}

// adj(A) += the reverse of exp(A) by scaling and squaring, for output
// adjoint g, backed by the scratch arena (zero heap allocation).
inline void matrix_exp_pade_bwd(ScratchArena* arena, const CMapM& a_in,
                                const CMapM& g, MapM adj) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const double l1norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  int order = 13, s = 0;
  if (std::isfinite(l1norm)) pade_order(l1norm, &order, &s);
  const double* b = pade_coefficients(order);
  const int top = order == 13 ? 3 : order / 2;

  ScratchMark mark(arena);
  const double* a_ptr = a_in.data();
  if (s > 0) {
    double* a_scaled = mark.alloc<double>(nn);
    for (size_t i = 0; i < nn; ++i)
      a_scaled[i] = std::ldexp(a_in.data()[i], -s);
    a_ptr = a_scaled;
  }
  const CMapM a(a_ptr, n, n);

  // Even powers p[j] = A^(2j), p[1] = A2 and p[j] = p[j-1] A2 as Eigen forms
  // them (A4 = A2 A2, A6 = A4 A2, A8 = A6 A2).
  double* p_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) p_ptrs[j] = mark.alloc<double>(nn);
  MapM p1(p_ptrs[1], n, n);
  dgemm_sq(p1.data(), n, a_ptr, false, a_ptr, false);
  for (int j = 2; j <= top; ++j) {
    dgemm_sq(p_ptrs[j], n, p_ptrs[j - 1], false, p_ptrs[1], false);
  }

  MapM tmp(mark.alloc<double>(nn), n, n);
  MapM v(mark.alloc<double>(nn), n, n);
  MapM u(mark.alloc<double>(nn), n, n);
  double* t1_ptr = nullptr;
  double* t2_ptr = nullptr;
  if (order == 13) {
    t1_ptr = mark.alloc<double>(nn);
    t2_ptr = mark.alloc<double>(nn);
    MapM p2(p_ptrs[2], n, n), p3(p_ptrs[3], n, n);
    MapM t1(t1_ptr, n, n), t2(t2_ptr, n, n);
    t1.noalias() = b[13] * p3 + b[11] * p2 + b[9] * p1;
    t2.noalias() = b[12] * p3 + b[10] * p2 + b[8] * p1;
    dgemm_sq(tmp.data(), n, p_ptrs[3], false, t1_ptr, false);
    dgemm_sq(v.data(), n, p_ptrs[3], false, t2_ptr, false);
    for (int j = 1; j <= 3; ++j) {
      MapM pj(p_ptrs[j], n, n);
      tmp.noalias() += b[2 * j + 1] * pj;
      v.noalias() += b[2 * j] * pj;
    }
    for (int64_t i = 0; i < n; ++i) {
      tmp(i, i) += b[1];
      v(i, i) += b[0];
    }
  } else {
    tmp.noalias() = b[3] * p1;
    v.noalias() = b[2] * p1;
    for (int j = 2; j <= top; ++j) {
      MapM pj(p_ptrs[j], n, n);
      tmp.noalias() += b[2 * j + 1] * pj;
      v.noalias() += b[2 * j] * pj;
    }
    for (int64_t i = 0; i < n; ++i) {
      tmp(i, i) += b[1];
      v(i, i) += b[0];
    }
  }
  dgemm_sq(u.data(), n, a_ptr, false, tmp.data(), false);

  double* denom_ptr = mark.alloc<double>(nn);
  int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
  MapM denom(denom_ptr, n, n);
  denom.noalias() = v - u;
  const int info = dense_blas::getrf_or_portable(n, n, denom_ptr, n, piv);

  // r[k]: the approximant squared k times; r[0] is always kept for R' in the
  // quotient pullback below.
  const int r_count = s > 0 ? s : 1;
  double** r_ptrs = mark.alloc<double*>(static_cast<size_t>(r_count));
  for (int k = 0; k < r_count; ++k) r_ptrs[k] = mark.alloc<double>(nn);
  MapM r0(r_ptrs[0], n, n);
  r0.noalias() = u + v;
  lu_solve_checked(info, /*trans=*/false, n, n, denom_ptr, piv, r0.data());
  for (int k = 1; k < s; ++k) {
    dgemm_sq(r_ptrs[k], n, r_ptrs[k - 1], false, r_ptrs[k - 1], false);
  }

  // Reverse: r[k] = r[k-1]^2, so adj r[k-1] = G r[k-1]' + r[k-1]' G.
  // Renormalize at the start and after each step to preserve extreme scales
  // (e.g. diag(700, -700, 0)).
  int shift = -s;
  MapM gk(mark.alloc<double>(nn), n, n);
  gk = g;
  normalize_pow2(gk, &shift);
  if (s > 0) {
    MapM gk_tmp(mark.alloc<double>(nn), n, n);
    for (int k = s; k >= 1; --k) {
      dgemm_sq(gk_tmp.data(), n, gk.data(), false, r_ptrs[k - 1], true, 0.0);
      dgemm_sq(gk_tmp.data(), n, r_ptrs[k - 1], true, gk.data(), false, 1.0);
      gk = gk_tmp;
      normalize_pow2(gk, &shift);
    }
  }
  // R = D^-1 N, N = U + V, D = V - U: W = D^-T G, adj N = W, adj D = -W R'.
  lu_solve_checked(info, /*trans=*/true, n, n, denom_ptr, piv, gk.data());
  normalize_pow2(gk, &shift);
  MapM w_rt(mark.alloc<double>(nn), n, n);
  MapM u_b(mark.alloc<double>(nn), n, n);
  MapM v_b(mark.alloc<double>(nn), n, n);
  dgemm_sq(w_rt.data(), n, gk.data(), false, r0.data(), true);
  u_b.noalias() = gk + w_rt;
  v_b.noalias() = gk - w_rt;

  // U = A tmp.
  MapM a_b(mark.alloc<double>(nn), n, n);
  MapM tmp_b(mark.alloc<double>(nn), n, n);
  dgemm_sq(a_b.data(), n, u_b.data(), false, tmp.data(), true);
  dgemm_sq(tmp_b.data(), n, a_ptr, true, u_b.data(), false);

  double* pb_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) {
    pb_ptrs[j] = mark.alloc<double>(nn);
    MapM pbj(pb_ptrs[j], n, n);
    pbj.noalias() = b[2 * j + 1] * tmp_b + b[2 * j] * v_b;
  }
  if (order == 13) {
    MapM pb1(pb_ptrs[1], n, n), pb2(pb_ptrs[2], n, n), pb3(pb_ptrs[3], n, n);
    dgemm_sq(pb_ptrs[3], n, tmp_b.data(), false, t1_ptr, true, 1.0);
    dgemm_sq(pb_ptrs[3], n, v_b.data(), false, t2_ptr, true, 1.0);
    MapM t1_b(w_rt.data(), n, n);
    MapM t2_b(u_b.data(), n, n);
    dgemm_sq(t1_b.data(), n, p_ptrs[3], true, tmp_b.data(), false);
    dgemm_sq(t2_b.data(), n, p_ptrs[3], true, v_b.data(), false);
    pb3.noalias() += b[13] * t1_b + b[12] * t2_b;
    pb2.noalias() += b[11] * t1_b + b[10] * t2_b;
    pb1.noalias() += b[9] * t1_b + b[8] * t2_b;
  }
  // p[j] = p[j-1] A2 for j >= 2.
  for (int j = top; j >= 2; --j) {
    dgemm_sq(pb_ptrs[j - 1], n, pb_ptrs[j], false, p_ptrs[1], true, 1.0);
    dgemm_sq(pb_ptrs[1], n, p_ptrs[j - 1], true, pb_ptrs[j], false, 1.0);
  }
  // A2 = A A.
  dgemm_sq(a_b.data(), n, pb_ptrs[1], false, a_ptr, true, 1.0);
  dgemm_sq(a_b.data(), n, a_ptr, true, pb_ptrs[1], false, 1.0);
  // Undo the power-of-2 scaling, including the 2^-s of A = 2^-s A_in.
  for (size_t i = 0; i < nn; ++i)
    adj.data()[i] += std::ldexp(a_b.data()[i], shift);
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
