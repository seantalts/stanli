// The symmetric eigendecomposition and matrix_exp, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <algorithm>

#include <stan/math/prim/fun/eigenvalues_sym.hpp>
#include <stan/math/prim/fun/matrix_exp.hpp>

namespace stanli {
namespace {

// ---- symmetric eigendecomposition ----------------------------------------
// idata = {n}. Values ascending, vectors as columns, matching Eigen's
// SelfAdjointEigenSolver, which is what stan-math uses.
//
// When both functions of one matrix run, pass_eigen_share
// (stanlir_passes.cpp) gives the first op an out2 for the half it otherwise
// keeps only in scratch, and makes the second op a reader: variant
// kEigFromPair, in = {A, vectors, values}. Outside values_only both forwards
// run the same statements on a copy of the same input, so the reader copies
// exactly the bytes its own solve would produce. Under values_only the reader
// solves as before and the owner writes no out2. The backwards are unchanged.
bool eigen_from_pair(const KernelCtx& ctx) {
  return (ctx.variant & kEigFromPair) != 0 && !values_only(ctx);
}

void eigvals_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[2].data, n, ctx.out.data);
    std::copy_n(ctx.in[1].data, n * n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  if (values_only(ctx)) {
    Eigen::Map<VecD>(ctx.out.data, n) = stan::math::eigenvalues_sym(a);
    return;
  }
  // Keep the decomposition that stan-math's reverse callback would retain.
  // The old backward rebuilt a nested var matrix and decomposed it again;
  // retaining the vectors makes the pullback the same two GEMMs with no
  // second eigensolve or tape.  Use stan-math's exact check spelling before
  // dropping to the Eigen solver its prim implementation wraps.
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  Eigen::Map<VecD>(ctx.out.data, n) = solver.eigenvalues();
  MapM(ctx.scratch, n, n) = solver.eigenvectors();
  if (ctx.out2.data) std::copy_n(ctx.scratch, n * n, ctx.out2.data);
}
void eigvals_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.scratch, n, n);
  CMapV eigenvals_adj(ctx.out_adj_vec.data, n);
  // stan/math/rev/fun/eigenvalues_sym.hpp, in the same association order.
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * eigenvals_adj.asDiagonal() * eigenvecs.transpose();
}
void eigvecs_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[1].data, n * n, ctx.out.data);
    std::copy_n(ctx.in[2].data, n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  // eigenvectors_sym's prim check deliberately names eigenvalues_sym; retain
  // that observable spelling together with its underlying full solver.
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  MapM(ctx.out.data, n, n) = solver.eigenvectors();
  if (!values_only(ctx)) {
    Eigen::Map<VecD>(ctx.scratch, n) = solver.eigenvalues();
    if (ctx.out2.data) std::copy_n(ctx.scratch, n, ctx.out2.data);
  }
}
void eigvecs_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.out.data, n, n);
  CMapV eigenvals(ctx.scratch, n);
  CMapM eigenvecs_adj(ctx.out_adj_vec.data, n, n);
  // stan/math/rev/fun/eigenvectors_sym.hpp, expression for expression.
  // Off-diagonal repeated eigenvalues (diff == 0) are non-differentiable and
  // must propagate non-finite gradients matching Stan Math (kronecker_gp pt 2).
  if (n <= 8) {
    using FMat8 =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 8, 8>;
    FMat8 f(n, n);
    for (int64_t j = 0; j < n; ++j) {
      const double lj = eigenvals(j);
      for (int64_t i = 0; i < n; ++i)
        f(i, j) = (i == j) ? 0.0 : (1.0 / (lj - eigenvals(i)));
    }
    FMat8 v = eigenvecs;
    FMat8 g = eigenvecs_adj;
    MapM(ctx.in_adj[0].data, n, n) +=
        v * f.cwiseProduct(v.transpose() * g) * v.transpose();
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM f(mark.alloc<double>(nn), n, n);
  for (int64_t j = 0; j < n; ++j) {
    const double lj = eigenvals(j);
    double* fcol = f.data() + j * n;
    for (int64_t i = 0; i < n; ++i)
      fcol[i] = (i == j) ? 0.0 : (1.0 / (lj - eigenvals(i)));
  }
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * f.cwiseProduct(eigenvecs.transpose() * eigenvecs_adj) *
      eigenvecs.transpose();
}

int64_t eigvals_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  return n * n;
}

int64_t eigvecs_scratch(const KernelShape& shape) { return shape.idata[0]; }

// ---- matrix_exp(A) ---------------------------------------------------------
// Scratch-backed in-place PartialPivLU for column-major n x n matrices.
// piv stores sequential row-swap indices k -> piv[k].
void partial_piv_lu_factor(double* lu, int64_t n, int64_t* piv) {
  for (int64_t k = 0; k < n; ++k) {
    int64_t pivot = k;
    double max_val = std::abs(lu[k + k * n]);
    for (int64_t i = k + 1; i < n; ++i) {
      const double v = std::abs(lu[i + k * n]);
      if (v > max_val) {
        max_val = v;
        pivot = i;
      }
    }
    piv[k] = pivot;
    if (pivot != k) {
      for (int64_t j = 0; j < n; ++j)
        std::swap(lu[k + j * n], lu[pivot + j * n]);
    }
    const double diag = lu[k + k * n];
    if (diag != 0.0) {
      const double inv = 1.0 / diag;
      if (std::isfinite(inv)) {
        for (int64_t i = k + 1; i < n; ++i) lu[i + k * n] *= inv;
      } else {
        for (int64_t i = k + 1; i < n; ++i) lu[i + k * n] /= diag;
      }
      for (int64_t j = k + 1; j < n; ++j) {
        const double ukj = lu[k + j * n];
        double* col = lu + j * n;
        const double* piv_col = lu + k * n;
        for (int64_t i = k + 1; i < n; ++i) col[i] -= piv_col[i] * ukj;
      }
    }
  }
}

void partial_piv_lu_solve(const double* lu, int64_t n, const int64_t* piv,
                          bool trans, double* rhs, int64_t nrhs) {
  if (!trans) {
    for (int64_t k = 0; k < n; ++k) {
      const int64_t p = piv[k];
      if (p != k) {
        for (int64_t j = 0; j < nrhs; ++j)
          std::swap(rhs[k + j * n], rhs[p + j * n]);
      }
    }
    for (int64_t j = 0; j < nrhs; ++j) {
      double* __restrict x = rhs + j * n;
      // Unit-lower forward substitution (L * y = P * rhs), unit-stride columns.
      for (int64_t k = 0; k < n; ++k) {
        const double xk = x[k];
        const double* __restrict lcol = lu + k * n;
        for (int64_t i = k + 1; i < n; ++i) x[i] -= lcol[i] * xk;
      }
      // Upper backward substitution (U * z = y), unit-stride columns.
      for (int64_t k = n; k-- > 0;) {
        const double* __restrict ucol = lu + k * n;
        const double xk = (x[k] /= ucol[k]);
        for (int64_t i = 0; i < k; ++i) x[i] -= ucol[i] * xk;
      }
    }
  } else {
    for (int64_t j = 0; j < nrhs; ++j) {
      double* __restrict x = rhs + j * n;
      // U^T * w = rhs: row k of U^T is contiguous column k of U (rows 0..k).
      for (int64_t k = 0; k < n; ++k) {
        const double* __restrict ucol = lu + k * n;
        double sum = x[k];
        for (int64_t i = 0; i < k; ++i) sum -= ucol[i] * x[i];
        x[k] = sum / ucol[k];
      }
      // L^T * y = w: row k of L^T has 1 at k and contiguous column k of L
      // (rows k+1..n-1).
      for (int64_t k = n; k-- > 0;) {
        const double* __restrict lcol = lu + k * n;
        double sum = x[k];
        for (int64_t i = k + 1; i < n; ++i) sum -= lcol[i] * x[i];
        x[k] = sum;
      }
    }
    for (int64_t k = n - 1; k >= 0; --k) {
      const int64_t p = piv[k];
      if (p != k) {
        for (int64_t j = 0; j < nrhs; ++j)
          std::swap(rhs[k + j * n], rhs[p + j * n]);
      }
    }
  }
}

// Forward declarations for helpers used by matrix_exp_fwd.
void exp_2x2_coefs(double z, double* f0, double* f1, double* f1p);
const double* pade_coefficients(int order);
void pade_order(double l1norm, int* order, int* squarings);

bool matrix_exp_2x2_fwd(const double* m, double* out) {
  // Column-major: m = {a, c, b, d} for [[a, b], [c, d]].
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  const double delta = std::sqrt((a - d) * (a - d) + 4 * b * c);
  const double h = 0.5 * delta;
  const double ch = std::cosh(h), sh = std::sinh(h);
  const double e = std::exp(0.5 * (a + d));
  const double tes = 2 * e * sh, dc = delta * ch, ads = (a - d) * sh;
  const double b00 = e * (dc + ads);
  const double b10 = c * tes;
  const double b01 = b * tes;
  const double b11 = e * (dc - ads);
  if (std::isnan(b00) || std::isnan(b10) || std::isnan(b01) || std::isnan(b11))
    return false;
  out[0] = b00 / delta;
  out[1] = b10 / delta;
  out[2] = b01 / delta;
  out[3] = b11 / delta;
  return true;
}

bool matrix_exp_2x2_complex_fwd(const double* m, double* out) {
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

void matrix_exp_pade_fwd(KernelCtx& ctx, const CMapM& a_in, MapM out) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const double l1norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  int order = 13, s = 0;
  if (std::isfinite(l1norm)) pade_order(l1norm, &order, &s);
  const double* b = pade_coefficients(order);
  const int top = order == 13 ? 3 : order / 2;

  ScratchMark mark(ctx_scratch(ctx));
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
  p1.noalias() = a * a;
  for (int j = 2; j <= top; ++j) {
    MapM pj(p_ptrs[j], n, n);
    pj.noalias() = MapM(p_ptrs[j - 1], n, n) * p1;
  }

  MapM tmp(mark.alloc<double>(nn), n, n);
  MapM v(mark.alloc<double>(nn), n, n);
  MapM u(mark.alloc<double>(nn), n, n);
  if (order == 13) {
    MapM p2(p_ptrs[2], n, n), p3(p_ptrs[3], n, n);
    MapM t(mark.alloc<double>(nn), n, n);
    t.noalias() = b[13] * p3 + b[11] * p2 + b[9] * p1;
    tmp.noalias() = p3 * t;
    tmp.noalias() += b[7] * p3 + b[5] * p2 + b[3] * p1;
    for (int64_t i = 0; i < n; ++i) tmp(i, i) += b[1];
    u.noalias() = a * tmp;
    t.noalias() = b[12] * p3 + b[10] * p2 + b[8] * p1;
    v.noalias() = p3 * t;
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
    u.noalias() = a * tmp;
  }

  double* denom_ptr = mark.alloc<double>(nn);
  int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
  MapM denom(denom_ptr, n, n);
  denom.noalias() = v - u;
  partial_piv_lu_factor(denom_ptr, n, piv);

  double* cur_ptr = (s > 0) ? mark.alloc<double>(nn) : out.data();
  MapM(cur_ptr, n, n).noalias() = u + v;
  partial_piv_lu_solve(denom_ptr, n, piv, /*trans=*/false, cur_ptr, n);
  if (s > 0) {
    double* next_ptr = mark.alloc<double>(nn);
    for (int k = 0; k < s; ++k) {
      if (k == s - 1) {
        out.noalias() = CMapM(cur_ptr, n, n) * CMapM(cur_ptr, n, n);
      } else {
        MapM(next_ptr, n, n).noalias() =
            CMapM(cur_ptr, n, n) * CMapM(cur_ptr, n, n);
        std::swap(cur_ptr, next_ptr);
      }
    }
  }
}

void matrix_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const double* m = ctx.in[0].data;
  if (n == 1) {
    ctx.out.data[0] = std::exp(m[0]);
    return;
  }
  if (n == 2) {
    const double disc = (m[0] - m[3]) * (m[0] - m[3]) + 4 * m[2] * m[1];
    if (disc > 0 && matrix_exp_2x2_fwd(m, ctx.out.data)) return;
    if (disc <= 0 && matrix_exp_2x2_complex_fwd(m, ctx.out.data)) return;
  }
  matrix_exp_pade_fwd(ctx, CMapM(m, n, n), MapM(ctx.out.data, n, n));
}
// The backward is the reverse of the forward that Stan Math runs, in double:
// the closed form of a 2 x 2 matrix (stan/math/prim/fun/matrix_exp_2x2.hpp)
// when the forward took it, else Eigen's scaling and squaring with a Pade
// approximant of order 3, 5, 7, 9 or 13 (stan/math/prim/fun/
// MatrixExponential.h and matrix_exp_pade.hpp). The backward recomputes the
// forward's intermediates and pulls the adjoint back through the squarings,
// the LU solve and the Pade polynomial. That is the derivative that Stan
// Math's var overload takes on its tape, at about a fifth of the cost of the
// exponential of the 2n x 2n block [[A', G], [0, A']] that this used before.

// f0(z) = cosh(sqrt(z)) and f1(z) = sinh(sqrt(z)) / sqrt(z), with
// cos and sin for z < 0, and f1'(z). All three are entire functions of z.
// Writing A = mu I + N with mu = (a + d) / 2 gives N^2 = z I for
// z = ((a - d) / 2)^2 + b c, so exp(A) = e^mu (f0(z) I + f1(z) N).
// f0'(z) = f1(z) / 2 and f1'(z) = (f0(z) - f1(z)) / (2 z). Near z = 0 that
// quotient cancels, so for |z| < 1 f1' is its Taylor series
// sum_k (k + 1) z^k / (2k + 3)!, whose terms fall below 1e-22 by k = 10.
void exp_2x2_coefs(double z, double* f0, double* f1, double* f1p) {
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
void normalize_pow2(M& m, int* shift) {
  const double mx = m.cwiseAbs().maxCoeff();
  if (!(mx > 0) || !std::isfinite(mx) || (mx >= 1e-100 && mx <= 1e100)) return;
  int k;
  std::frexp(mx, &k);
  m = m.unaryExpr([k](double x) { return std::ldexp(x, -k); });
  *shift += k;
}

// The reverse of the forward's 2 x 2 closed form. Returns false, with no
// adjoint added, when the closed form gives a NaN and the forward fell back
// to the Pade approximant. The closed form divides by delta = 2 sqrt(z), and
// differentiating through delta divides by it again, which loses all
// accuracy as the eigenvalues meet (z -> 0). For |z| < 1 this differentiates
// e^mu (f0(z) I + f1(z) N) in z instead, which has no such division.
bool matrix_exp_2x2_bwd(const double* m, const double* g_in, double* adj) {
  // Column-major: m = {a, c, b, d} for [[a, b], [c, d]].
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  {
    // The forward's NaN test (stan/math/prim/fun/matrix_exp_2x2.hpp).
    const double delta = std::sqrt((a - d) * (a - d) + 4 * b * c);
    const double h = 0.5 * delta;
    const double ch = std::cosh(h), sh = std::sinh(h);
    const double e = std::exp(0.5 * (a + d));
    const double tes = 2 * e * sh, dc = delta * ch, ads = (a - d) * sh;
    if (std::isnan(e * (dc + ads)) || std::isnan(b * tes) ||
        std::isnan(c * tes) || std::isnan(e * (dc - ads)))
      return false;
  }
  // The pullback is linear in G, so a G near the double range limits runs
  // scaled by a power of 2 (1e308 I overflowed g00 + g11).
  Eigen::Matrix2d gs = Eigen::Map<const Eigen::Matrix2d>(g_in);
  int shift = 0;
  normalize_pow2(gs, &shift);
  const double* g = gs.data();
  const double half_diff = 0.5 * (a - d);
  const double bc = b * c;
  const double z = half_diff * half_diff + bc;
  const double g00 = g[0], g10 = g[1], g01 = g[2], g11 = g[3];
  Eigen::Matrix2d r;
  if (z >= 1) {
    // Distinct real eigenvalues lam1,2 = mu +- delta, delta = sqrt(z) >= 1.
    // e^mu (cosh(delta) s + sinh(delta) / delta t) cancels when the
    // eigenvalues are far apart: A = diag(40, 0), G = diag(0, 1) gave
    // (-4, 4) for (0, 1). So use the spectral form exp(A) = e1 P1 + e2 P2,
    // with P1 = I / 2 + N / (2 delta) and P2 = I - P1, whose adjoint is
    // e1 P1' G P1' + e2 P2' G P2' + D (P1' G P2' + P2' G P1') for the
    // divided difference D = (e1 - e2) / (2 delta). The diagonals of P1
    // that are near 0 come from 1/2 - |hd| / (2 delta) =
    // b c / (2 delta (delta + |hd|)), which does not cancel.
    // The eigenvalue nearer 0 is det / (the other one), as for the roots of
    // a quadratic: mu - delta cancelled for A = [[10, 2], [3, -590]].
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
    // L = <G, exp(A)> = e^mu (f0 s + f1 t), s = tr G,
    // t = <G, N> = half_diff (g00 - g11) + b g01 + c g10.
    const double gd = g00 - g11;
    const double s = g00 + g11;
    const double t = half_diff * gd + b * g01 + c * g10;
    const double mu_b = e * (f0 * s + f1 * t);        // dL/dmu
    const double z_b = e * (0.5 * f1 * s + f1p * t);  // dL/dz
    const double ef1 = e * f1;                        // dL/dN, times G
    // mu = (a + d) / 2, z = half_diff^2 + b c, N = [[hd, b], [c, -hd]].
    const double hd_b = 2 * half_diff * z_b + ef1 * gd;
    r << 0.5 * mu_b + 0.5 * hd_b, z_b * c + ef1 * g01, z_b * b + ef1 * g10,
        0.5 * mu_b - 0.5 * hd_b;
  }
  for (int i = 0; i < 4; ++i) adj[i] += std::ldexp(r.data()[i], shift);
  return true;
}

// Pade coefficients b[0..m] for each order that Eigen uses with doubles.
const double* pade_coefficients(int order) {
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
void pade_order(double l1norm, int* order, int* squarings) {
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

// Zero-heap closed-form reverse for 2 x 2 matrices with disc <= 0 (complex
// conjugate or repeated eigenvalues). Returns false to fall back to Pade on
// non-finite inputs, extreme |z|, or underflowing/overflowing exp(mu).
bool matrix_exp_2x2_complex_bwd(const double* m, const double* g_in,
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

// adj(A) += the reverse of exp(A) by scaling and squaring, for output
// adjoint g, backed by the scratch arena (zero heap allocation).
void matrix_exp_pade_bwd(KernelCtx& ctx, const CMapM& a_in, const CMapM& g,
                         MapM adj) {
  const int64_t n = a_in.rows();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const double l1norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  int order = 13, s = 0;
  if (std::isfinite(l1norm)) pade_order(l1norm, &order, &s);
  const double* b = pade_coefficients(order);
  const int top = order == 13 ? 3 : order / 2;

  ScratchMark mark(ctx_scratch(ctx));
  const double* a_ptr = a_in.data();
  if (s > 0) {
    double* a_scaled = mark.alloc<double>(nn);
    for (size_t i = 0; i < nn; ++i)
      a_scaled[i] = std::ldexp(a_in.data()[i], -s);
    a_ptr = a_scaled;
  }
  const CMapM a(a_ptr, n, n);

  // The forward: even powers p[j] = A^(2j), p[1] = A2 and p[j] = p[j-1] A2
  // as Eigen forms them (A4 = A2 A2, A6 = A4 A2, A8 = A6 A2).
  double* p_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) p_ptrs[j] = mark.alloc<double>(nn);
  MapM p1(p_ptrs[1], n, n);
  p1.noalias() = a * a;
  for (int j = 2; j <= top; ++j) {
    MapM pj(p_ptrs[j], n, n);
    pj.noalias() = MapM(p_ptrs[j - 1], n, n) * p1;
  }

  // U = A tmp, with tmp, t1 and t2 as matrix_exp_pade13 forms them for
  // order 13.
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
    tmp.noalias() = p3 * t1;
    v.noalias() = p3 * t2;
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
  u.noalias() = a * tmp;

  double* denom_ptr = mark.alloc<double>(nn);
  int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
  MapM denom(denom_ptr, n, n);
  denom.noalias() = v - u;
  partial_piv_lu_factor(denom_ptr, n, piv);

  // r[k]: the approximant squared k times; r[0] is always kept for R' in the
  // quotient pullback below.
  const int r_count = s > 0 ? s : 1;
  double** r_ptrs = mark.alloc<double*>(static_cast<size_t>(r_count));
  for (int k = 0; k < r_count; ++k) r_ptrs[k] = mark.alloc<double>(nn);
  MapM r0(r_ptrs[0], n, n);
  r0.noalias() = u + v;
  partial_piv_lu_solve(denom_ptr, n, piv, /*trans=*/false, r0.data(), n);
  for (int k = 1; k < s; ++k) {
    MapM rk(r_ptrs[k], n, n);
    MapM prev(r_ptrs[k - 1], n, n);
    rk.noalias() = prev * prev;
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
      CMapM prev(r_ptrs[k - 1], n, n);
      gk_tmp.noalias() = gk * prev.transpose();
      gk_tmp.noalias() += prev.transpose() * gk;
      gk = gk_tmp;
      normalize_pow2(gk, &shift);
    }
  }
  // R = D^-1 N, N = U + V, D = V - U: W = D^-T G, adj N = W, adj D = -W R'.
  partial_piv_lu_solve(denom_ptr, n, piv, /*trans=*/true, gk.data(), n);
  normalize_pow2(gk, &shift);
  MapM w_rt(mark.alloc<double>(nn), n, n);
  MapM u_b(mark.alloc<double>(nn), n, n);
  MapM v_b(mark.alloc<double>(nn), n, n);
  w_rt.noalias() = gk * r0.transpose();
  u_b.noalias() = gk + w_rt;
  v_b.noalias() = gk - w_rt;

  // U = A tmp.
  MapM a_b(mark.alloc<double>(nn), n, n);
  MapM tmp_b(mark.alloc<double>(nn), n, n);
  a_b.noalias() = u_b * tmp.transpose();
  tmp_b.noalias() = a.transpose() * u_b;

  double* pb_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) {
    pb_ptrs[j] = mark.alloc<double>(nn);
    MapM pbj(pb_ptrs[j], n, n);
    pbj.noalias() = b[2 * j + 1] * tmp_b + b[2 * j] * v_b;
  }
  if (order == 13) {
    CMapM t1(t1_ptr, n, n), t2(t2_ptr, n, n);
    CMapM p3(p_ptrs[3], n, n);
    MapM pb1(pb_ptrs[1], n, n), pb2(pb_ptrs[2], n, n), pb3(pb_ptrs[3], n, n);
    pb3.noalias() += tmp_b * t1.transpose();
    pb3.noalias() += v_b * t2.transpose();
    MapM t1_b(w_rt.data(), n, n);
    MapM t2_b(u_b.data(), n, n);
    t1_b.noalias() = p3.transpose() * tmp_b;
    t2_b.noalias() = p3.transpose() * v_b;
    pb3.noalias() += b[13] * t1_b + b[12] * t2_b;
    pb2.noalias() += b[11] * t1_b + b[10] * t2_b;
    pb1.noalias() += b[9] * t1_b + b[8] * t2_b;
  }
  // p[j] = p[j-1] A2 for j >= 2.
  for (int j = top; j >= 2; --j) {
    MapM pb_prev(pb_ptrs[j - 1], n, n);
    CMapM pb_j(pb_ptrs[j], n, n);
    CMapM p_prev(p_ptrs[j - 1], n, n);
    pb_prev.noalias() += pb_j * p1.transpose();
    MapM(pb_ptrs[1], n, n).noalias() += p_prev.transpose() * pb_j;
  }
  // A2 = A A.
  MapM pb1(pb_ptrs[1], n, n);
  a_b.noalias() += pb1 * a.transpose();
  a_b.noalias() += a.transpose() * pb1;
  // Undo the power-of-2 scaling, including the 2^-s of A = 2^-s A_in.
  for (size_t i = 0; i < nn; ++i)
    adj.data()[i] += std::ldexp(a_b.data()[i], shift);
}

void matrix_exp_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  // A zero seed pulls back to exactly zero, even where exp(A) overflows.
  const double* gp = ctx.out_adj_vec.data;
  if (std::all_of(gp, gp + n * n, [](double x) { return x == 0; })) return;
  const double* m = ctx.in[0].data;
  if (n == 1) {
    // Keep exact std::exp only well inside the double range; near or past
    // overflow/underflow (e.g. A = [-750], G = 1e300 or A = [710], G = 1e-200)
    // fall through to scaled matrix_exp_pade_bwd so representable gradients
    // stay finite.
    const double e = std::exp(m[0]);
    if (std::abs(m[0]) < 700.0 && std::isfinite(e) && e > 0.0) {
      ctx.in_adj[0].data[0] += gp[0] * e;
      return;
    }
  }
  if (n == 2) {
    const double disc = (m[0] - m[3]) * (m[0] - m[3]) + 4 * m[2] * m[1];
    if (disc > 0 && matrix_exp_2x2_bwd(m, gp, ctx.in_adj[0].data)) return;
    if (disc <= 0 && matrix_exp_2x2_complex_bwd(m, gp, ctx.in_adj[0].data))
      return;
  }
  matrix_exp_pade_bwd(ctx, CMapM(m, n, n), CMapM(gp, n, n),
                      MapM(ctx.in_adj[0].data, n, n));
}

}  // namespace

void register_matrix_spectral_kernels() {
  register_kernel(OP_EIGENVALUES_SYM,
                  Kernel{eigvals_fwd, eigvals_bwd, eigvals_scratch});
  register_kernel(OP_EIGENVECTORS_SYM,
                  Kernel{eigvecs_fwd, eigvecs_bwd, eigvecs_scratch});
  register_kernel(OP_MATRIX_EXP, Kernel{matrix_exp_fwd, matrix_exp_bwd, nullptr,
                                        nullptr, backward_reads_in0_only});
}

}  // namespace stanli
