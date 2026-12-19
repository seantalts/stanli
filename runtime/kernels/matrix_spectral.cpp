// The symmetric eigendecomposition and matrix_exp, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/eigenvalues_sym.hpp>
#include <stan/math/prim/fun/matrix_exp.hpp>
#include <stan/math/rev/fun/eigenvalues_sym.hpp>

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
  Eigen::MatrixXd f = (1 / (eigenvals.rowwise().replicate(n).transpose() -
                            eigenvals.rowwise().replicate(n))
                               .array());
  f.diagonal().setZero();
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
void matrix_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) =
      stan::math::matrix_exp(CMapM(ctx.in[0].data, n, n));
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

// The forward's 2 x 2 closed form and its reverse. Returns false, with no
// adjoint added, when the closed form gives a NaN and the forward fell back
// to the Pade approximant.
bool matrix_exp_2x2_bwd(const double* m, const double* g, double* adj) {
  // Column-major: m = {a, c, b, d} for [[a, b], [c, d]].
  const double a = m[0], c = m[1], b = m[2], d = m[3];
  const double q = (a - d) * (a - d) + 4 * b * c;
  const double delta = std::sqrt(q);
  const double h = 0.5 * delta;
  const double ch = std::cosh(h), sh = std::sinh(h);
  const double e = std::exp(0.5 * (a + d));
  const double tes = 2 * e * sh;
  const double dc = delta * ch;
  const double ads = (a - d) * sh;
  const double p00 = e * (dc + ads), p01 = b * tes, p10 = c * tes,
               p11 = e * (dc - ads);
  if (std::isnan(p00) || std::isnan(p01) || std::isnan(p10) || std::isnan(p11))
    return false;
  // out = p / delta.
  const double g00 = g[0], g10 = g[1], g01 = g[2], g11 = g[3];
  const double pb00 = g00 / delta, pb01 = g01 / delta, pb10 = g10 / delta,
               pb11 = g11 / delta;
  double delta_b = -(pb00 * p00 + pb01 * p01 + pb10 * p10 + pb11 * p11) / delta;
  double a_b = 0, b_b = 0, c_b = 0, d_b = 0;
  double e_b = pb00 * (dc + ads) + pb11 * (dc - ads);
  const double dc_b = (pb00 + pb11) * e;
  const double ads_b = (pb00 - pb11) * e;
  b_b += pb01 * tes;
  c_b += pb10 * tes;
  const double tes_b = pb01 * b + pb10 * c;
  a_b += ads_b * sh;
  d_b -= ads_b * sh;
  double sh_b = ads_b * (a - d);
  delta_b += dc_b * ch;
  const double ch_b = dc_b * delta;
  e_b += tes_b * 2 * sh;
  sh_b += tes_b * 2 * e;
  a_b += 0.5 * e_b * e;
  d_b += 0.5 * e_b * e;
  const double h_b = sh_b * ch + ch_b * sh;
  delta_b += 0.5 * h_b;
  const double q_b = delta_b / (2 * delta);
  a_b += q_b * 2 * (a - d);
  d_b -= q_b * 2 * (a - d);
  b_b += q_b * 4 * c;
  c_b += q_b * 4 * b;
  adj[0] += a_b;
  adj[1] += c_b;
  adj[2] += b_b;
  adj[3] += d_b;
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

// adj(A) += the reverse of exp(A) by scaling and squaring, for output
// adjoint g.
void matrix_exp_pade_bwd(const CMapM& a_in, const MatD& g, MapM adj) {
  const int64_t n = a_in.rows();
  const MatD id = MatD::Identity(n, n);
  int order, s;
  pade_order(a_in.cwiseAbs().colwise().sum().maxCoeff(), &order, &s);
  const double* b = pade_coefficients(order);
  const MatD a =
      s > 0 ? MatD(a_in.unaryExpr([s](double x) { return std::ldexp(x, -s); }))
            : MatD(a_in);
  // The forward: even powers p[j] = A^(2j), p[1] = A2 and p[j] = p[j-1] A2
  // as Eigen forms them (A4 = A2 A2, A6 = A4 A2, A8 = A6 A2).
  const int top = order == 13 ? 3 : order / 2;
  std::vector<MatD> p(top + 1);
  p[0] = id;
  p[1] = a * a;
  for (int j = 2; j <= top; ++j) p[j] = p[j - 1] * p[1];
  // U = A tmp, with tmp, t1 and t2 as matrix_exp_pade13 forms them for
  // order 13: tmp = A6 t1 + b7 A6 + b5 A4 + b3 A2 + b1 I,
  // t1 = b13 A6 + b11 A4 + b9 A2, V = A6 t2 + b6 A6 + b4 A4 + b2 A2 + b0 I,
  // t2 = b12 A6 + b10 A4 + b8 A2. Lower orders: tmp = sum b[2j+1] p[j],
  // V = sum b[2j] p[j].
  MatD tmp = MatD::Zero(n, n), v = MatD::Zero(n, n), t1, t2;
  if (order == 13) {
    t1 = b[13] * p[3] + b[11] * p[2] + b[9] * p[1];
    t2 = b[12] * p[3] + b[10] * p[2] + b[8] * p[1];
    tmp = p[3] * t1;
    v = p[3] * t2;
    for (int j = 0; j <= 3; ++j) {
      tmp += b[2 * j + 1] * p[j];
      v += b[2 * j] * p[j];
    }
  } else {
    for (int j = 0; j <= top; ++j) {
      tmp += b[2 * j + 1] * p[j];
      v += b[2 * j] * p[j];
    }
  }
  const MatD u = a * tmp;
  const Eigen::PartialPivLU<MatD> denom(v - u);
  // r[k]: the approximant squared k times; the output is r[s].
  std::vector<MatD> r(s + 1);
  r[0] = denom.solve(MatD(u + v));
  for (int k = 1; k < s; ++k) r[k] = r[k - 1] * r[k - 1];

  // Reverse: r[k] = r[k-1]^2, so adj r[k-1] = G r[k-1]' + r[k-1]' G.
  MatD gk = g;
  for (int k = s; k >= 1; --k) {
    const MatD& prev = r[k - 1];
    gk = (gk * prev.transpose() + prev.transpose() * gk).eval();
  }
  // R = D^-1 N, N = U + V, D = V - U: W = D^-T G, adj N = W, adj D = -W R'.
  const MatD w = denom.transpose().solve(gk);
  const MatD w_rt = w * r[0].transpose();
  const MatD u_b = w + w_rt;
  const MatD v_b = w - w_rt;
  // U = A tmp.
  MatD a_b = u_b * tmp.transpose();
  const MatD tmp_b = a.transpose() * u_b;
  std::vector<MatD> p_b(top + 1, MatD::Zero(n, n));
  for (int j = 1; j <= top; ++j) p_b[j] = b[2 * j + 1] * tmp_b + b[2 * j] * v_b;
  if (order == 13) {
    p_b[3] += tmp_b * t1.transpose() + v_b * t2.transpose();
    const MatD t1_b = p[3].transpose() * tmp_b;
    const MatD t2_b = p[3].transpose() * v_b;
    p_b[3] += b[13] * t1_b + b[12] * t2_b;
    p_b[2] += b[11] * t1_b + b[10] * t2_b;
    p_b[1] += b[9] * t1_b + b[8] * t2_b;
  }
  // p[j] = p[j-1] A2 for j >= 2.
  for (int j = top; j >= 2; --j) {
    p_b[j - 1] += p_b[j] * p[1].transpose();
    p_b[1] += p[j - 1].transpose() * p_b[j];
  }
  // A2 = A A.
  a_b += p_b[1] * a.transpose() + a.transpose() * p_b[1];
  // A = 2^-s A_in.
  if (s > 0)
    adj += a_b.unaryExpr([s](double x) { return std::ldexp(x, -s); });
  else
    adj += a_b;
}

void matrix_exp_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM a(ctx.in[0].data, n, n);
  const double* m = ctx.in[0].data;
  // The forward's choice in stan::math::matrix_exp.
  if (n == 2 && (m[0] - m[3]) * (m[0] - m[3]) + 4 * m[2] * m[1] > 0 &&
      matrix_exp_2x2_bwd(m, ctx.out_adj_vec.data, ctx.in_adj[0].data))
    return;
  const CMapM g(ctx.out_adj_vec.data, n, n);
  // The reverse is linear in G: an exact power-of-2 scale of G keeps the
  // squarings' adjoints from overflowing when G is near the double range.
  const double gmax = g.cwiseAbs().maxCoeff();
  int exp_g = 0;
  if (gmax > 0.0 && std::isfinite(gmax))
    exp_g = std::clamp(std::ilogb(gmax), -1000, 1000);
  MatD adj = MatD::Zero(n, n);
  matrix_exp_pade_bwd(
      a, g.unaryExpr([exp_g](double x) { return std::ldexp(x, -exp_g); }),
      MapM(adj.data(), n, n));
  MapM(ctx.in_adj[0].data, n, n) +=
      adj.unaryExpr([exp_g](double x) { return std::ldexp(x, exp_g); });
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
