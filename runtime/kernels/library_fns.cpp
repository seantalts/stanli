#include "dlm_obs.hpp"
#include "hmm_marginal.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/legacy.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

namespace stanli {
void register_kernel(uint16_t opcode, Kernel k);

namespace {

using stan::math::var;

template <typename S>
using Vec = Eigen::Matrix<S, -1, 1>;
template <typename S>
using Mat = Eigen::Matrix<S, -1, -1>;
template <typename S>
using MapMat = Eigen::Map<Mat<S>>;
using CMapVec = Eigen::Map<const Vec<double>>;
using MapVec = Eigen::Map<Vec<double>>;
using CMapMat = Eigen::Map<const Mat<double>>;

template <typename S>
std::vector<Vec<S>> load_inputs(const KernelCtx& ctx) {
  std::vector<Vec<S>> xs(ctx.n_in);
  for (int k = 0; k < ctx.n_in; ++k) {
    xs[k].resize(ctx.in[k].len);
    for (int64_t i = 0; i < ctx.in[k].len; ++i) xs[k](i) = ctx.in[k].data[i];
  }
  return xs;
}

template <typename R>
void store_output(KernelCtx& ctx, const R& result) {
  if constexpr (std::is_arithmetic_v<R> || std::is_same_v<R, var>) {
    ctx.out.data[0] = stan::math::value_of(result);
  } else {
    const Eigen::MatrixXd v = stan::math::value_of(result);
    for (Eigen::Index c = 0, k = 0; c < v.cols(); ++c)
      for (Eigen::Index r = 0; r < v.rows(); ++r, ++k)
        ctx.out.data[k] = v(r, c);
  }
}

template <typename Op>
void library_fwd(KernelCtx& ctx) {
  auto xs = load_inputs<double>(ctx);
  store_output(ctx, Op::template call<double>(ctx, xs));
}

template <typename Op>
void library_bwd(KernelCtx& ctx) {
  nary_bwd(ctx, [&ctx](auto& xs) { return Op::template call<var>(ctx, xs); });
}

template <typename Op>
void register_library(uint16_t opcode) {
  register_kernel(opcode, Kernel{library_fwd<Op>, library_bwd<Op>, nullptr});
}

template <typename S>
MapMat<S> matrix_at(std::vector<Vec<S>>& xs, size_t k, int64_t rows,
                    int64_t cols) {
  return MapMat<S>(xs[k].data(), rows, cols);
}

// ---- pure-double matrix & vector kernels ----------------------------------

void determinant_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  ctx.out.data[0] = stan::math::determinant(CMapMat(ctx.in[0].data, n, n));
}
void determinant_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const double w = ctx.out_adj;
  if (n == 1) {
    ctx.in_adj[0].data[0] += w;
    return;
  }
  const CMapMat a(ctx.in[0].data, n, n);
  const Eigen::PartialPivLU<Mat<double>> lu(a);
  const double det = lu.determinant();
  if (det != 0.0 && std::isfinite(det)) {
    const Mat<double> inv_a = lu.inverse();
    if (inv_a.allFinite()) {
      MapMat<double>(ctx.in_adj[0].data, n, n) += (w * det) * inv_a.transpose();
      return;
    }
  }
  // A singular or ill-conditioned A has no usable inverse, but the gradient
  // is still its cofactor matrix. Scale row i by 2^-e_i (exact) so that its
  // largest entry is near 1: Eigen's SVD scales by the largest entry of the
  // whole matrix, which would flush 1e-200 to 0 beside 1e200. With
  // B = diag(2^-e) A = U S V^T,
  //   cof(A)_ij = 2^(sum_m e_m - e_i) cof(B)_ij,
  //   cof(B) = det(U) det(V) sum_k (prod_{m != k} s_m) u_k v_k^T.
  // Products are kept as mantissa and exponent, so nothing overflows or
  // underflows unless the cofactor itself does.
  std::vector<int> row_exp(static_cast<size_t>(n), 0);
  long total_exp = 0;
  Mat<double> b(a);
  for (int64_t i = 0; i < n; ++i) {
    const double big = b.row(i).cwiseAbs().maxCoeff();
    if (big == 0.0 || !std::isfinite(big)) continue;
    std::frexp(big, &row_exp[i]);
    b.row(i) *= std::ldexp(1.0, -row_exp[i]);
    total_exp += row_exp[i];
  }
  const Eigen::JacobiSVD<Mat<double>> svd(
      b, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Vec<double>& s = svd.singularValues();
  Vec<double> mant(n);
  std::vector<long> expo(static_cast<size_t>(n), 0);
  long top = std::numeric_limits<long>::min();
  for (int64_t k = 0; k < n; ++k) {
    mant(k) = 1.0;
    for (int64_t m = 0; m < n; ++m) {
      if (m == k) continue;
      int e = 0;
      mant(k) = std::frexp(mant(k) * s(m), &e);
      expo[k] += e;
    }
    if (mant(k) != 0.0) top = std::max(top, expo[k]);
  }
  if (top == std::numeric_limits<long>::min()) return;  // rank below n - 1
  const long lim = std::numeric_limits<int>::max() / 4;
  const auto shift = [lim](double x, long e) {
    return std::ldexp(x, static_cast<int>(std::clamp(e, -lim, lim)));
  };
  for (int64_t k = 0; k < n; ++k) mant(k) = shift(mant(k), expo[k] - top);
  const double sign = svd.matrixU().determinant() * svd.matrixV().determinant();
  const Mat<double> cof =
      sign * (svd.matrixU() * mant.asDiagonal() * svd.matrixV().transpose());
  MapMat<double> da(ctx.in_adj[0].data, n, n);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i)
      da(i, j) += w * shift(cof(i, j), top + total_exp - row_exp[i]);
}

void log_det_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const CMapMat a(ctx.in[0].data, n, n);
  stan::math::check_symmetric("log_determinant", "M", a);
  const auto ldlt = a.ldlt();
  if (ldlt.info() != Eigen::Success) {
    constexpr double y = 0;
    stan::math::throw_domain_error("log_determinant_spd", "matrix argument", y,
                                   "failed LDLT factorization");
  }
  if (ldlt.isNegative() || (ldlt.vectorD().array() <= 1e-16).any()) {
    constexpr double y = 0;
    stan::math::throw_domain_error("log_determinant_spd", "matrix argument", y,
                                   "matrix is negative definite");
  }
  ctx.out.data[0] = ldlt.vectorD().array().log().sum();
}
void log_det_spd_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const CMapMat a(ctx.in[0].data, n, n);
  const auto ldlt = a.ldlt();
  Mat<double> inv_a = Mat<double>::Identity(n, n);
  ldlt.solveInPlace(inv_a);
  MapMat<double>(ctx.in_adj[0].data, n, n) += ctx.out_adj * inv_a.transpose();
}

// a * b, where a term with a zero factor contributes 0 even if the other
// factor is inf.
Mat<double> product_without_zero_terms(const Mat<double>& a,
                                       const Mat<double>& b) {
  Mat<double> c = Mat<double>::Zero(a.rows(), b.cols());
  for (Eigen::Index j = 0; j < b.cols(); ++j)
    for (Eigen::Index k = 0; k < a.cols(); ++k) {
      const double bkj = b(k, j);
      if (bkj == 0.0) continue;
      for (Eigen::Index i = 0; i < a.rows(); ++i)
        if (a(i, k) != 0.0) c(i, j) += a(i, k) * bkj;
    }
  return c;
}

void chol2inv_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const Mat<double> res = stan::math::chol2inv(CMapMat(ctx.in[0].data, n, n));
  MapMat<double>(ctx.out.data, n, n) = res;
}
void chol2inv_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const CMapMat L(ctx.in[0].data, n, n);
  const CMapMat dY(ctx.out_adj_vec.data, n, n);
  // Y = M^T M with M = L^{-1}. Follow Stan's two reverse steps rather than
  // the folded -Y (dY + dY^T) M^T: Y = M^T M can overflow where M does not,
  // and an overflowed Y times a zero adjoint gives NaN.
  //   crossprod:        dM = M (dY + dY^T)
  //   mdivide_left_tri: dL = -L^{-T} (dM M^T), lower triangle only.
  const auto tri = L.triangularView<Eigen::Lower>();
  const Mat<double> M = tri.solve(Mat<double>::Identity(n, n));
  const Mat<double> S = dY + dY.transpose();
  Mat<double> dL = M * S * M.transpose();
  tri.transpose().solveInPlace(dL);
  if (dL.hasNaN() && M.allFinite() && S.allFinite()) {
    // A product that overflows to inf, times a zero entry of M, gives
    // inf * 0 = NaN where the derivative is 0 (diagonal L of 1e-150, seed on
    // Y11: dL00 is 0). Redo the products dropping every term with a zero
    // factor; M^T replaces the solve with L^T.
    const Mat<double> Mt = M.transpose();
    dL = product_without_zero_terms(
        Mt, product_without_zero_terms(product_without_zero_terms(M, S), Mt));
  }
  MapMat<double>(ctx.in_adj[0].data, n, n).triangularView<Eigen::Lower>() -= dL;
}

void trace_quad_form_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  ctx.out.data[0] = stan::math::trace_quad_form(CMapMat(ctx.in[0].data, n, n),
                                                CMapMat(ctx.in[1].data, n, m));
}
void trace_quad_form_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  if (n == 0 || m == 0) return;
  const double w = ctx.out_adj;
  const CMapMat A(ctx.in[0].data, n, n);
  const CMapMat B(ctx.in[1].data, n, m);
  if (ctx.in_adj[0].data)
    MapMat<double>(ctx.in_adj[0].data, n, n) += w * (B * B.transpose());
  if (ctx.in_adj[1].data)
    MapMat<double>(ctx.in_adj[1].data, n, m) += w * ((A + A.transpose()) * B);
}

void trace_gen_quad_form_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::trace_gen_quad_form(
      CMapMat(ctx.in[0].data, ctx.idata[0], ctx.idata[1]),
      CMapMat(ctx.in[1].data, ctx.idata[2], ctx.idata[3]),
      CMapMat(ctx.in[2].data, ctx.idata[4], ctx.idata[5]));
}
void trace_gen_quad_form_bwd(KernelCtx& ctx) {
  const int64_t dr = ctx.idata[0], dc = ctx.idata[1];
  const int64_t ar = ctx.idata[2], ac = ctx.idata[3];
  const int64_t br = ctx.idata[4], bc = ctx.idata[5];
  if (dr == 0 || dc == 0 || ar == 0 || ac == 0 || br == 0 || bc == 0) return;
  const double w = ctx.out_adj;
  const CMapMat D(ctx.in[0].data, dr, dc);
  const CMapMat A(ctx.in[1].data, ar, ac);
  const CMapMat B(ctx.in[2].data, br, bc);
  if (ctx.in_adj[0].data)
    MapMat<double>(ctx.in_adj[0].data, dr, dc) +=
        w * (B.transpose() * A.transpose() * B);
  if (ctx.in_adj[1].data)
    MapMat<double>(ctx.in_adj[1].data, ar, ac) +=
        w * (B * D.transpose() * B.transpose());
  if (ctx.in_adj[2].data)
    MapMat<double>(ctx.in_adj[2].data, br, bc) +=
        w * (A * B * D + A.transpose() * B * D.transpose());
}

void trace_dot_fwd(KernelCtx& ctx) {
  const int64_t r0 = ctx.idata[0], c0 = ctx.idata[1];
  const int64_t r1 = ctx.idata[2], c1 = ctx.idata[3];
  ctx.out.data[0] = stan::math::trace_dot(CMapMat(ctx.in[0].data, r0, c0),
                                          CMapMat(ctx.in[1].data, r1, c1));
}
// trace_dot(A, B) = tr(A B) = sum_ij A_ij B_ji, so dA = B^T and dB = A^T.
void trace_dot_bwd(KernelCtx& ctx) {
  const int64_t r0 = ctx.idata[0], c0 = ctx.idata[1];
  const double w = ctx.out_adj;
  const CMapMat A(ctx.in[0].data, r0, c0);
  const CMapMat B(ctx.in[1].data, c0, r0);
  if (ctx.in_adj[0].data)
    MapMat<double>(ctx.in_adj[0].data, r0, c0) += w * B.transpose();
  if (ctx.in_adj[1].data)
    MapMat<double>(ctx.in_adj[1].data, c0, r0) += w * A.transpose();
}

void trace_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  const int64_t k = std::min(r, c);
  double acc = 0.0;
  for (int64_t i = 0; i < k; ++i) acc += ctx.in[0].data[i * r + i];
  ctx.out.data[0] = acc;
}
void trace_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  const int64_t k = std::min(r, c);
  for (int64_t i = 0; i < k; ++i) ctx.in_adj[0].data[i * r + i] += ctx.out_adj;
}

void norm1_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::norm1(CMapVec(ctx.in[0].data, ctx.in[0].len));
}
void norm1_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.in[0].len;
  const double w = ctx.out_adj;
  for (int64_t i = 0; i < n; ++i) {
    const double x = ctx.in[0].data[i];
    if (x > 0.0)
      ctx.in_adj[0].data[i] += w;
    else if (x < 0.0)
      ctx.in_adj[0].data[i] -= w;
  }
}

void norm2_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::norm2(CMapVec(ctx.in[0].data, ctx.in[0].len));
}
void norm2_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.in[0].len;
  const double v = ctx.out.data[0];
  // At x = 0 the norm has no derivative; give 0, its smallest subgradient,
  // as distance(x, x) does (Stan Math's norm2 gives 0/0 = NaN). Divide
  // before scaling, as Stan does.
  if (v == 0.0) return;
  const double w = ctx.out_adj;
  for (int64_t i = 0; i < n; ++i)
    ctx.in_adj[0].data[i] += w * (ctx.in[0].data[i] / v);
}

void distance_fwd(KernelCtx& ctx) {
  ctx.out.data[0] =
      stan::math::distance(CMapVec(ctx.in[0].data, ctx.in[0].len),
                           CMapVec(ctx.in[1].data, ctx.in[1].len));
}
void distance_bwd(KernelCtx& ctx) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (!a0 && !a1) return;
  const int64_t n = ctx.in[0].len;
  const double d = ctx.out.data[0];
  // At x1 == x2 there is no derivative; give 0, as Stan Math does.
  if (d == 0.0) return;
  const double w = ctx.out_adj;
  for (int64_t i = 0; i < n; ++i) {
    const double g = w * ((ctx.in[0].data[i] - ctx.in[1].data[i]) / d);
    if (a0) ctx.in_adj[0].data[i] += g;
    if (a1) ctx.in_adj[1].data[i] -= g;
  }
}

void log_mix_vec_fwd(KernelCtx& ctx) {
  const int64_t arrays = ctx.idata[0], width = ctx.idata[1];
  const CMapVec theta(ctx.in[0].data, ctx.in[0].len);
  if (arrays < 0) {
    ctx.out.data[0] =
        stan::math::log_mix(theta, CMapVec(ctx.in[1].data, ctx.in[1].len));
    return;
  }
  std::vector<Vec<double>> lambda(static_cast<size_t>(arrays),
                                  Vec<double>(width));
  for (int64_t m = 0; m < arrays; ++m)
    for (int64_t n = 0; n < width; ++n)
      lambda[static_cast<size_t>(m)](n) = ctx.in[1].data[m * width + n];
  ctx.out.data[0] = stan::math::log_mix(theta, lambda);
}
void log_mix_vec_bwd(KernelCtx& ctx) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (!a0 && !a1) return;
  // lambda is one vector, or `arrays` vectors stored one after another; each
  // has one entry per component of theta. For each vector, with
  // lp = log(sum_m theta_m exp(lambda_m)):
  //   d/dtheta_m = exp(lambda_m - lp), d/dlambda_m = theta_m exp(lambda_m - lp)
  // Normalizing by lp, as Stan Math does, rather than by the sum of
  // theta_m exp(lambda_m - max lambda) keeps the derivatives finite when that
  // sum underflows (theta = [0, 1], lambda = [1000, 0]). The lambda partial
  // is exp(log theta_m + lambda_m - lp), so theta_m = 0 gives 0 where Stan
  // Math multiplies 0 by an overflowed exp(lambda_m - lp) and gives NaN.
  const int64_t M = ctx.in[0].len;
  const int64_t arrays = ctx.idata[0] < 0 ? 1 : ctx.idata[0];
  const double w = ctx.out_adj;
  const CMapVec theta(ctx.in[0].data, M);
  const Vec<double> log_theta = theta.array().log();
  for (int64_t a = 0; a < arrays; ++a) {
    const CMapVec lam(ctx.in[1].data + a * M, M);
    const double lp = stan::math::log_sum_exp(log_theta + lam);
    for (int64_t m = 0; m < M; ++m) {
      const double e = std::exp(lam(m) - lp);
      if (a0) ctx.in_adj[0].data[m] += w * e;
      if (a1)
        ctx.in_adj[1].data[a * M + m] +=
            w * std::exp(log_theta(m) + lam(m) - lp);
    }
  }
}

void hmm_hidden_state_prob_fwd(KernelCtx& ctx) {
  const int64_t states = ctx.idata[0], steps = ctx.idata[1];
  const Eigen::MatrixXd res =
      stan::math::hmm_hidden_state_prob(CMapMat(ctx.in[0].data, states, steps),
                                        CMapMat(ctx.in[1].data, states, states),
                                        CMapVec(ctx.in[2].data, ctx.in[2].len));
  MapMat<double>(ctx.out.data, res.rows(), res.cols()) = res;
}
void hmm_hidden_state_prob_bwd(KernelCtx&) {}

std::vector<int> csr_ints(const KernelCtx& ctx, int64_t* at) {
  const int64_t count = ctx.idata[*at];
  std::vector<int> values(ctx.idata + *at + 1, ctx.idata + *at + 1 + count);
  *at += 1 + count;
  return values;
}
void csr_matvec_fwd(KernelCtx& ctx) {
  int64_t at = 2;
  const std::vector<int> v = csr_ints(ctx, &at);
  const std::vector<int> u = csr_ints(ctx, &at);
  const Vec<double> res = stan::math::csr_matrix_times_vector(
      static_cast<int>(ctx.idata[0]), static_cast<int>(ctx.idata[1]),
      CMapVec(ctx.in[0].data, ctx.in[0].len), v, u,
      CMapVec(ctx.in[1].data, ctx.in[1].len));
  MapVec(ctx.out.data, res.size()) = res;
}
void csr_matvec_bwd(KernelCtx& ctx) {
  double* dw = ctx.in_adj[0].data;
  double* db = ctx.in_adj[1].data;
  if (!dw && !db) return;
  const int64_t m = ctx.idata[0];
  int64_t at = 2;
  const int64_t v_count = ctx.idata[at];
  const int* v = ctx.idata + at + 1;
  at += 1 + v_count;
  const int* u = ctx.idata + at + 1;
  const double* w = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  const double* dy = ctx.out_adj_vec.data;
  for (int64_t i = 0; i < m; ++i) {
    const double dyi = dy[i];
    const int start = u[i] - 1;
    const int end = u[i + 1] - 1;
    for (int idx = start; idx < end; ++idx) {
      const int col = v[idx] - 1;
      if (dw) dw[idx] += dyi * b[col];
      if (db) db[col] += dyi * w[idx];
    }
  }
}

void csr_to_dense_fwd(KernelCtx& ctx) {
  int64_t at = 2;
  const std::vector<int> v = csr_ints(ctx, &at);
  const std::vector<int> u = csr_ints(ctx, &at);
  const Mat<double> res = stan::math::csr_to_dense_matrix(
      static_cast<int>(ctx.idata[0]), static_cast<int>(ctx.idata[1]),
      CMapVec(ctx.in[0].data, ctx.in[0].len), v, u);
  MapMat<double>(ctx.out.data, res.rows(), res.cols()) = res;
}
void csr_to_dense_bwd(KernelCtx& ctx) {
  double* dw = ctx.in_adj[0].data;
  if (!dw) return;
  const int64_t m = ctx.idata[0];
  int64_t at = 2;
  const int64_t v_count = ctx.idata[at];
  const int* v = ctx.idata + at + 1;
  at += 1 + v_count;
  const int* u = ctx.idata + at + 1;
  const double* dY = ctx.out_adj_vec.data;
  // Stan assigns Y(i, v[idx]) = w[idx] in order, so when a row names a
  // column twice only the last weight reaches Y. Walk each row backward and
  // give the adjoint to the first weight seen per column.
  std::vector<int64_t> seen_in_row(static_cast<size_t>(ctx.idata[1]), -1);
  for (int64_t i = 0; i < m; ++i) {
    const int start = u[i] - 1;
    const int end = u[i + 1] - 1;
    for (int idx = end - 1; idx >= start; --idx) {
      const int col = v[idx] - 1;
      if (seen_in_row[col] == i) continue;
      seen_in_row[col] = i;
      dw[idx] += dY[static_cast<int64_t>(col) * m + i];
    }
  }
}

// ---- remaining Stan Math library kernels ----------------------------------

struct GeneralizedInverseOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::generalized_inverse(
        matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrQOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_Q(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrROp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_R(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinQOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin_Q(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinROp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin_R(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct MatrixPowerOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const int64_t n = ctx.idata[0];
    const int power = static_cast<int>(stan::math::value_of(xs[1](0)));
    return stan::math::matrix_power(matrix_at(xs, 0, n, n), power);
  }
};
struct MatrixExpMultiplyOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::matrix_exp_multiply(
        matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]),
        matrix_at(xs, 1, ctx.idata[2], ctx.idata[3]));
  }
};
struct ScaleMatrixExpMultiplyOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::scale_matrix_exp_multiply(
        xs[0](0), matrix_at(xs, 1, ctx.idata[0], ctx.idata[1]),
        matrix_at(xs, 2, ctx.idata[2], ctx.idata[3]));
  }
};
struct IncBetaOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::inc_beta(xs[0](0), xs[1](0), xs[2](0));
  }
};
struct InvIncBetaOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::inv_inc_beta(xs[0](0), xs[1](0), xs[2](0));
  }
};
struct Hypergeometric2F1Op {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_2F1(xs[0](0), xs[1](0), xs[2](0),
                                          xs[3](0));
  }
};
struct Hypergeometric3F2Op {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_3F2(xs[0], xs[1], xs[2](0));
  }
};
struct HypergeometricPFqOp {
  template <typename S>
  static S call(const KernelCtx&, std::vector<Vec<S>>& xs) {
    return stan::math::hypergeometric_pFq(xs[0], xs[1], xs[2](0));
  }
};

void quantile_fwd(KernelCtx& ctx) {
  const std::vector<double> samples(ctx.in[0].data,
                                    ctx.in[0].data + ctx.in[0].len);
  if (ctx.idata[0] == 0) {
    ctx.out.data[0] = stan::math::quantile(samples, ctx.in[1].data[0]);
    return;
  }
  const std::vector<double> probabilities(ctx.in[1].data,
                                          ctx.in[1].data + ctx.in[1].len);
  const std::vector<double> result =
      stan::math::quantile(samples, probabilities);
  std::copy(result.begin(), result.end(), ctx.out.data);
}
void quantile_bwd(KernelCtx&) {}

// A function returning a tuple of matrices and vectors writes each result
// column-major after the one before it. Forward and backward call Stan
// Math's tuple-returning function, so the results share one factorization
// and its reverse pass, as they do in CmdStan.
template <typename Tuple, typename F>
void for_each_part(Tuple&& parts, F&& f) {
  int64_t offset = 0;
  std::apply(
      [&](auto&&... part) { ((f(part, offset), offset += part.size()), ...); },
      std::forward<Tuple>(parts));
}

template <typename Op>
void packed_fwd(KernelCtx& ctx) {
  const auto store = [&ctx](const auto& parts) {
    for_each_part(parts, [&ctx](const auto& part, int64_t offset) {
      const Eigen::MatrixXd v = stan::math::value_of(part);
      std::copy(v.data(), v.data() + v.size(), ctx.out.data + offset);
    });
  };
  auto xs = load_inputs<double>(ctx);
  store(Op::template call<double>(ctx, xs));
}

template <typename Op>
void packed_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  stan::math::nested_rev_autodiff nested;
  auto xs = load_inputs<var>(ctx);
  const auto parts = Op::template call<var>(ctx, xs);
  var j = 0;
  for_each_part(parts, [&](const auto& part, int64_t offset) {
    const Eigen::Map<const Eigen::MatrixXd> seed(ctx.out_adj_vec.data + offset,
                                                 part.rows(), part.cols());
    j += stan::math::sum(stan::math::elt_multiply(part, seed));
  });
  stan::math::grad(j.vi_);
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += xs[0](i).adj();
}

template <typename Op>
void register_packed(uint16_t opcode) {
  register_kernel(opcode, Kernel{packed_fwd<Op>, packed_bwd<Op>, nullptr});
}

struct QrOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct EigendecomposeSymOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const Mat<S> m = matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]);
    return stan::math::eigendecompose_sym(m);
  }
};
struct SvdOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const Mat<S> m = matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]);
    return stan::math::svd(m);
  }
};

}  // namespace

void register_library_kernels() {
  register_kernel(OP_QUANTILE, Kernel{quantile_fwd, quantile_bwd, nullptr});
  register_kernel(OP_CSR_MATRIX_TIMES_VECTOR,
                  Kernel{csr_matvec_fwd, csr_matvec_bwd, nullptr});
  register_kernel(OP_CSR_TO_DENSE_MATRIX,
                  Kernel{csr_to_dense_fwd, csr_to_dense_bwd, nullptr});
  register_kernel(OP_GAUSSIAN_DLM_OBS_LPDF, make_gaussian_dlm_obs_kernel());
  register_kernel(OP_LOG_MIX_VEC,
                  Kernel{log_mix_vec_fwd, log_mix_vec_bwd, nullptr});
  register_hmm_marginal_kernel();
  register_kernel(
      OP_HMM_HIDDEN_STATE_PROB,
      Kernel{hmm_hidden_state_prob_fwd, hmm_hidden_state_prob_bwd, nullptr});
  register_kernel(OP_TRACE_DOT, Kernel{trace_dot_fwd, trace_dot_bwd, nullptr});
  register_kernel(OP_TRACE, Kernel{trace_fwd, trace_bwd, nullptr});
  register_kernel(OP_NORM1, Kernel{norm1_fwd, norm1_bwd, nullptr});
  register_kernel(OP_NORM2, Kernel{norm2_fwd, norm2_bwd, nullptr});
  register_kernel(OP_DISTANCE, Kernel{distance_fwd, distance_bwd, nullptr});
  register_library<IncBetaOp>(OP_INC_BETA);
  register_library<InvIncBetaOp>(OP_INV_INC_BETA);
  register_library<Hypergeometric2F1Op>(OP_HYPERGEOMETRIC_2F1);
  register_library<Hypergeometric3F2Op>(OP_HYPERGEOMETRIC_3F2);
  register_library<HypergeometricPFqOp>(OP_HYPERGEOMETRIC_PFQ);
  register_kernel(OP_DETERMINANT,
                  Kernel{determinant_fwd, determinant_bwd, nullptr});
  register_kernel(OP_LOG_DETERMINANT_SPD,
                  Kernel{log_det_spd_fwd, log_det_spd_bwd, nullptr});
  register_kernel(OP_CHOL2INV, Kernel{chol2inv_fwd, chol2inv_bwd, nullptr});
  register_library<GeneralizedInverseOp>(OP_GENERALIZED_INVERSE);
  register_library<QrQOp>(OP_QR_Q);
  register_library<QrROp>(OP_QR_R);
  register_library<QrThinQOp>(OP_QR_THIN_Q);
  register_library<QrThinROp>(OP_QR_THIN_R);
  register_packed<QrOp>(OP_QR);
  register_packed<QrThinOp>(OP_QR_THIN);
  register_packed<EigendecomposeSymOp>(OP_EIGENDECOMPOSE_SYM);
  register_packed<SvdOp>(OP_SVD);
  register_library<MatrixPowerOp>(OP_MATRIX_POWER);
  register_kernel(OP_TRACE_QUAD_FORM,
                  Kernel{trace_quad_form_fwd, trace_quad_form_bwd, nullptr});
  register_kernel(
      OP_TRACE_GEN_QUAD_FORM,
      Kernel{trace_gen_quad_form_fwd, trace_gen_quad_form_bwd, nullptr});
  register_library<MatrixExpMultiplyOp>(OP_MATRIX_EXP_MULTIPLY);
  register_library<ScaleMatrixExpMultiplyOp>(OP_SCALE_MATRIX_EXP_MULTIPLY);
}

}  // namespace stanli
