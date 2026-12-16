// Closed-form double kernels from Stan Math's library: determinant,
// log_determinant_spd, chol2inv, the trace forms, norms, distance,
// log_mix, the CSR products, hmm_hidden_state_prob and quantile.
// register_library_kernels() registers these, gaussian_dlm_obs (dlm_obs.cpp),
// hmm_marginal (hmm_marginal.cpp) and the library functions on a nested var
// tape (library_special.cpp, library_matrix_exp.cpp, library_qr.cpp,
// library_spectral.cpp, library_ginv.cpp).
#include "dlm_obs.hpp"
#include "hmm_marginal.hpp"

#include "library_fns_impl.hpp"

#include <stan/math/prim/fun/chol2inv.hpp>
#include <stan/math/prim/fun/csr_matrix_times_vector.hpp>
#include <stan/math/prim/fun/csr_to_dense_matrix.hpp>
#include <stan/math/prim/fun/determinant.hpp>
#include <stan/math/prim/fun/distance.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/norm1.hpp>
#include <stan/math/prim/fun/norm2.hpp>
#include <stan/math/prim/fun/quantile.hpp>
#include <stan/math/prim/fun/trace_dot.hpp>
#include <stan/math/prim/fun/trace_gen_quad_form.hpp>
#include <stan/math/prim/fun/trace_quad_form.hpp>
#include <stan/math/prim/prob/hmm_hidden_state_prob.hpp>
#include <stan/math/rev/fun/csr_matrix_times_vector.hpp>
#include <stan/math/rev/fun/determinant.hpp>
#include <stan/math/rev/fun/log_mix.hpp>
#include <stan/math/rev/fun/log_sum_exp.hpp>
#include <stan/math/rev/fun/norm1.hpp>
#include <stan/math/rev/fun/norm2.hpp>
#include <stan/math/rev/fun/trace_dot.hpp>
#include <stan/math/rev/fun/trace_gen_quad_form.hpp>
#include <stan/math/rev/fun/trace_quad_form.hpp>

namespace stanli {
namespace {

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
  const CMapMat a(ctx.in[0].data, n, n);
  // Match Stan Math's reverse-mode determinant(m): partialPivLu inverse
  // transpose scaled by (adj * det), including NaN on singular matrices.
  const Eigen::PartialPivLU<Mat<double>> lu(a);
  MapMat<double>(ctx.in_adj[0].data, n, n) +=
      (w * lu.determinant()) * lu.inverse().transpose();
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
  // Match Stan Math's norm2 reverse-mode: divide before scaling (including
  // 0/0 = NaN at x = 0).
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
  register_kernel(OP_DETERMINANT,
                  Kernel{determinant_fwd, determinant_bwd, nullptr});
  register_kernel(OP_LOG_DETERMINANT_SPD,
                  Kernel{log_det_spd_fwd, log_det_spd_bwd, nullptr});
  register_kernel(OP_CHOL2INV, Kernel{chol2inv_fwd, chol2inv_bwd, nullptr});
  register_kernel(OP_TRACE_QUAD_FORM,
                  Kernel{trace_quad_form_fwd, trace_quad_form_bwd, nullptr});
  register_kernel(
      OP_TRACE_GEN_QUAD_FORM,
      Kernel{trace_gen_quad_form_fwd, trace_gen_quad_form_bwd, nullptr});
  register_library_special_kernels();
  register_library_matrix_exp_kernels();
  register_library_qr_kernels();
  register_library_spectral_kernels();
  register_library_ginv_kernels();
}

}  // namespace stanli
