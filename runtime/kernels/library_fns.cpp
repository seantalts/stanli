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

#include <stanli/dense_blas.hpp>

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
#include <stan/math/prim/prob/hmm_hidden_state_prob.hpp>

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
  const int64_t nn = n * n;
  const bool use_stack = (n <= 8);
  double stack_lu[64];
  double stack_inv[64];
  int64_t stack_piv[8];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));
  double* lu =
      use_stack ? stack_lu : mark.alloc<double>(static_cast<size_t>(nn));
  double* inv =
      use_stack ? stack_inv : mark.alloc<double>(static_cast<size_t>(nn));
  int64_t* piv =
      use_stack ? stack_piv : mark.alloc<int64_t>(static_cast<size_t>(n));
  std::memcpy(lu, ctx.in[0].data, static_cast<size_t>(nn) * sizeof(double));
  const int info = dense_blas::getrf_or_portable(n, n, lu, n, piv);
  double det = 1.0;
  for (int64_t i = 0; i < n; ++i) {
    det *= lu[i + i * n];
    if (piv[i] != i) det = -det;
  }
  std::fill_n(inv, nn, 0.0);
  for (int64_t i = 0; i < n; ++i) inv[i + i * n] = 1.0;
  // A^T * inv = I => inv = A^{-T}. Use portable::getrs when singular to keep
  // IEEE 0/0 -> NaN parity with Eigen's PartialPivLU inverse.
  if (info == 0) {
    dense_blas::getrs_or_portable(true, n, n, lu, n, piv, inv, n);
  } else {
    dense_blas::portable::getrs(true, n, n, lu, n, piv, inv, n);
  }
  const double scale = w * det;
  double* adj = ctx.in_adj[0].data;
  for (int64_t i = 0; i < nn; ++i) adj[i] += scale * inv[i];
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

// a * b (n x n column-major), where a term with a zero factor contributes 0
// even if the other factor is inf.
void product_without_zero_terms(int64_t n, const double* a, const double* b,
                                double* c) {
  std::fill_n(c, n * n, 0.0);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t k = 0; k < n; ++k) {
      const double bkj = b[k + j * n];
      if (bkj == 0.0) continue;
      for (int64_t i = 0; i < n; ++i) {
        const double aik = a[i + k * n];
        if (aik != 0.0) c[i + j * n] += aik * bkj;
      }
    }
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
  const int64_t nn = n * n;
  const double* L = ctx.in[0].data;
  const double* dY = ctx.out_adj_vec.data;
  // Y = M^T M with M = L^{-1}. Follow Stan's two reverse steps rather than
  // the folded -Y (dY + dY^T) M^T: Y = M^T M can overflow where M does not,
  // and an overflowed Y times a zero adjoint gives NaN.
  //   crossprod:        dM = M (dY + dY^T)
  //   mdivide_left_tri: dL = -L^{-T} (dM M^T), lower triangle only.
  const bool use_stack = (n <= 8);
  double stack_m[64];
  double stack_s[64];
  double stack_tmp[64];
  double stack_dl[64];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));
  double* M = use_stack ? stack_m : mark.alloc<double>(static_cast<size_t>(nn));
  double* S = use_stack ? stack_s : mark.alloc<double>(static_cast<size_t>(nn));
  double* tmp =
      use_stack ? stack_tmp : mark.alloc<double>(static_cast<size_t>(nn));
  double* dL =
      use_stack ? stack_dl : mark.alloc<double>(static_cast<size_t>(nn));

  std::fill_n(M, nn, 0.0);
  for (int64_t i = 0; i < n; ++i) M[i + i * n] = 1.0;
  dense_blas::trsm_or_portable(true, true, false, false, n, n, 1.0, L, n, M, n);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i)
      S[i + j * n] = dY[i + j * n] + dY[j + i * n];
  dense_blas::gemm_or_portable(false, false, n, n, n, 1.0, M, n, S, n, 0.0, tmp,
                               n);
  dense_blas::gemm_or_portable(false, true, n, n, n, 1.0, tmp, n, M, n, 0.0, dL,
                               n);
  dense_blas::trsm_or_portable(true, true, true, false, n, n, 1.0, L, n, dL, n);

  bool dl_has_nan = false;
  for (int64_t i = 0; i < nn; ++i) {
    if (std::isnan(dL[i])) {
      dl_has_nan = true;
      break;
    }
  }
  if (dl_has_nan) {
    bool all_fin = true;
    for (int64_t i = 0; i < nn; ++i) {
      if (!std::isfinite(M[i]) || !std::isfinite(S[i])) {
        all_fin = false;
        break;
      }
    }
    if (all_fin) {
      // A product that overflows to inf, times a zero entry of M, gives
      // inf * 0 = NaN where the derivative is 0 (diagonal L of 1e-150, seed on
      // Y11: dL00 is 0). Redo the products dropping every term with a zero
      // factor; M^T replaces the solve with L^T.
      double* Mt = mark.alloc<double>(static_cast<size_t>(nn));
      for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < n; ++i) Mt[j + i * n] = M[i + j * n];
      product_without_zero_terms(n, M, S, tmp);
      product_without_zero_terms(n, tmp, Mt, dL);
      product_without_zero_terms(n, Mt, dL, tmp);
      std::memcpy(dL, tmp, static_cast<size_t>(nn) * sizeof(double));
    }
  }
  double* adj_L = ctx.in_adj[0].data;
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = j; i < n; ++i) adj_L[i + j * n] -= dL[i + j * n];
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
  ScratchMark scratch(ctx_scratch(ctx));
  const CMapVec theta(ctx.in[0].data, M);
  Eigen::Map<Vec<double>> log_theta(
      scratch.arena()->alloc<double>(static_cast<size_t>(M)), M);
  log_theta = theta.array().log();
  Eigen::Map<Vec<double>> tmp(
      scratch.arena()->alloc<double>(static_cast<size_t>(M)), M);
  for (int64_t a = 0; a < arrays; ++a) {
    const CMapVec lam(ctx.in[1].data + a * M, M);
    tmp.noalias() = log_theta + lam;
    const double lp = stan::math::log_sum_exp(tmp);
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
  ScratchMark scratch(ctx_scratch(ctx));
  const int64_t ncols = ctx.idata[1];
  int64_t* seen_in_row =
      scratch.arena()->alloc<int64_t>(static_cast<size_t>(ncols));
  std::fill_n(seen_in_row, ncols, int64_t{-1});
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
  // trace_quad_form and trace_gen_quad_form have no kernel: the MIR lowering
  // and interpreter inline them from runtime/stdlib/matrix/.
  register_library_special_kernels();
  register_library_matrix_exp_kernels();
  register_library_qr_kernels();
  register_library_spectral_kernels();
  register_library_ginv_kernels();
}

}  // namespace stanli
