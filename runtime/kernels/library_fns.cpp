// Closed-form double kernels from Stan Math's library: determinant,
// log_determinant_spd, chol2inv, the trace forms, norms, distance,
// log_mix, the CSR products, hmm_hidden_state_prob and quantile.
// register_library_kernels() registers these and the library functions on a
// nested var tape (library_special.cpp, library_matrix_exp.cpp,
// library_qr.cpp, library_spectral.cpp, library_ginv.cpp).

#include "library_fns_impl.hpp"

#include <stanli/block_math.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/distance.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/quantile.hpp>

#include <sstream>
#include <string>

namespace stanli {
namespace {

// ---- pure-double matrix & vector kernels ----------------------------------

inline void set_identity(double* m, int64_t n) {
  std::fill_n(m, n * n, 0.0);
  for (int64_t i = 0; i < n; ++i) m[i + i * n] = 1.0;
}

void determinant_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const CMapMat m(ctx.in[0].data, n, n);
  stanli::checks::check_square("determinant", "m", m);
  ctx.out.data[0] = m.determinant();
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
  set_identity(inv, n);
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

int64_t log_det_spd_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  return n > 0 ? n * n + 2 * n + 1 : 0;
}

void log_det_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const CMapMat a(ctx.in[0].data, n, n);
  stanli::checks::check_symmetric("log_determinant", "M", a);
  const auto ldlt = a.ldlt();
  if (ldlt.info() != Eigen::Success)
    stanli::checks::throw_domain_error("log_determinant_spd", "matrix argument",
                                       0.0, "failed LDLT factorization");
  if (ldlt.isNegative() || (ldlt.vectorD().array() <= 1e-16).any())
    stanli::checks::throw_domain_error("log_determinant_spd", "matrix argument",
                                       0.0, "matrix is negative definite");
  ctx.out.data[0] = ldlt.vectorD().array().log().sum();
  // Stash LDLT factor (L, D, transposition indices) in scratch so backward
  // skips a second O(n^3) factorization while keeping the site stateless.
  if (ctx.scratch != nullptr) {
    const int64_t nn = n * n;
    MapMat<double>(ctx.scratch, n, n) = ldlt.matrixLDLT();
    Eigen::Map<Eigen::VectorXd>(ctx.scratch + nn, n) = ldlt.vectorD();
    const auto& piv = ldlt.transpositionsP().indices();
    for (int64_t i = 0; i < n; ++i)
      ctx.scratch[nn + n + i] = static_cast<double>(piv[i]);
    ctx.scratch[nn + 2 * n] = 1.0;
  }
}

void log_det_spd_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const int64_t nn = n * n;
  if (ctx.scratch != nullptr && ctx.scratch[nn + 2 * n] == 1.0) {
    ScratchMark mark(ctx_scratch(ctx));
    double* buf = mark.arena()->alloc<double>(static_cast<size_t>(nn));
    MapMat<double> inv_a(buf, n, n);
    inv_a.setIdentity();
    const CMapMat ldlt_m(ctx.scratch, n, n);
    const Eigen::Map<const Eigen::VectorXd> d(ctx.scratch + nn, n);
    const double* piv = ctx.scratch + nn + n;
    // Apply P * inv_a.
    for (int64_t i = 0; i < n; ++i) {
      const int64_t p = static_cast<int64_t>(piv[i]);
      if (p != i) inv_a.row(i).swap(inv_a.row(p));
    }
    // Unit-lower triangular solve L * Y = P * I.
    ldlt_m.triangularView<Eigen::UnitLower>().solveInPlace(inv_a);
    // Diagonal solve D * Z = Y.
    for (int64_t i = 0; i < n; ++i) inv_a.row(i) /= d[i];
    // Unit-upper triangular solve L^T * W = Z.
    ldlt_m.triangularView<Eigen::UnitLower>().transpose().solveInPlace(inv_a);
    // Apply P^T * W.
    for (int64_t i = n; i-- > 0;) {
      const int64_t p = static_cast<int64_t>(piv[i]);
      if (p != i) inv_a.row(i).swap(inv_a.row(p));
    }
    MapMat<double>(ctx.in_adj[0].data, n, n) += ctx.out_adj * inv_a.transpose();
    return;
  }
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
  const CMapMat L(ctx.in[0].data, n, n);
  stanli::checks::check_square("chol2inv", "L", L);
  for (int64_t col = 1; col < L.cols(); ++col) {
    for (int64_t row = 0; row < col && row < L.rows(); ++row) {
      if (L(row, col) != 0) {
        std::stringstream msg;
        msg << "is not lower triangular; L[" << (row + 1) << "," << (col + 1)
            << "]=";
        stanli::checks::throw_domain_error("chol2inv", "L", L(row, col),
                                           msg.str().c_str());
      }
    }
  }
  if (n == 0) return;
  if (n == 1) {
    ctx.out.data[0] = 1.0 / (L(0, 0) * L(0, 0));
    return;
  }
  const Mat<double> M =
      L.triangularView<Eigen::Lower>().solve(Mat<double>::Identity(n, n));
  MapMat<double>(ctx.out.data, n, n) = M.transpose() * M;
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

  set_identity(M, n);
  dense_blas::trsm_or_portable(true, true, false, false, n, n, 1.0, L, n, M, n);
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i)
      S[i + j * n] = dY[i + j * n] + dY[j + i * n];
  dense_blas::gemm_or_portable(false, false, n, n, n, 1.0, M, n, S, n, 0.0, tmp,
                               n);
  dense_blas::gemm_or_portable(false, true, n, n, n, 1.0, tmp, n, M, n, 0.0, dL,
                               n);
  dense_blas::trsm_or_portable(true, true, true, false, n, n, 1.0, L, n, dL, n);

  const bool dl_has_nan =
      std::any_of(dL, dL + nn, [](double v) { return std::isnan(v); });
  if (dl_has_nan) {
    bool all_fin = true;
    for (int64_t i = 0; i < nn && all_fin; ++i)
      all_fin = std::isfinite(M[i]) && std::isfinite(S[i]);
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
  const CMapMat A(ctx.in[0].data, r0, c0);
  const CMapMat B(ctx.in[1].data, r1, c1);
  stanli::checks::check_size_match("trace_dot", "A.cols()", A.cols(),
                                   "B.rows()", B.rows());
  stanli::checks::check_size_match("trace_dot", "A.rows()", A.rows(),
                                   "B.cols()", B.cols());
  ctx.out.data[0] = A.cwiseProduct(B.transpose()).sum();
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
  ctx.out.data[0] = CMapVec(ctx.in[0].data, ctx.in[0].len).template lpNorm<1>();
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
  ctx.out.data[0] = CMapVec(ctx.in[0].data, ctx.in[0].len).template lpNorm<2>();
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

inline void fill_log_theta(const double* theta, double* log_theta,
                           int64_t width) {
  if (width >= 16)
    for (int64_t off = 0; off < width; off += 64)
      block_math::block_log(
          theta + off, log_theta + off,
          static_cast<int>(std::min<int64_t>(64, width - off)));
  else
    for (int64_t n = 0; n < width; ++n) log_theta[n] = std::log(theta[n]);
}

inline void fill_log_mix_tmp(const double* lam, const double* log_theta,
                             double* tmp, int64_t width, double& mx,
                             int64_t& m_idx) {
  mx = width > 0 ? lam[0] + log_theta[0] : 0.0;
  m_idx = 0;
  for (int64_t n = 0; n < width; ++n) {
    const double v = lam[n] + log_theta[n];
    tmp[n] = v;
    if (v > mx) {
      mx = v;
      m_idx = n;
    }
  }
}

inline double log_mix_lse_chunked(const double* tmp, int64_t width, double mx,
                                  int64_t m_idx) {
  if (!std::isfinite(mx)) return stan::math::log_sum_exp(CMapVec(tmp, width));
  alignas(64) double xbuf[64], ebuf[64];
  double sum_nonmax = 0.0;
  for (int64_t off = 0; off < width; off += 64) {
    const int k = static_cast<int>(std::min<int64_t>(64, width - off));
    for (int i = 0; i < k; ++i) xbuf[i] = tmp[off + i] - mx;
    block_math::block_exp(xbuf, ebuf, k);
    for (int i = 0; i < k; ++i)
      if (off + i != m_idx) sum_nonmax += ebuf[i];
  }
  const double val = mx + std::log1p(sum_nonmax);
  return (sum_nonmax >= 0.0 && std::isfinite(val))
             ? val
             : stan::math::log_sum_exp(CMapVec(tmp, width));
}

void log_mix_vec_fwd(KernelCtx& ctx) {
  const int64_t arrays = ctx.idata[0], width = ctx.idata[1];
  const CMapVec theta(ctx.in[0].data, ctx.in[0].len);
  if (arrays < 0) {
    ctx.out.data[0] =
        stan::math::log_mix(theta, CMapVec(ctx.in[1].data, ctx.in[1].len));
    return;
  }
  stanli::checks::check_bounded("log_mix", "theta", theta, 0, 1);
  if (width <= 0 || arrays == 0) {
    ctx.out.data[0] =
        arrays == 0
            ? 0.0
            : stan::math::log_mix(
                  theta, std::vector<Vec<double>>(static_cast<size_t>(arrays),
                                                  Vec<double>(width)));
    return;
  }
  for (int64_t m = 0; m < arrays; ++m) {
    const CMapVec lam(ctx.in[1].data + m * width, width);
    stanli::checks::check_not_nan("log_mix", "lambda", lam);
    stanli::checks::check_finite("log_mix", "lambda", lam);
    stanli::checks::check_consistent_sizes("log_mix", "theta", theta, "lambda",
                                           lam);
  }
  ScratchMark scratch(ctx_scratch(ctx));
  double* log_theta = scratch.alloc<double>(static_cast<size_t>(width));
  double* tmp = scratch.alloc<double>(static_cast<size_t>(width));
  double* logp = scratch.alloc<double>(static_cast<size_t>(arrays));
  fill_log_theta(ctx.in[0].data, log_theta, width);
  for (int64_t m = 0; m < arrays; ++m) {
    double mx = 0.0;
    int64_t m_idx = 0;
    fill_log_mix_tmp(ctx.in[1].data + m * width, log_theta, tmp, width, mx,
                     m_idx);
    logp[m] = log_mix_lse_chunked(tmp, width, mx, m_idx);
  }
  ctx.out.data[0] = CMapVec(logp, arrays).sum();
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
  double* log_theta = scratch.alloc<double>(static_cast<size_t>(M));
  double* tmp = scratch.alloc<double>(static_cast<size_t>(M));
  fill_log_theta(ctx.in[0].data, log_theta, M);
  alignas(64) double xbuf[64], ebuf[64];
  for (int64_t a = 0; a < arrays; ++a) {
    const double* lam = ctx.in[1].data + a * M;
    double mx = 0.0;
    int64_t m_idx = 0;
    fill_log_mix_tmp(lam, log_theta, tmp, M, mx, m_idx);
    const double lp = M >= 16 ? log_mix_lse_chunked(tmp, M, mx, m_idx)
                              : stan::math::log_sum_exp(CMapVec(tmp, M));
    double* adj0 = ctx.in_adj[0].data;
    double* adj1 = a1 ? ctx.in_adj[1].data + a * M : nullptr;
    if (M >= 16 && std::isfinite(lp)) {
      auto accum_exp = [&](double* dst, const double* base) {
        for (int64_t off = 0; off < M; off += 64) {
          const int k = static_cast<int>(std::min<int64_t>(64, M - off));
          bool all_fin = true;
          for (int i = 0; i < k; ++i) {
            const double d = base[off + i] - lp;
            const bool fin = std::isfinite(d);
            xbuf[i] = fin ? d : 0.0;
            all_fin &= fin;
          }
          block_math::block_exp(xbuf, ebuf, k);
          if (!all_fin) [[unlikely]] {
            for (int i = 0; i < k; ++i) {
              const double d = base[off + i] - lp;
              if (!std::isfinite(d)) ebuf[i] = std::exp(d);
            }
          }
          for (int i = 0; i < k; ++i) dst[off + i] += w * ebuf[i];
        }
      };
      if (a0) accum_exp(adj0, lam);
      if (a1) accum_exp(adj1, tmp);
    } else {
      for (int64_t m = 0; m < M; ++m) {
        if (a0) adj0[m] += w * std::exp(lam[m] - lp);
        if (a1) adj1[m] += w * std::exp(tmp[m] - lp);
      }
    }
  }
}

void hmm_hidden_state_prob_fwd(KernelCtx& ctx) {
  const int64_t states = ctx.idata[0], steps = ctx.idata[1];
  const CMapMat log_omegas(ctx.in[0].data, states, steps);
  const CMapMat Gamma_dbl(ctx.in[1].data, states, states);
  const CMapVec rho_dbl(ctx.in[2].data, ctx.in[2].len);
  const int n_states = static_cast<int>(states);
  const int n_transitions = static_cast<int>(steps) - 1;
  ScratchMark scratch(ctx_scratch(ctx));
  const size_t n_mat = static_cast<size_t>(states * steps);
  MapMat<double> omegas(scratch.alloc<double>(n_mat), n_states, steps);
  omegas.array() = log_omegas.array().exp();
  stanli::checks::hmm_check(log_omegas, Gamma_dbl, rho_dbl,
                            "hmm_hidden_state_prob");
  MapMat<double> alphas(scratch.alloc<double>(n_mat), n_states,
                        n_transitions + 1);
  Eigen::Map<Vec<double>> beta(
      scratch.alloc<double>(static_cast<size_t>(n_states)), n_states);
  Eigen::Map<Vec<double>> tmp(
      scratch.alloc<double>(static_cast<size_t>(n_states)), n_states);
  alphas.col(0) = omegas.col(0).cwiseProduct(rho_dbl);
  alphas.col(0) /= alphas.col(0).maxCoeff();
  for (int n = 0; n < n_transitions; ++n) {
    tmp.noalias() = Gamma_dbl.transpose() * alphas.col(n);
    alphas.col(n + 1) = omegas.col(n + 1).cwiseProduct(tmp);
  }
  beta.setOnes();
  alphas.col(n_transitions) /= alphas.col(n_transitions).sum();
  for (int n = n_transitions; n-- > 0;) {
    tmp.noalias() = Gamma_dbl * omegas.col(n + 1).cwiseProduct(beta);
    beta = tmp;
    beta /= beta.maxCoeff();
    alphas.col(n) = alphas.col(n).cwiseProduct(beta);
    alphas.col(n) /= alphas.col(n).sum();
  }
  MapMat<double>(ctx.out.data, alphas.rows(), alphas.cols()) = alphas;
}
void hmm_hidden_state_prob_bwd(KernelCtx&) {}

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
  register_kernel(OP_LOG_MIX_VEC,
                  Kernel{log_mix_vec_fwd, log_mix_vec_bwd, nullptr});
  register_kernel(
      OP_HMM_HIDDEN_STATE_PROB,
      Kernel{hmm_hidden_state_prob_fwd, hmm_hidden_state_prob_bwd, nullptr});
  register_kernel(OP_TRACE_DOT, Kernel{trace_dot_fwd, trace_dot_bwd, nullptr});
  register_kernel(OP_TRACE, Kernel{trace_fwd, trace_bwd, nullptr, nullptr,
                                   backward_reads_none});
  register_kernel(OP_NORM1, Kernel{norm1_fwd, norm1_bwd, nullptr});
  register_kernel(OP_NORM2, Kernel{norm2_fwd, norm2_bwd, nullptr});
  register_kernel(OP_DISTANCE, Kernel{distance_fwd, distance_bwd, nullptr});
  register_kernel(OP_DETERMINANT,
                  Kernel{determinant_fwd, determinant_bwd, nullptr});
  register_kernel(
      OP_LOG_DETERMINANT_SPD,
      Kernel{log_det_spd_fwd, log_det_spd_bwd, log_det_spd_scratch});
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
