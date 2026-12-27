// Active-dimension dense linear-algebra and multivariate-normal kernels for
// bounded runtime-sized submatrices/subvectors stored in fixed-capacity
// column-major buffers (leading dimension = static capacity from idata).
//
// Contract shared by every OP_BOUNDED_* opcode:
//   - Scalar runtime dimensions are passed as 1-element double inputs and
//     validated to be finite exact integers in [0, max_dim].
//   - Forward zeros every unused output lane (row >= active_r || col >=
//     active_c).
//   - Backward reads and accumulates strictly inside active [0..active-1]
//     lanes so NaN-poisoned padding lanes never contaminate outputs or
//     active gradients.
#include "matrix_fns_impl.hpp"

#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/constants.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <cmath>
#include <stdexcept>

namespace stanli {
namespace {
namespace bounded_detail {

int64_t checked_dim(const char* fn, const char* name, const Desc& d,
                    int64_t max_dim) {
  if (d.len < 1 || !d.data)
    throw std::invalid_argument(std::string(fn) + ": missing " + name);
  const double raw = d.data[0];
  if (!std::isfinite(raw) || std::trunc(raw) != raw)
    stanli::checks::throw_domain_error(fn, name, raw,
                                       "must be a finite integer, found ");
  if (raw < 0.0 || raw > static_cast<double>(max_dim)) {
    const std::string msg =
        "is out of bounds [0, " + std::to_string(max_dim) + "], found ";
    stanli::checks::throw_domain_error(fn, name, raw, msg.c_str());
  }
  return static_cast<int64_t>(raw);
}

void check_idata(const char* fn, const KernelCtx& ctx, int64_t need) {
  if (ctx.n_idata < need || !ctx.idata)
    throw std::logic_error(std::string(fn) + ": missing capacity idata");
}

void pack_rect(const double* src, int64_t ld, int64_t r, int64_t c, MatD& dst) {
  dst.resize(r, c);
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src + j * ld, r, dst.data() + j * r);
}

void pack_lower(const double* src, int64_t ld, int64_t k, MatD& dst) {
  dst.setZero(k, k);
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = j; i < k; ++i) dst(i, j) = src[i + j * ld];
}

void pack_vec(const double* src, int64_t k, VecD& dst) {
  dst.resize(k);
  std::copy_n(src, k, dst.data());
}

void scatter_rect_zero(const MatD& src, double* dst, int64_t max_r,
                       int64_t max_c) {
  std::fill_n(dst, max_r * max_c, 0.0);
  const int64_t r = src.rows(), c = src.cols();
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src.data() + j * r, r, dst + j * max_r);
}

void accum_rect(const MatD& grad, double* dst, int64_t ld) {
  const int64_t r = grad.rows(), c = grad.cols();
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i) dst[i + j * ld] += grad(i, j);
}

void accum_lower(const MatD& grad, double* dst, int64_t ld) {
  const int64_t k = grad.rows();
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = j; i < k; ++i) dst[i + j * ld] += grad(i, j);
}

void accum_vec(const VecD& grad, double* dst) {
  const int64_t k = grad.size();
  for (int64_t i = 0; i < k; ++i) dst[i] += grad[i];
}

void check_finite_vec(const char* fn, const char* arg, const VecD& v) {
  for (int64_t i = 0; i < v.size(); ++i)
    if (!std::isfinite(v[i]))
      stanli::checks::throw_domain_error(fn, arg, v[i],
                                         "is not finite, found ");
}

Eigen::LLT<MatD> factor_spd(const char* fn, const char* arg, const MatD& A) {
  stanli::checks::check_symmetric(fn, arg, A);
  stanli::checks::check_not_nan(fn, arg, A);
  Eigen::LLT<MatD> llt(A);
  if (llt.info() != Eigen::Success ||
      !(llt.matrixL().toDenseMatrix().diagonal().array() > 0.0).all())
    stanli::checks::throw_domain_error(fn, "Matrix",
                                       " is not positive definite", arg);
  return llt;
}

// 1. OP_BOUNDED_CHOLESKY: in=(M[max_n*max_n], k[1]), idata={max_n} -> L
void bchol_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "cholesky_decompose";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[1], max_n);
  if (k == 0) {
    std::fill_n(ctx.out.data, max_n * max_n, 0.0);
    return;
  }
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  const Eigen::LLT<MatD> llt = factor_spd(fn, "m", A);
  const MatD L = llt.matrixL().toDenseMatrix();
  scatter_rect_zero(L, ctx.out.data, max_n, max_n);
}

void bchol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("cholesky_decompose", "k", ctx.in[1], max_n);
  if (k == 0) return;
  MatD L, G;
  pack_lower(ctx.out.data, max_n, k, L);
  pack_lower(ctx.out_adj_vec.data, max_n, k, G);
  MatD dA = MatD::Zero(k, k);
  chol_bwd_lower(L.data(), G.data(), k, dA.data(), ctx_scratch(ctx));
  accum_lower(dA, ctx.in_adj[0].data, max_n);
}

// 2. OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW: in=(L, B, k, m), idata={max_n, max_m} ->
// X
void btri_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "mdivide_left_tri_low";
  check_idata(fn, ctx, 2);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim(fn, "k", ctx.in[2], max_n);
  const int64_t m = checked_dim(fn, "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) {
    std::fill_n(ctx.out.data, max_n * max_m, 0.0);
    return;
  }
  MatD L, B;
  pack_lower(ctx.in[0].data, max_n, k, L);
  pack_rect(ctx.in[1].data, max_n, k, m, B);
  L.triangularView<Eigen::Lower>().solveInPlace(B);
  scatter_rect_zero(B, ctx.out.data, max_n, max_m);
}

void btri_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim("mdivide_left_tri_low", "k", ctx.in[2], max_n);
  const int64_t m = checked_dim("mdivide_left_tri_low", "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) return;
  MatD L, X, dB;
  pack_lower(ctx.in[0].data, max_n, k, L);
  pack_rect(ctx.out.data, max_n, k, m, X);
  pack_rect(ctx.out_adj_vec.data, max_n, k, m, dB);
  L.triangularView<Eigen::Lower>().transpose().solveInPlace(dB);
  if (ctx.in_adj[1].data) accum_rect(dB, ctx.in_adj[1].data, max_n);
  if (ctx.in_adj[0].data) {
    MatD dL(k, k);
    eigen_dgemm_into(dL.data(), k, k, m, dB.data(), k, false, X.data(), k, true,
                     -1.0, 0.0);
    accum_lower(dL, ctx.in_adj[0].data, max_n);
  }
}

// 3. OP_BOUNDED_MDIVIDE_LEFT_SPD: in=(A, B, k, m), idata={max_n, max_m} -> X
void bspd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "mdivide_left_spd";
  check_idata(fn, ctx, 2);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim(fn, "k", ctx.in[2], max_n);
  const int64_t m = checked_dim(fn, "m", ctx.in[3], max_m);
  if (k == 0) {
    std::fill_n(ctx.out.data, max_n * max_m, 0.0);
    return;
  }
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  const Eigen::LLT<MatD> llt = factor_spd(fn, "A", A);
  if (m == 0) {
    std::fill_n(ctx.out.data, max_n * max_m, 0.0);
    return;
  }
  MatD B;
  pack_rect(ctx.in[1].data, max_n, k, m, B);
  llt.solveInPlace(B);
  scatter_rect_zero(B, ctx.out.data, max_n, max_m);
}

void bspd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim("mdivide_left_spd", "k", ctx.in[2], max_n);
  const int64_t m = checked_dim("mdivide_left_spd", "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) return;
  MatD A, X, dB;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  pack_rect(ctx.out.data, max_n, k, m, X);
  pack_rect(ctx.out_adj_vec.data, max_n, k, m, dB);
  Eigen::LLT<MatD> llt(A);
  llt.solveInPlace(dB);
  if (ctx.in_adj[1].data) accum_rect(dB, ctx.in_adj[1].data, max_n);
  if (ctx.in_adj[0].data) {
    MatD dA(k, k);
    eigen_dgemm_into(dA.data(), k, k, m, dB.data(), k, false, X.data(), k, true,
                     -1.0, 0.0);
    accum_rect(dA, ctx.in_adj[0].data, max_n);
  }
}

// 4. OP_BOUNDED_INVERSE_SPD: in=(A, k), idata={max_n} -> Inv
void binv_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "inverse_spd";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[1], max_n);
  if (k == 0) {
    std::fill_n(ctx.out.data, max_n * max_n, 0.0);
    return;
  }
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  stanli::checks::check_symmetric(fn, "m", A);
  stanli::checks::check_not_nan(fn, "m", A);
  // Symmetrize before factoring so forward matches inverse_spd and
  // binv_spd_bwd when off-diagonal entries differ within check_symmetric tol.
  const MatD sym = 0.5 * A + 0.5 * A.transpose();
  Eigen::LLT<MatD> llt(sym);
  if (llt.info() != Eigen::Success ||
      !(llt.matrixL().toDenseMatrix().diagonal().array() > 0.0).all())
    stanli::checks::throw_domain_error(fn, "Matrix",
                                       " is not positive definite", "m");
  MatD Inv = MatD::Identity(k, k);
  llt.solveInPlace(Inv);
  scatter_rect_zero(Inv, ctx.out.data, max_n, max_n);
}

void binv_spd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("inverse_spd", "k", ctx.in[1], max_n);
  if (k == 0) return;
  MatD Inv, dInv;
  pack_rect(ctx.out.data, max_n, k, k, Inv);
  pack_rect(ctx.out_adj_vec.data, max_n, k, k, dInv);
  MatD tmp(k, k), adj_m(k, k);
  eigen_dgemm_into(tmp.data(), k, k, k, Inv.data(), k, true, dInv.data(), k,
                   false, 1.0, 0.0);
  eigen_dgemm_into(adj_m.data(), k, k, k, tmp.data(), k, false, Inv.data(), k,
                   true, -1.0, 0.0);
  // Halve before adding to avoid overflow near double max.
  accum_rect(0.5 * adj_m + 0.5 * adj_m.transpose(), ctx.in_adj[0].data, max_n);
}

// 5. OP_BOUNDED_LOG_DET_SPD: in=(A, k), idata={max_n} -> scalar
void blogdet_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "log_determinant_spd";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[1], max_n);
  if (k == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  stanli::checks::check_symmetric("log_determinant", "M", A);
  const auto ldlt = A.ldlt();
  if (ldlt.info() != Eigen::Success) {
    constexpr double y = 0;
    stanli::checks::throw_domain_error(fn, "matrix argument", y,
                                       "failed LDLT factorization");
  }
  if (ldlt.isNegative() || (ldlt.vectorD().array() <= 1e-16).any()) {
    constexpr double y = 0;
    stanli::checks::throw_domain_error(fn, "matrix argument", y,
                                       "matrix is negative definite");
  }
  ctx.out.data[0] = ldlt.vectorD().array().log().sum();
}

void blogdet_spd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("log_determinant_spd", "k", ctx.in[1], max_n);
  if (k == 0) return;
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  const auto ldlt = A.ldlt();
  MatD Inv = MatD::Identity(k, k);
  ldlt.solveInPlace(Inv);
  accum_rect(ctx.out_adj * Inv.transpose(), ctx.in_adj[0].data, max_n);
}

// 6. OP_BOUNDED_DETERMINANT: in=(A, k), idata={max_n} -> scalar
void bdet_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "determinant";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[1], max_n);
  if (k == 0) {
    ctx.out.data[0] = 1.0;
    return;
  }
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  ctx.out.data[0] = A.partialPivLu().determinant();
}

void bdet_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("determinant", "k", ctx.in[1], max_n);
  if (k == 0) return;
  MatD A;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  const double det = ctx.out.data[0];
  const auto lu = A.partialPivLu();
  MatD dA = ctx.out_adj * det * lu.inverse().transpose();
  accum_rect(dA, ctx.in_adj[0].data, max_n);
}

// 7. OP_BOUNDED_MULTI_NORMAL_CHOLESKY: in=(y, mu, L, k), idata={max_n},
//    variant=DensityMode -> scalar
void bmn_chol_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "multi_normal_cholesky_lpdf";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[3], max_n);
  if (k == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const DensityMode mode = DensityMode::of(ctx.variant);
  VecD y, mu;
  MatD L;
  pack_vec(ctx.in[0].data, k, y);
  pack_vec(ctx.in[1].data, k, mu);
  pack_lower(ctx.in[2].data, max_n, k, L);
  stanli::checks::check_not_nan(fn, "y", y);
  check_finite_vec(fn, "mu", mu);
  double lp = mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  if (mode.propto && (mode.active & 0x7u) == 0u) {
    ctx.out.data[0] = lp;
    return;
  }
  if (!mode.propto || mode.is_active(2)) lp -= L.diagonal().array().log().sum();
  VecD z = y - mu;
  L.triangularView<Eigen::Lower>().solveInPlace(z);
  lp -= 0.5 * z.dot(z);
  ctx.out.data[0] = lp;
}

void bmn_chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data && !ctx.in_adj[2].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k =
      checked_dim("multi_normal_cholesky_lpdf", "k", ctx.in[3], max_n);
  if (k == 0) return;
  const DensityMode mode = DensityMode::of(ctx.variant);
  VecD y, mu;
  MatD L;
  pack_vec(ctx.in[0].data, k, y);
  pack_vec(ctx.in[1].data, k, mu);
  pack_lower(ctx.in[2].data, max_n, k, L);
  VecD z = y - mu;
  L.triangularView<Eigen::Lower>().solveInPlace(z);
  VecD half = z;
  L.triangularView<Eigen::Lower>().transpose().solveInPlace(half);
  const double w = ctx.out_adj;
  if (ctx.in_adj[0].data && mode.is_active(0))
    accum_vec(-w * half, ctx.in_adj[0].data);
  if (ctx.in_adj[1].data && mode.is_active(1))
    accum_vec(w * half, ctx.in_adj[1].data);
  if (ctx.in_adj[2].data && mode.is_active(2)) {
    MatD dL = half * z.transpose();
    for (int64_t i = 0; i < k; ++i) dL(i, i) -= 1.0 / L(i, i);
    accum_lower(w * dL, ctx.in_adj[2].data, max_n);
  }
}

// 8. OP_BOUNDED_MULTI_NORMAL: in=(y, mu, Sigma, k), idata={max_n},
//    variant=DensityMode -> scalar
void bmn_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "multi_normal_lpdf";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[3], max_n);
  stanli::checks::check_positive(fn, "Covariance matrix rows", k);
  const DensityMode mode = DensityMode::of(ctx.variant);
  VecD y, mu;
  MatD Sigma;
  pack_vec(ctx.in[0].data, k, y);
  pack_vec(ctx.in[1].data, k, mu);
  pack_rect(ctx.in[2].data, max_n, k, k, Sigma);
  stanli::checks::check_not_nan(fn, "y", y);
  check_finite_vec(fn, "mu", mu);
  const Eigen::LLT<MatD> llt = factor_spd(fn, "Sigma", Sigma);
  double lp = mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  if (mode.propto && (mode.active & 0x7u) == 0u) {
    ctx.out.data[0] = lp;
    return;
  }
  if (!mode.propto || mode.is_active(2))
    lp -= llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
  const VecD diff = y - mu;
  VecD half = diff;
  llt.solveInPlace(half);
  lp -= 0.5 * diff.dot(half);
  ctx.out.data[0] = lp;
}

void bmn_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data && !ctx.in_adj[2].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("multi_normal_lpdf", "k", ctx.in[3], max_n);
  if (k == 0) return;
  const DensityMode mode = DensityMode::of(ctx.variant);
  VecD y, mu;
  MatD Sigma;
  pack_vec(ctx.in[0].data, k, y);
  pack_vec(ctx.in[1].data, k, mu);
  pack_rect(ctx.in[2].data, max_n, k, k, Sigma);
  Eigen::LLT<MatD> llt(Sigma);
  const VecD diff = y - mu;
  VecD half = diff;
  llt.solveInPlace(half);
  const double w = ctx.out_adj;
  if (ctx.in_adj[0].data && mode.is_active(0))
    accum_vec(-w * half, ctx.in_adj[0].data);
  if (ctx.in_adj[1].data && mode.is_active(1))
    accum_vec(w * half, ctx.in_adj[1].data);
  if (ctx.in_adj[2].data && mode.is_active(2)) {
    MatD Inv = MatD::Identity(k, k);
    llt.solveInPlace(Inv);
    const MatD dS = 0.5 * (half * half.transpose() - Inv);
    accum_rect(w * dS, ctx.in_adj[2].data, max_n);
  }
}

// 9. OP_BOUNDED_QUAD_FORM: in=(A, B, k, m), idata={max_n, max_m} -> C
void bqf_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "quad_form";
  check_idata(fn, ctx, 2);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim(fn, "k", ctx.in[2], max_n);
  const int64_t m = checked_dim(fn, "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) {
    std::fill_n(ctx.out.data, max_m * max_m, 0.0);
    return;
  }
  MatD A, B;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  pack_rect(ctx.in[1].data, max_n, k, m, B);
  MatD tmp(m, k), C(m, m);
  eigen_dgemm_into(tmp.data(), m, k, k, B.data(), k, true, A.data(), k, false,
                   1.0, 0.0);
  eigen_dgemm_into(C.data(), m, m, k, tmp.data(), m, false, B.data(), k, false,
                   1.0, 0.0);
  scatter_rect_zero(C, ctx.out.data, max_m, max_m);
}

void bqf_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim("quad_form", "k", ctx.in[2], max_n);
  const int64_t m = checked_dim("quad_form", "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) return;
  MatD A, B, dC;
  pack_rect(ctx.in[0].data, max_n, k, k, A);
  pack_rect(ctx.in[1].data, max_n, k, m, B);
  pack_rect(ctx.out_adj_vec.data, max_m, m, m, dC);
  if (ctx.in_adj[0].data) {
    MatD bd(k, m), dA(k, k);
    eigen_dgemm_into(bd.data(), k, m, m, B.data(), k, false, dC.data(), m,
                     false, 1.0, 0.0);
    eigen_dgemm_into(dA.data(), k, k, m, bd.data(), k, false, B.data(), k, true,
                     1.0, 0.0);
    accum_rect(dA, ctx.in_adj[0].data, max_n);
  }
  if (ctx.in_adj[1].data) {
    MatD ab(k, m), atb(k, m), dB(k, m);
    eigen_dgemm_into(ab.data(), k, m, k, A.data(), k, false, B.data(), k, false,
                     1.0, 0.0);
    eigen_dgemm_into(dB.data(), k, m, m, ab.data(), k, false, dC.data(), m,
                     true, 1.0, 0.0);
    eigen_dgemm_into(atb.data(), k, m, k, A.data(), k, true, B.data(), k, false,
                     1.0, 0.0);
    eigen_dgemm_into(dB.data(), k, m, m, atb.data(), k, false, dC.data(), m,
                     false, 1.0, 1.0);
    accum_rect(dB, ctx.in_adj[1].data, max_n);
  }
}

// 10. OP_BOUNDED_QUAD_FORM_DIAG: in=(M, v, k), idata={max_n} -> C
void bqf_diag_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "quad_form_diag";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim(fn, "k", ctx.in[2], max_n);
  std::fill_n(ctx.out.data, max_n * max_n, 0.0);
  if (k == 0) return;
  const double* M = ctx.in[0].data;
  const double* v = ctx.in[1].data;
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = 0; i < k; ++i)
      ctx.out.data[i + j * max_n] = v[i] * M[i + j * max_n] * v[j];
}

void bqf_diag_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("quad_form_diag", "k", ctx.in[2], max_n);
  if (k == 0) return;
  const double* M = ctx.in[0].data;
  const double* v = ctx.in[1].data;
  const double* dC = ctx.out_adj_vec.data;
  if (ctx.in_adj[0].data) {
    for (int64_t j = 0; j < k; ++j)
      for (int64_t i = 0; i < k; ++i)
        ctx.in_adj[0].data[i + j * max_n] += v[i] * dC[i + j * max_n] * v[j];
  }
  if (ctx.in_adj[1].data) {
    for (int64_t i = 0; i < k; ++i) {
      double acc = 0.0;
      for (int64_t j = 0; j < k; ++j)
        acc += (dC[i + j * max_n] * M[i + j * max_n] +
                dC[j + i * max_n] * M[j + i * max_n]) *
               v[j];
      ctx.in_adj[1].data[i] += acc;
    }
  }
}

// 11. OP_BOUNDED_MATMUL: in=(A, B, r, k, c), idata={max_r, max_k, max_c} -> C
void bmm_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "multiply";
  check_idata(fn, ctx, 3);
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1],
                max_c = ctx.idata[2];
  const int64_t r = checked_dim(fn, "r", ctx.in[2], max_r);
  const int64_t k = checked_dim(fn, "k", ctx.in[3], max_k);
  const int64_t c = checked_dim(fn, "c", ctx.in[4], max_c);
  if (r == 0 || k == 0 || c == 0) {
    std::fill_n(ctx.out.data, max_r * max_c, 0.0);
    return;
  }
  MatD A, B;
  pack_rect(ctx.in[0].data, max_r, r, k, A);
  pack_rect(ctx.in[1].data, max_k, k, c, B);
  MatD C(r, c);
  eigen_dgemm_into(C.data(), r, c, k, A.data(), r, false, B.data(), k, false,
                   1.0, 0.0);
  scatter_rect_zero(C, ctx.out.data, max_r, max_c);
}

void bmm_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1],
                max_c = ctx.idata[2];
  const int64_t r = checked_dim("multiply", "r", ctx.in[2], max_r);
  const int64_t k = checked_dim("multiply", "k", ctx.in[3], max_k);
  const int64_t c = checked_dim("multiply", "c", ctx.in[4], max_c);
  if (r == 0 || k == 0 || c == 0) return;
  MatD A, B, dC;
  pack_rect(ctx.in[0].data, max_r, r, k, A);
  pack_rect(ctx.in[1].data, max_k, k, c, B);
  pack_rect(ctx.out_adj_vec.data, max_r, r, c, dC);
  if (ctx.in_adj[0].data) {
    MatD dA(r, k);
    eigen_dgemm_into(dA.data(), r, k, c, dC.data(), r, false, B.data(), k, true,
                     1.0, 0.0);
    accum_rect(dA, ctx.in_adj[0].data, max_r);
  }
  if (ctx.in_adj[1].data) {
    MatD dB(k, c);
    eigen_dgemm_into(dB.data(), k, c, r, A.data(), r, true, dC.data(), r, false,
                     1.0, 0.0);
    accum_rect(dB, ctx.in_adj[1].data, max_k);
  }
}

}  // namespace bounded_detail
}  // namespace

void register_matrix_bounded_kernels() {
  using namespace bounded_detail;
  register_kernel(OP_BOUNDED_CHOLESKY, Kernel{bchol_fwd, bchol_bwd, nullptr});
  register_kernel(OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW,
                  Kernel{btri_fwd, btri_bwd, nullptr});
  register_kernel(OP_BOUNDED_MDIVIDE_LEFT_SPD,
                  Kernel{bspd_fwd, bspd_bwd, nullptr});
  register_kernel(OP_BOUNDED_INVERSE_SPD,
                  Kernel{binv_spd_fwd, binv_spd_bwd, nullptr});
  register_kernel(OP_BOUNDED_LOG_DET_SPD,
                  Kernel{blogdet_spd_fwd, blogdet_spd_bwd, nullptr});
  register_kernel(OP_BOUNDED_DETERMINANT, Kernel{bdet_fwd, bdet_bwd, nullptr});
  register_kernel(OP_BOUNDED_MULTI_NORMAL_CHOLESKY,
                  Kernel{bmn_chol_fwd, bmn_chol_bwd, nullptr});
  register_kernel(OP_BOUNDED_MULTI_NORMAL, Kernel{bmn_fwd, bmn_bwd, nullptr});
  register_kernel(OP_BOUNDED_QUAD_FORM, Kernel{bqf_fwd, bqf_bwd, nullptr});
  register_kernel(OP_BOUNDED_QUAD_FORM_DIAG,
                  Kernel{bqf_diag_fwd, bqf_diag_bwd, nullptr});
  register_kernel(OP_BOUNDED_MATMUL, Kernel{bmm_fwd, bmm_bwd, nullptr});
}

}  // namespace stanli
