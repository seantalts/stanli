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

using MapV = Eigen::Map<VecD>;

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

MapM alloc_mat(ScratchMark& mark, int64_t r, int64_t c) {
  return MapM(mark.alloc<double>(static_cast<size_t>(r * c)), r, c);
}

MapM alloc_id(ScratchMark& mark, int64_t k) {
  MapM id = alloc_mat(mark, k, k);
  id.setIdentity();
  return id;
}

MapM pack_rect(ScratchMark& mark, const double* src, int64_t ld, int64_t r,
               int64_t c) {
  MapM dst = alloc_mat(mark, r, c);
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src + j * ld, r, dst.data() + j * r);
  return dst;
}

MapM pack_lower(ScratchMark& mark, const double* src, int64_t ld, int64_t k) {
  MapM dst = alloc_mat(mark, k, k);
  dst.setZero();
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = j; i < k; ++i) dst(i, j) = src[i + j * ld];
  return dst;
}

MapV pack_vec(ScratchMark& mark, const double* src, int64_t k) {
  MapV dst(mark.alloc<double>(static_cast<size_t>(k)), k);
  std::copy_n(src, k, dst.data());
  return dst;
}

template <typename MatT>
void scatter_rect_zero(const MatT& src, double* dst, int64_t max_r,
                       int64_t max_c) {
  std::fill_n(dst, max_r * max_c, 0.0);
  const int64_t r = src.rows(), c = src.cols();
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src.data() + j * r, r, dst + j * max_r);
}

template <typename MatT>
void accum_rect(const MatT& grad, double* dst, int64_t ld) {
  const int64_t r = grad.rows(), c = grad.cols();
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i) dst[i + j * ld] += grad(i, j);
}

template <typename MatT>
void accum_lower(const MatT& grad, double* dst, int64_t ld) {
  const int64_t k = grad.rows();
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = j; i < k; ++i) dst[i + j * ld] += grad(i, j);
}

template <typename VecT>
void accum_vec(const VecT& grad, double* dst) {
  const int64_t k = grad.size();
  for (int64_t i = 0; i < k; ++i) dst[i] += grad[i];
}

void check_finite_vec(const char* fn, const char* arg,
                      const Eigen::Ref<const VecD>& v) {
  for (int64_t i = 0; i < v.size(); ++i)
    if (!std::isfinite(v[i]))
      stanli::checks::throw_domain_error(fn, arg, v[i],
                                         "is not finite, found ");
}

Eigen::LLT<Eigen::Ref<MatD>> factor_spd_inplace(const char* fn, const char* arg,
                                                MapM& A) {
  stanli::checks::check_symmetric(fn, arg, A);
  stanli::checks::check_not_nan(fn, arg, A);
  Eigen::LLT<Eigen::Ref<MatD>> llt(A);
  if (llt.info() != Eigen::Success || !(A.diagonal().array() > 0.0).all())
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  (void)factor_spd_inplace(fn, "m", A);
  A.triangularView<Eigen::StrictlyUpper>().setZero();
  scatter_rect_zero(A, ctx.out.data, max_n, max_n);
}

void bchol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("cholesky_decompose", "k", ctx.in[1], max_n);
  if (k == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM L = pack_lower(mark, ctx.out.data, max_n, k);
  MapM G = pack_lower(mark, ctx.out_adj_vec.data, max_n, k);
  MapM dA = alloc_mat(mark, k, k);
  dA.setZero();
  chol_bwd_lower(L.data(), G.data(), k, dA.data(), mark.arena());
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM L = pack_lower(mark, ctx.in[0].data, max_n, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  L.triangularView<Eigen::Lower>().solveInPlace(B);
  scatter_rect_zero(B, ctx.out.data, max_n, max_m);
}

void btri_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim("mdivide_left_tri_low", "k", ctx.in[2], max_n);
  const int64_t m = checked_dim("mdivide_left_tri_low", "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM L = pack_lower(mark, ctx.in[0].data, max_n, k);
  MapM X = pack_rect(mark, ctx.out.data, max_n, k, m);
  MapM dB = pack_rect(mark, ctx.out_adj_vec.data, max_n, k, m);
  L.triangularView<Eigen::Lower>().transpose().solveInPlace(dB);
  if (ctx.in_adj[1].data) accum_rect(dB, ctx.in_adj[1].data, max_n);
  if (ctx.in_adj[0].data) {
    MapM dL = alloc_mat(mark, k, k);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  const Eigen::LLT<Eigen::Ref<MatD>> llt = factor_spd_inplace(fn, "A", A);
  if (m == 0) {
    std::fill_n(ctx.out.data, max_n * max_m, 0.0);
    return;
  }
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  llt.solveInPlace(B);
  scatter_rect_zero(B, ctx.out.data, max_n, max_m);
}

void bspd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = checked_dim("mdivide_left_spd", "k", ctx.in[2], max_n);
  const int64_t m = checked_dim("mdivide_left_spd", "m", ctx.in[3], max_m);
  if (k == 0 || m == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM X = pack_rect(mark, ctx.out.data, max_n, k, m);
  MapM dB = pack_rect(mark, ctx.out_adj_vec.data, max_n, k, m);
  Eigen::LLT<Eigen::Ref<MatD>> llt(A);
  llt.solveInPlace(dB);
  if (ctx.in_adj[1].data) accum_rect(dB, ctx.in_adj[1].data, max_n);
  if (ctx.in_adj[0].data) {
    MapM dA = alloc_mat(mark, k, k);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  stanli::checks::check_symmetric(fn, "m", A);
  stanli::checks::check_not_nan(fn, "m", A);
  // Symmetrize before factoring so forward matches inverse_spd and
  // binv_spd_bwd when off-diagonal entries differ within check_symmetric tol.
  MapM sym = alloc_mat(mark, k, k);
  sym.noalias() = 0.5 * A + 0.5 * A.transpose();
  Eigen::LLT<Eigen::Ref<MatD>> llt(sym);
  if (llt.info() != Eigen::Success || !(sym.diagonal().array() > 0.0).all())
    stanli::checks::throw_domain_error(fn, "Matrix",
                                       " is not positive definite", "m");
  MapM Inv = alloc_id(mark, k);
  llt.solveInPlace(Inv);
  scatter_rect_zero(Inv, ctx.out.data, max_n, max_n);
}

void binv_spd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("inverse_spd", "k", ctx.in[1], max_n);
  if (k == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM Inv = pack_rect(mark, ctx.out.data, max_n, k, k);
  MapM dInv = pack_rect(mark, ctx.out_adj_vec.data, max_n, k, k);
  MapM tmp = alloc_mat(mark, k, k);
  MapM adj_m = alloc_mat(mark, k, k);
  eigen_dgemm_into(tmp.data(), k, k, k, Inv.data(), k, true, dInv.data(), k,
                   false, 1.0, 0.0);
  eigen_dgemm_into(adj_m.data(), k, k, k, tmp.data(), k, false, Inv.data(), k,
                   true, -1.0, 0.0);
  // Halve before adding to avoid overflow near double max.
  MapM sym = alloc_mat(mark, k, k);
  sym.noalias() = 0.5 * adj_m + 0.5 * adj_m.transpose();
  accum_rect(sym, ctx.in_adj[0].data, max_n);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  stanli::checks::check_symmetric("log_determinant", "M", A);
  const Eigen::LDLT<Eigen::Ref<MatD>> ldlt(A);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  Eigen::LDLT<Eigen::Ref<MatD>> ldlt(A);
  MapM Inv = alloc_id(mark, k);
  ldlt.solveInPlace(Inv);
  MapM grad = alloc_mat(mark, k, k);
  grad.noalias() = ctx.out_adj * Inv.transpose();
  accum_rect(grad, ctx.in_adj[0].data, max_n);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  ctx.out.data[0] = A.partialPivLu().determinant();
}

void bdet_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("determinant", "k", ctx.in[1], max_n);
  if (k == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  const double det = ctx.out.data[0];
  const auto lu = A.partialPivLu();
  MapM dA = alloc_mat(mark, k, k);
  dA.noalias() = ctx.out_adj * det * lu.inverse().transpose();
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
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM L = pack_lower(mark, ctx.in[2].data, max_n, k);
  stanli::checks::check_not_nan(fn, "y", y);
  check_finite_vec(fn, "mu", mu);
  double lp = mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  if (mode.propto && (mode.active & 0x7u) == 0u) {
    ctx.out.data[0] = lp;
    return;
  }
  if (!mode.propto || mode.is_active(2)) lp -= L.diagonal().array().log().sum();
  y -= mu;
  L.triangularView<Eigen::Lower>().solveInPlace(y);
  lp -= 0.5 * y.dot(y);
  ctx.out.data[0] = lp;
}

void bmn_chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data && !ctx.in_adj[2].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k =
      checked_dim("multi_normal_cholesky_lpdf", "k", ctx.in[3], max_n);
  if (k == 0) return;
  const DensityMode mode = DensityMode::of(ctx.variant);
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM L = pack_lower(mark, ctx.in[2].data, max_n, k);
  y -= mu;
  L.triangularView<Eigen::Lower>().solveInPlace(y);
  MapV half(mark.alloc<double>(static_cast<size_t>(k)), k);
  half = y;
  L.triangularView<Eigen::Lower>().transpose().solveInPlace(half);
  const double w = ctx.out_adj;
  if (ctx.in_adj[0].data && mode.is_active(0))
    accum_vec(-w * half, ctx.in_adj[0].data);
  if (ctx.in_adj[1].data && mode.is_active(1))
    accum_vec(w * half, ctx.in_adj[1].data);
  if (ctx.in_adj[2].data && mode.is_active(2)) {
    MapM dL = alloc_mat(mark, k, k);
    dL.noalias() = half * y.transpose();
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
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM Sigma = pack_rect(mark, ctx.in[2].data, max_n, k, k);
  stanli::checks::check_not_nan(fn, "y", y);
  check_finite_vec(fn, "mu", mu);
  const Eigen::LLT<Eigen::Ref<MatD>> llt =
      factor_spd_inplace(fn, "Sigma", Sigma);
  double lp = mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  if (mode.propto && (mode.active & 0x7u) == 0u) {
    ctx.out.data[0] = lp;
    return;
  }
  if (!mode.propto || mode.is_active(2))
    lp -= Sigma.diagonal().array().log().sum();
  y -= mu;
  MapV half(mark.alloc<double>(static_cast<size_t>(k)), k);
  half = y;
  llt.solveInPlace(half);
  lp -= 0.5 * y.dot(half);
  ctx.out.data[0] = lp;
}

void bmn_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data && !ctx.in_adj[2].data) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = checked_dim("multi_normal_lpdf", "k", ctx.in[3], max_n);
  if (k == 0) return;
  const DensityMode mode = DensityMode::of(ctx.variant);
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM Sigma = pack_rect(mark, ctx.in[2].data, max_n, k, k);
  Eigen::LLT<Eigen::Ref<MatD>> llt(Sigma);
  y -= mu;
  llt.solveInPlace(y);
  const double w = ctx.out_adj;
  if (ctx.in_adj[0].data && mode.is_active(0))
    accum_vec(-w * y, ctx.in_adj[0].data);
  if (ctx.in_adj[1].data && mode.is_active(1))
    accum_vec(w * y, ctx.in_adj[1].data);
  if (ctx.in_adj[2].data && mode.is_active(2)) {
    MapM Inv = alloc_id(mark, k);
    llt.solveInPlace(Inv);
    MapM dS = alloc_mat(mark, k, k);
    dS.noalias() = 0.5 * (y * y.transpose() - Inv);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  MapM tmp = alloc_mat(mark, m, k);
  MapM C = alloc_mat(mark, m, m);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  MapM dC = pack_rect(mark, ctx.out_adj_vec.data, max_m, m, m);
  if (ctx.in_adj[0].data) {
    MapM bd = alloc_mat(mark, k, m);
    MapM dA = alloc_mat(mark, k, k);
    eigen_dgemm_into(bd.data(), k, m, m, B.data(), k, false, dC.data(), m,
                     false, 1.0, 0.0);
    eigen_dgemm_into(dA.data(), k, k, m, bd.data(), k, false, B.data(), k, true,
                     1.0, 0.0);
    accum_rect(dA, ctx.in_adj[0].data, max_n);
  }
  if (ctx.in_adj[1].data) {
    MapM ab = alloc_mat(mark, k, m);
    MapM atb = alloc_mat(mark, k, m);
    MapM dB = alloc_mat(mark, k, m);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_r, r, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_k, k, c);
  MapM C = alloc_mat(mark, r, c);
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
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_r, r, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_k, k, c);
  MapM dC = pack_rect(mark, ctx.out_adj_vec.data, max_r, r, c);
  if (ctx.in_adj[0].data) {
    MapM dA = alloc_mat(mark, r, k);
    eigen_dgemm_into(dA.data(), r, k, c, dC.data(), r, false, B.data(), k, true,
                     1.0, 0.0);
    accum_rect(dA, ctx.in_adj[0].data, max_r);
  }
  if (ctx.in_adj[1].data) {
    MapM dB = alloc_mat(mark, k, c);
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
