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

bool has_adj(const KernelCtx& ctx, int a) {
  return ctx.in_adj[a].data != nullptr;
}
bool has_adj2(const KernelCtx& ctx) {
  return has_adj(ctx, 0) || has_adj(ctx, 1);
}
void fill_zero(double* dst, int64_t len) { std::fill_n(dst, len, 0.0); }

int64_t req_dim(const char* fn, const KernelCtx& ctx, int ii, int ai,
                const char* name) {
  return checked_dim(fn, name, ctx.in[ai], ctx.idata[ii]);
}

bool prep1_fwd(const char* fn, const KernelCtx& ctx, int64_t& max_n, int64_t& k,
               double empty_val = 0.0, bool mat_out = false) {
  check_idata(fn, ctx, 1);
  max_n = ctx.idata[0];
  k = checked_dim(fn, "k", ctx.in[1], max_n);
  if (k != 0) return true;
  if (mat_out)
    fill_zero(ctx.out.data, max_n * max_n);
  else
    ctx.out.data[0] = empty_val;
  return false;
}

bool prep1_bwd(const char* fn, const KernelCtx& ctx, int64_t& max_n,
               int64_t& k) {
  if (!has_adj(ctx, 0)) return false;
  max_n = ctx.idata[0];
  k = checked_dim(fn, "k", ctx.in[1], max_n);
  return k > 0;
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
  fill_zero(dst, max_r * max_c);
  const int64_t r = src.rows(), c = src.cols();
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src.data() + j * r, r, dst + j * max_r);
}

template <typename MatT>
void accum_rect(const MatT& g, double* dst, int64_t ld) {
  for (int64_t j = 0; j < g.cols(); ++j)
    for (int64_t i = 0; i < g.rows(); ++i) dst[i + j * ld] += g(i, j);
}

template <typename MatT>
void accum_lower(const MatT& g, double* dst, int64_t ld) {
  for (int64_t j = 0; j < g.rows(); ++j)
    for (int64_t i = j; i < g.rows(); ++i) dst[i + j * ld] += g(i, j);
}

template <typename VecT>
void accum_vec(const VecT& g, double* dst) {
  for (int64_t i = 0; i < g.size(); ++i) dst[i] += g[i];
}

MapM dgemm_alloc(ScratchMark& mark, int64_t r, int64_t c, int64_t k,
                 const double* a, int64_t lda, bool ta, const double* b,
                 int64_t ldb, bool tb, double alpha = 1.0) {
  MapM out = alloc_mat(mark, r, c);
  eigen_dgemm_into(out.data(), r, c, k, a, lda, ta, b, ldb, tb, alpha, 0.0);
  return out;
}

MapM symmetrize_half(ScratchMark& mark, const MapM& a) {
  MapM sym = alloc_mat(mark, a.rows(), a.rows());
  sym.noalias() = 0.5 * a + 0.5 * a.transpose();
  return sym;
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

void check_finite_vec(const char* fn, const char* arg,
                      const Eigen::Ref<const VecD>& v) {
  for (int64_t i = 0; i < v.size(); ++i)
    if (!std::isfinite(v[i]))
      stanli::checks::throw_domain_error(fn, arg, v[i],
                                         "is not finite, found ");
}

// 1. OP_BOUNDED_CHOLESKY: in=(M, k), idata={max_n} -> L
void bchol_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "cholesky_decompose";
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 0.0, true)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  (void)factor_spd_inplace(fn, "m", A);
  A.triangularView<Eigen::StrictlyUpper>().setZero();
  scatter_rect_zero(A, ctx.out.data, max_n, max_n);
}

void bchol_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("cholesky_decompose", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM L = pack_lower(mark, ctx.out.data, max_n, k);
  MapM G = pack_lower(mark, ctx.out_adj_vec.data, max_n, k);
  MapM dA = alloc_mat(mark, k, k);
  dA.setZero();
  chol_bwd_lower(L.data(), G.data(), k, dA.data(), mark.arena());
  accum_lower(dA, ctx.in_adj[0].data, max_n);
}

// 2 & 3. OP_BOUNDED_MDIVIDE_LEFT_{TRI_LOW,SPD}
template <bool Spd>
void bsolve_fwd(KernelCtx& ctx) {
  const char* fn = Spd ? "mdivide_left_spd" : "mdivide_left_tri_low";
  check_idata(fn, ctx, 2);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = req_dim(fn, ctx, 0, 2, "k");
  const int64_t m = req_dim(fn, ctx, 1, 3, "m");
  if (k == 0 || (!Spd && m == 0)) {
    fill_zero(ctx.out.data, max_n * max_m);
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = Spd ? pack_rect(mark, ctx.in[0].data, max_n, k, k)
               : pack_lower(mark, ctx.in[0].data, max_n, k);
  if constexpr (Spd) {
    const Eigen::LLT<Eigen::Ref<MatD>> llt = factor_spd_inplace(fn, "A", A);
    if (m == 0) {
      fill_zero(ctx.out.data, max_n * max_m);
      return;
    }
    MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
    llt.solveInPlace(B);
    scatter_rect_zero(B, ctx.out.data, max_n, max_m);
  } else {
    MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
    A.triangularView<Eigen::Lower>().solveInPlace(B);
    scatter_rect_zero(B, ctx.out.data, max_n, max_m);
  }
}

template <bool Spd>
void bsolve_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const char* fn = Spd ? "mdivide_left_spd" : "mdivide_left_tri_low";
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = req_dim(fn, ctx, 0, 2, "k");
  const int64_t m = req_dim(fn, ctx, 1, 3, "m");
  if (k == 0 || m == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = Spd ? pack_rect(mark, ctx.in[0].data, max_n, k, k)
               : pack_lower(mark, ctx.in[0].data, max_n, k);
  MapM X = pack_rect(mark, ctx.out.data, max_n, k, m);
  MapM dB = pack_rect(mark, ctx.out_adj_vec.data, max_n, k, m);
  if constexpr (Spd)
    Eigen::LLT<Eigen::Ref<MatD>>(A).solveInPlace(dB);
  else
    A.triangularView<Eigen::Lower>().transpose().solveInPlace(dB);
  if (has_adj(ctx, 1)) accum_rect(dB, ctx.in_adj[1].data, max_n);
  if (has_adj(ctx, 0)) {
    MapM dA = dgemm_alloc(mark, k, k, m, dB.data(), k, false, X.data(), k, true,
                          -1.0);
    if constexpr (Spd)
      accum_rect(dA, ctx.in_adj[0].data, max_n);
    else
      accum_lower(dA, ctx.in_adj[0].data, max_n);
  }
}

// 4. OP_BOUNDED_INVERSE_SPD: in=(A, k), idata={max_n} -> Inv
void binv_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "inverse_spd";
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 0.0, true)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  stanli::checks::check_symmetric(fn, "m", A);
  stanli::checks::check_not_nan(fn, "m", A);
  // Symmetrize before factoring so forward matches inverse_spd and
  // binv_spd_bwd when off-diagonal entries differ within check_symmetric tol.
  MapM sym = symmetrize_half(mark, A);
  Eigen::LLT<Eigen::Ref<MatD>> llt(sym);
  if (llt.info() != Eigen::Success || !(sym.diagonal().array() > 0.0).all())
    stanli::checks::throw_domain_error(fn, "Matrix",
                                       " is not positive definite", "m");
  MapM Inv = alloc_id(mark, k);
  llt.solveInPlace(Inv);
  scatter_rect_zero(Inv, ctx.out.data, max_n, max_n);
}

void binv_spd_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("inverse_spd", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM Inv = pack_rect(mark, ctx.out.data, max_n, k, k);
  MapM dInv = pack_rect(mark, ctx.out_adj_vec.data, max_n, k, k);
  MapM tmp =
      dgemm_alloc(mark, k, k, k, Inv.data(), k, true, dInv.data(), k, false);
  MapM adj_m = dgemm_alloc(mark, k, k, k, tmp.data(), k, false, Inv.data(), k,
                           true, -1.0);
  accum_rect(symmetrize_half(mark, adj_m), ctx.in_adj[0].data, max_n);
}

// 5. OP_BOUNDED_LOG_DET_SPD: in=(A, k), idata={max_n} -> scalar
void blogdet_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "log_determinant_spd";
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 0.0)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  stanli::checks::check_symmetric("log_determinant", "M", A);
  const Eigen::LDLT<Eigen::Ref<MatD>> ldlt(A);
  constexpr double y = 0;
  if (ldlt.info() != Eigen::Success)
    stanli::checks::throw_domain_error(fn, "matrix argument", y,
                                       "failed LDLT factorization");
  if (ldlt.isNegative() || (ldlt.vectorD().array() <= 1e-16).any())
    stanli::checks::throw_domain_error(fn, "matrix argument", y,
                                       "matrix is negative definite");
  ctx.out.data[0] = ldlt.vectorD().array().log().sum();
}

void blogdet_spd_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("log_determinant_spd", ctx, max_n, k)) return;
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
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 1.0)) return;
  ScratchMark mark(ctx_scratch(ctx));
  ctx.out.data[0] =
      pack_rect(mark, ctx.in[0].data, max_n, k, k).partialPivLu().determinant();
}

void bdet_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("determinant", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM dA = alloc_mat(mark, k, k);
  dA.noalias() =
      ctx.out_adj * ctx.out.data[0] * A.partialPivLu().inverse().transpose();
  accum_rect(dA, ctx.in_adj[0].data, max_n);
}

// 7 & 8. OP_BOUNDED_MULTI_NORMAL{,_CHOLESKY}
template <bool Chol>
void bmn_fwd_impl(KernelCtx& ctx) {
  const char* fn = Chol ? "multi_normal_cholesky_lpdf" : "multi_normal_lpdf";
  check_idata(fn, ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = req_dim(fn, ctx, 0, 3, "k");
  if constexpr (Chol) {
    if (k == 0) {
      ctx.out.data[0] = 0.0;
      return;
    }
  } else {
    stanli::checks::check_positive(fn, "Covariance matrix rows", k);
  }
  const DensityMode mode = DensityMode::of(ctx.variant);
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM M = Chol ? pack_lower(mark, ctx.in[2].data, max_n, k)
                : pack_rect(mark, ctx.in[2].data, max_n, k, k);
  stanli::checks::check_not_nan(fn, "y", y);
  check_finite_vec(fn, "mu", mu);
  const double base_lp =
      mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  const bool skip = mode.propto && (mode.active & 0x7u) == 0u;
  double lp = base_lp;
  if constexpr (Chol) {
    if (!skip) {
      if (!mode.propto || mode.is_active(2))
        lp -= M.diagonal().array().log().sum();
      y -= mu;
      M.triangularView<Eigen::Lower>().solveInPlace(y);
      lp -= 0.5 * y.dot(y);
    }
  } else {
    const Eigen::LLT<Eigen::Ref<MatD>> llt = factor_spd_inplace(fn, "Sigma", M);
    if (!skip) {
      if (!mode.propto || mode.is_active(2))
        lp -= M.diagonal().array().log().sum();
      y -= mu;
      MapV half = pack_vec(mark, y.data(), k);
      llt.solveInPlace(half);
      lp -= 0.5 * y.dot(half);
    }
  }
  ctx.out.data[0] = lp;
}

template <bool Chol>
void bmn_bwd_impl(KernelCtx& ctx) {
  if (!has_adj2(ctx) && !has_adj(ctx, 2)) return;
  const char* fn = Chol ? "multi_normal_cholesky_lpdf" : "multi_normal_lpdf";
  const int64_t max_n = ctx.idata[0];
  const int64_t k = req_dim(fn, ctx, 0, 3, "k");
  if (k == 0) return;
  const DensityMode mode = DensityMode::of(ctx.variant);
  ScratchMark mark(ctx_scratch(ctx));
  MapV y = pack_vec(mark, ctx.in[0].data, k);
  MapV mu = pack_vec(mark, ctx.in[1].data, k);
  MapM M = Chol ? pack_lower(mark, ctx.in[2].data, max_n, k)
                : pack_rect(mark, ctx.in[2].data, max_n, k, k);
  y -= mu;
  const double w = ctx.out_adj;
  auto emit_vec = [&](const MapV& half) {
    if (has_adj(ctx, 0) && mode.is_active(0))
      accum_vec(-w * half, ctx.in_adj[0].data);
    if (has_adj(ctx, 1) && mode.is_active(1))
      accum_vec(w * half, ctx.in_adj[1].data);
  };
  if constexpr (Chol) {
    M.triangularView<Eigen::Lower>().solveInPlace(y);
    MapV half = pack_vec(mark, y.data(), k);
    M.triangularView<Eigen::Lower>().transpose().solveInPlace(half);
    emit_vec(half);
    if (has_adj(ctx, 2) && mode.is_active(2)) {
      MapM dL = alloc_mat(mark, k, k);
      dL.noalias() = half * y.transpose();
      for (int64_t i = 0; i < k; ++i) dL(i, i) -= 1.0 / M(i, i);
      accum_lower(w * dL, ctx.in_adj[2].data, max_n);
    }
  } else {
    Eigen::LLT<Eigen::Ref<MatD>> llt(M);
    llt.solveInPlace(y);
    emit_vec(y);
    if (has_adj(ctx, 2) && mode.is_active(2)) {
      MapM Inv = alloc_id(mark, k);
      llt.solveInPlace(Inv);
      MapM dS = alloc_mat(mark, k, k);
      dS.noalias() = 0.5 * (y * y.transpose() - Inv);
      accum_rect(w * dS, ctx.in_adj[2].data, max_n);
    }
  }
}

// 9. OP_BOUNDED_QUAD_FORM: in=(A, B, k, m), idata={max_n, max_m} -> C
void bqf_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "quad_form";
  check_idata(fn, ctx, 2);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = req_dim(fn, ctx, 0, 2, "k");
  const int64_t m = req_dim(fn, ctx, 1, 3, "m");
  if (k == 0 || m == 0) {
    fill_zero(ctx.out.data, max_m * max_m);
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  MapM tmp = dgemm_alloc(mark, m, k, k, B.data(), k, true, A.data(), k, false);
  scatter_rect_zero(
      dgemm_alloc(mark, m, m, k, tmp.data(), m, false, B.data(), k, false),
      ctx.out.data, max_m, max_m);
}

void bqf_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  const int64_t k = req_dim("quad_form", ctx, 0, 2, "k");
  const int64_t m = req_dim("quad_form", ctx, 1, 3, "m");
  if (k == 0 || m == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_n, k, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_n, k, m);
  MapM dC = pack_rect(mark, ctx.out_adj_vec.data, max_m, m, m);
  if (has_adj(ctx, 0)) {
    MapM bd =
        dgemm_alloc(mark, k, m, m, B.data(), k, false, dC.data(), m, false);
    accum_rect(
        dgemm_alloc(mark, k, k, m, bd.data(), k, false, B.data(), k, true),
        ctx.in_adj[0].data, max_n);
  }
  if (has_adj(ctx, 1)) {
    MapM ab =
        dgemm_alloc(mark, k, m, k, A.data(), k, false, B.data(), k, false);
    MapM dB =
        dgemm_alloc(mark, k, m, m, ab.data(), k, false, dC.data(), m, true);
    MapM atb =
        dgemm_alloc(mark, k, m, k, A.data(), k, true, B.data(), k, false);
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
  const int64_t k = req_dim(fn, ctx, 0, 2, "k");
  fill_zero(ctx.out.data, max_n * max_n);
  if (k == 0) return;
  const double* M = ctx.in[0].data;
  const double* v = ctx.in[1].data;
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = 0; i < k; ++i)
      ctx.out.data[i + j * max_n] = v[i] * M[i + j * max_n] * v[j];
}

void bqf_diag_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const int64_t max_n = ctx.idata[0];
  const int64_t k = req_dim("quad_form_diag", ctx, 0, 2, "k");
  if (k == 0) return;
  const double* M = ctx.in[0].data;
  const double* v = ctx.in[1].data;
  const double* dC = ctx.out_adj_vec.data;
  if (has_adj(ctx, 0))
    for (int64_t j = 0; j < k; ++j)
      for (int64_t i = 0; i < k; ++i)
        ctx.in_adj[0].data[i + j * max_n] += v[i] * dC[i + j * max_n] * v[j];
  if (has_adj(ctx, 1))
    for (int64_t i = 0; i < k; ++i) {
      double acc = 0.0;
      for (int64_t j = 0; j < k; ++j)
        acc += (dC[i + j * max_n] * M[i + j * max_n] +
                dC[j + i * max_n] * M[j + i * max_n]) *
               v[j];
      ctx.in_adj[1].data[i] += acc;
    }
}

// 11. OP_BOUNDED_MATMUL: in=(A, B, r, k, c), idata={max_r, max_k, max_c} -> C
void bmm_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "multiply";
  check_idata(fn, ctx, 3);
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1],
                max_c = ctx.idata[2];
  const int64_t r = req_dim(fn, ctx, 0, 2, "r");
  const int64_t k = req_dim(fn, ctx, 1, 3, "k");
  const int64_t c = req_dim(fn, ctx, 2, 4, "c");
  if (r == 0 || k == 0 || c == 0) {
    fill_zero(ctx.out.data, max_r * max_c);
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_r, r, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_k, k, c);
  scatter_rect_zero(
      dgemm_alloc(mark, r, c, k, A.data(), r, false, B.data(), k, false),
      ctx.out.data, max_r, max_c);
}

void bmm_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1],
                max_c = ctx.idata[2];
  const int64_t r = req_dim("multiply", ctx, 0, 2, "r");
  const int64_t k = req_dim("multiply", ctx, 1, 3, "k");
  const int64_t c = req_dim("multiply", ctx, 2, 4, "c");
  if (r == 0 || k == 0 || c == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = pack_rect(mark, ctx.in[0].data, max_r, r, k);
  MapM B = pack_rect(mark, ctx.in[1].data, max_k, k, c);
  MapM dC = pack_rect(mark, ctx.out_adj_vec.data, max_r, r, c);
  if (has_adj(ctx, 0))
    accum_rect(
        dgemm_alloc(mark, r, k, c, dC.data(), r, false, B.data(), k, true),
        ctx.in_adj[0].data, max_r);
  if (has_adj(ctx, 1))
    accum_rect(
        dgemm_alloc(mark, k, c, r, A.data(), r, true, dC.data(), r, false),
        ctx.in_adj[1].data, max_k);
}

}  // namespace bounded_detail
}  // namespace

void register_matrix_bounded_kernels() {
  using namespace bounded_detail;
  register_kernel(OP_BOUNDED_CHOLESKY, Kernel{bchol_fwd, bchol_bwd, nullptr});
  register_kernel(OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW,
                  Kernel{bsolve_fwd<false>, bsolve_bwd<false>, nullptr});
  register_kernel(OP_BOUNDED_MDIVIDE_LEFT_SPD,
                  Kernel{bsolve_fwd<true>, bsolve_bwd<true>, nullptr});
  register_kernel(OP_BOUNDED_INVERSE_SPD,
                  Kernel{binv_spd_fwd, binv_spd_bwd, nullptr});
  register_kernel(OP_BOUNDED_LOG_DET_SPD,
                  Kernel{blogdet_spd_fwd, blogdet_spd_bwd, nullptr});
  register_kernel(OP_BOUNDED_DETERMINANT, Kernel{bdet_fwd, bdet_bwd, nullptr});
  register_kernel(OP_BOUNDED_MULTI_NORMAL_CHOLESKY,
                  Kernel{bmn_fwd_impl<true>, bmn_bwd_impl<true>, nullptr});
  register_kernel(OP_BOUNDED_MULTI_NORMAL,
                  Kernel{bmn_fwd_impl<false>, bmn_bwd_impl<false>, nullptr});
  register_kernel(OP_BOUNDED_QUAD_FORM, Kernel{bqf_fwd, bqf_bwd, nullptr});
  register_kernel(OP_BOUNDED_QUAD_FORM_DIAG,
                  Kernel{bqf_diag_fwd, bqf_diag_bwd, nullptr});
  register_kernel(OP_BOUNDED_MATMUL, Kernel{bmm_fwd, bmm_bwd, nullptr});
}

}  // namespace stanli
