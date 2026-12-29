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

#include <stanli/jit_small_linalg.hpp>
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/constants.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <array>
#include <cmath>
#include <stdexcept>

namespace stanli {
namespace {
namespace bounded_detail {

using SMap = Eigen::Map<MatD, 0, Eigen::OuterStride<>>;
using CSMap = Eigen::Map<const MatD, 0, Eigen::OuterStride<>>;
using Stride = Eigen::OuterStride<>;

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

void zero_pad_rect(double* dst, int64_t max_r, int64_t max_c, int64_t r,
                   int64_t c) {
  if (r < max_r)
    for (int64_t j = 0; j < c; ++j)
      std::fill_n(dst + j * max_r + r, max_r - r, 0.0);
  if (c < max_c) std::fill_n(dst + c * max_r, (max_c - c) * max_r, 0.0);
}

void copy_rect(double* dst, int64_t ld_dst, const double* src, int64_t ld_src,
               int64_t r, int64_t c) {
  if (dst == src && ld_dst == ld_src) return;
  for (int64_t j = 0; j < c; ++j)
    std::copy_n(src + j * ld_src, r, dst + j * ld_dst);
}

MapM alloc_mat(ScratchMark& mark, int64_t r, int64_t c) {
  return MapM(mark.alloc<double>(static_cast<size_t>(r * c)), r, c);
}

MapM alloc_rect(ScratchMark& mark, const double* src, int64_t ld, int64_t r,
                int64_t c) {
  MapM dst = alloc_mat(mark, r, c);
  copy_rect(dst.data(), r, src, ld, r, c);
  return dst;
}

MapM alloc_lower(ScratchMark& mark, const double* src, int64_t ld, int64_t k) {
  MapM dst = alloc_mat(mark, k, k);
  dst.setZero();
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = j; i < k; ++i) dst(i, j) = src[i + j * ld];
  return dst;
}

template <bool Lower = false, typename MatT>
void accum_sub(double* dst, int64_t ld, const MatT& g) {
  if constexpr (Lower) {
    SMap(dst, g.rows(), g.rows(), Stride(ld)).triangularView<Eigen::Lower>() +=
        g;
  } else {
    SMap(dst, g.rows(), g.cols(), Stride(ld)).noalias() += g;
  }
}

int64_t req_dim(const char* fn, const KernelCtx& ctx, int ii, int ai,
                const char* name) {
  return checked_dim(fn, name, ctx.in[ai], ctx.idata[ii]);
}

template <size_t N>
std::array<int64_t, N> req_dims(const char* fn, const KernelCtx& ctx,
                                const char* const (&names)[N],
                                bool check = false) {
  if (check) check_idata(fn, ctx, static_cast<int64_t>(N));
  std::array<int64_t, N> d{};
  for (size_t i = 0; i < N; ++i)
    d[i] = req_dim(fn, ctx, static_cast<int>(i), static_cast<int>(2 + i),
                   names[i]);
  return d;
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

void gemm_s(bool ta, bool tb, int64_t m, int64_t n, int64_t k, double alpha,
            const double* a, int64_t lda, const double* b, int64_t ldb,
            double beta, double* c, int64_t ldc) {
  if (dense_blas::use_gemm(m, n, k) &&
      dense_blas::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc))
    return;
  const CSMap A(a, ta ? k : m, ta ? m : k, Stride(lda));
  const CSMap B(b, tb ? n : k, tb ? k : n, Stride(ldb));
  SMap C(c, m, n, Stride(ldc));
  auto apply = [&](const auto& prod) {
    if (beta == 0.0) {
      if (alpha == 1.0)
        C.noalias() = prod;
      else
        C.noalias() = alpha * prod;
    } else if (beta == 1.0 && alpha == 1.0) {
      C.noalias() += prod;
    } else {
      C.noalias() = beta * C + alpha * prod;
    }
  };
  if (!ta && !tb)
    apply(A * B);
  else if (ta && !tb)
    apply(A.transpose() * B);
  else if (!ta && tb)
    apply(A * B.transpose());
  else
    apply(A.transpose() * B.transpose());
}

template <typename MatA, typename MatL>
Eigen::LLT<Eigen::Ref<MatD, 0, Stride>> factor_spd(const char* fn,
                                                   const char* arg,
                                                   const MatA& A, MatL& out,
                                                   bool sym = false) {
  stanli::checks::check_symmetric(fn, arg, A);
  stanli::checks::check_not_nan(fn, arg, A);
  if (sym)
    out.noalias() = 0.5 * A + 0.5 * A.transpose();
  else if (out.data() != A.data())
    out.noalias() = A;
  Eigen::LLT<Eigen::Ref<MatD, 0, Stride>> llt(out);
  if (llt.info() != Eigen::Success || !(out.diagonal().array() > 0.0).all())
    stanli::checks::throw_domain_error(fn, "Matrix",
                                       " is not positive definite", arg);
  return llt;
}

void check_finite_vec(const char* fn, const char* arg, const CMapV& v) {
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
  const CSMap A(ctx.in[0].data, k, k, Stride(max_n));
  SMap L(ctx.out.data, k, k, Stride(max_n));
  (void)factor_spd(fn, "m", A, L);
  L.triangularView<Eigen::StrictlyUpper>().setZero();
  zero_pad_rect(ctx.out.data, max_n, max_n, k, k);
}

void bchol_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("cholesky_decompose", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM L = alloc_lower(mark, ctx.out.data, max_n, k);
  MapM G = alloc_lower(mark, ctx.out_adj_vec.data, max_n, k);
  MapM dA = alloc_mat(mark, k, k);
  dA.setZero();
  chol_bwd_lower(L.data(), G.data(), k, dA.data(), mark.arena());
  accum_sub<true>(ctx.in_adj[0].data, max_n, dA);
}

// 2 & 3. OP_BOUNDED_MDIVIDE_LEFT_{TRI_LOW,SPD}
template <bool Spd>
void bsolve_fwd(KernelCtx& ctx) {
  const char* fn = Spd ? "mdivide_left_spd" : "mdivide_left_tri_low";
  const auto [k, m] = req_dims<2>(fn, ctx, {"k", "m"}, true);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  if (k == 0 || (!Spd && m == 0)) {
    fill_zero(ctx.out.data, max_n * max_m);
    return;
  }
  if constexpr (Spd) {
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
    if (m > 0 && k <= 4 &&
        jit_small_linalg::spd_solve_left_fwd(
            k, m, ctx.in[0].data, max_n, ctx.in[1].data, max_n, ctx.out.data,
            max_n, checks::kConstraintTolerance) == 0) {
      zero_pad_rect(ctx.out.data, max_n, max_m, k, m);
      return;
    }
#endif
    ScratchMark mark(ctx_scratch(ctx));
    MapM L = alloc_mat(mark, k, k);
    const auto llt =
        factor_spd(fn, "A", CSMap(ctx.in[0].data, k, k, Stride(max_n)), L);
    if (m == 0) {
      fill_zero(ctx.out.data, max_n * max_m);
      return;
    }
    copy_rect(ctx.out.data, max_n, ctx.in[1].data, max_n, k, m);
    SMap X(ctx.out.data, k, m, Stride(max_n));
    llt.solveInPlace(X);
    zero_pad_rect(ctx.out.data, max_n, max_m, k, m);
    return;
  }
  const double* A_ptr = ctx.in[0].data;
  ScratchMark mark(ctx.out.data == A_ptr ? ctx_scratch(ctx) : nullptr);
  if (ctx.out.data == A_ptr) A_ptr = alloc_lower(mark, A_ptr, max_n, k).data();
  const int64_t lda = (ctx.out.data == ctx.in[0].data) ? k : max_n;
  copy_rect(ctx.out.data, max_n, ctx.in[1].data, max_n, k, m);
  dense_blas::trsm_or_portable(true, true, false, false, k, m, 1.0, A_ptr, lda,
                               ctx.out.data, max_n);
  zero_pad_rect(ctx.out.data, max_n, max_m, k, m);
}

template <bool Spd>
void bsolve_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const char* fn = Spd ? "mdivide_left_spd" : "mdivide_left_tri_low";
  const auto [k, m] = req_dims<2>(fn, ctx, {"k", "m"});
  const int64_t max_n = ctx.idata[0];
  if (k == 0 || m == 0) return;
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  if constexpr (Spd) {
    if (k <= 4 &&
        jit_small_linalg::spd_solve_left_bwd(
            k, m, ctx.in[0].data, max_n, ctx.out.data, max_n,
            ctx.out_adj_vec.data, max_n, has_adj(ctx, 0), has_adj(ctx, 1),
            ctx.in_adj[0].data, max_n, ctx.in_adj[1].data, max_n) == 0)
      return;
  }
#endif
  ScratchMark mark(ctx_scratch(ctx));
  MapM dB = alloc_rect(mark, ctx.out_adj_vec.data, max_n, k, m);
  if constexpr (Spd) {
    MapM A = alloc_rect(mark, ctx.in[0].data, max_n, k, k);
    Eigen::LLT<Eigen::Ref<MatD>>(A).solveInPlace(dB);
  } else {
    dense_blas::trsm_or_portable(true, true, true, false, k, m, 1.0,
                                 ctx.in[0].data, max_n, dB.data(), k);
  }
  if (has_adj(ctx, 1)) accum_sub(ctx.in_adj[1].data, max_n, dB);
  if (has_adj(ctx, 0)) {
    MapM dA = alloc_mat(mark, k, k);
    gemm_s(false, true, k, k, m, -1.0, dB.data(), k, ctx.out.data, max_n, 0.0,
           dA.data(), k);
    accum_sub<!Spd>(ctx.in_adj[0].data, max_n, dA);
  }
}

// 4. OP_BOUNDED_INVERSE_SPD: in=(A, k), idata={max_n} -> Inv
void binv_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "inverse_spd";
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 0.0, true)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM sym = alloc_mat(mark, k, k);
  // Symmetrize before factoring so forward matches inverse_spd and
  // binv_spd_bwd when off-diagonal entries differ within check_symmetric tol.
  const auto llt = factor_spd(
      fn, "m", CSMap(ctx.in[0].data, k, k, Stride(max_n)), sym, true);
  SMap Inv(ctx.out.data, k, k, Stride(max_n));
  Inv.setIdentity();
  llt.solveInPlace(Inv);
  zero_pad_rect(ctx.out.data, max_n, max_n, k, k);
}

void binv_spd_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("inverse_spd", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM tmp = alloc_mat(mark, k, k);
  MapM adj_m = alloc_mat(mark, k, k);
  gemm_s(true, false, k, k, k, 1.0, ctx.out.data, max_n, ctx.out_adj_vec.data,
         max_n, 0.0, tmp.data(), k);
  gemm_s(false, true, k, k, k, -1.0, tmp.data(), k, ctx.out.data, max_n, 0.0,
         adj_m.data(), k);
  accum_sub(ctx.in_adj[0].data, max_n, 0.5 * adj_m + 0.5 * adj_m.transpose());
}

// 5. OP_BOUNDED_LOG_DET_SPD: in=(A, k), idata={max_n} -> scalar
void blogdet_spd_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "log_determinant_spd";
  int64_t max_n, k;
  if (!prep1_fwd(fn, ctx, max_n, k, 0.0)) return;
  ScratchMark mark(ctx_scratch(ctx));
  MapM A = alloc_rect(mark, ctx.in[0].data, max_n, k, k);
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
  MapM A = alloc_rect(mark, ctx.in[0].data, max_n, k, k);
  Eigen::LDLT<Eigen::Ref<MatD>> ldlt(A);
  MapM Inv = alloc_mat(mark, k, k);
  Inv.setIdentity();
  ldlt.solveInPlace(Inv);
  accum_sub(ctx.in_adj[0].data, max_n, ctx.out_adj * Inv.transpose());
}

// 6. OP_BOUNDED_DETERMINANT: in=(A, k), idata={max_n} -> scalar
void bdet_fwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_fwd("determinant", ctx, max_n, k, 1.0)) return;
  ctx.out.data[0] =
      CSMap(ctx.in[0].data, k, k, Stride(max_n)).partialPivLu().determinant();
}

void bdet_bwd(KernelCtx& ctx) {
  int64_t max_n, k;
  if (!prep1_bwd("determinant", ctx, max_n, k)) return;
  ScratchMark mark(ctx_scratch(ctx));
  const CSMap A(ctx.in[0].data, k, k, Stride(max_n));
  MapM dA = alloc_mat(mark, k, k);
  dA.noalias() =
      (ctx.out_adj * ctx.out.data[0]) * A.partialPivLu().inverse().transpose();
  accum_sub(ctx.in_adj[0].data, max_n, dA);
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
  const CMapV y_in(ctx.in[0].data, k), mu(ctx.in[1].data, k);
  stanli::checks::check_not_nan(fn, "y", y_in);
  check_finite_vec(fn, "mu", mu);
  const double base_lp =
      mode.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * k;
  const bool skip = mode.propto && (mode.active & 0x7u) == 0u;
  ScratchMark mark(ctx_scratch(ctx));
  double lp = base_lp;
  if constexpr (Chol) {
    if (skip) {
      ctx.out.data[0] = base_lp;
      return;
    }
    Eigen::Map<VecD> y(mark.alloc<double>(static_cast<size_t>(k)), k);
    y = y_in - mu;
    const CSMap L(ctx.in[2].data, k, k, Stride(max_n));
    if (!mode.propto || mode.is_active(2))
      lp -= L.diagonal().array().log().sum();
    L.triangularView<Eigen::Lower>().solveInPlace(y);
    lp -= 0.5 * y.dot(y);
  } else {
    MapM M = alloc_mat(mark, k, k);
    const auto llt =
        factor_spd(fn, "Sigma", CSMap(ctx.in[2].data, k, k, Stride(max_n)), M);
    if (skip) {
      ctx.out.data[0] = base_lp;
      return;
    }
    Eigen::Map<VecD> y(mark.alloc<double>(static_cast<size_t>(k)), k);
    y = y_in - mu;
    if (!mode.propto || mode.is_active(2))
      lp -= M.diagonal().array().log().sum();
    Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(k)), k);
    half = y;
    llt.solveInPlace(half);
    lp -= 0.5 * y.dot(half);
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
  Eigen::Map<VecD> y(mark.alloc<double>(static_cast<size_t>(k)), k);
  y = CMapV(ctx.in[0].data, k) - CMapV(ctx.in[1].data, k);
  const double w = ctx.out_adj;
  auto emit_vec = [&](const Eigen::Map<VecD>& half) {
    if (has_adj(ctx, 0) && mode.is_active(0))
      Eigen::Map<VecD>(ctx.in_adj[0].data, k) -= w * half;
    if (has_adj(ctx, 1) && mode.is_active(1))
      Eigen::Map<VecD>(ctx.in_adj[1].data, k) += w * half;
  };
  if constexpr (Chol) {
    const CSMap L(ctx.in[2].data, k, k, Stride(max_n));
    L.triangularView<Eigen::Lower>().solveInPlace(y);
    Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(k)), k);
    half = y;
    L.triangularView<Eigen::Lower>().transpose().solveInPlace(half);
    emit_vec(half);
    if (has_adj(ctx, 2) && mode.is_active(2)) {
      MapM dL = alloc_mat(mark, k, k);
      dL.noalias() = half * y.transpose();
      for (int64_t i = 0; i < k; ++i) dL(i, i) -= 1.0 / L(i, i);
      accum_sub<true>(ctx.in_adj[2].data, max_n, w * dL);
    }
  } else {
    MapM M = alloc_rect(mark, ctx.in[2].data, max_n, k, k);
    Eigen::LLT<Eigen::Ref<MatD>> llt(M);
    llt.solveInPlace(y);
    emit_vec(y);
    if (has_adj(ctx, 2) && mode.is_active(2)) {
      MapM Inv = alloc_mat(mark, k, k);
      Inv.setIdentity();
      llt.solveInPlace(Inv);
      MapM dS = alloc_mat(mark, k, k);
      dS.noalias() = (0.5 * w) * (y * y.transpose() - Inv);
      accum_sub(ctx.in_adj[2].data, max_n, dS);
    }
  }
}

// 9. OP_BOUNDED_QUAD_FORM: in=(A, B, k, m), idata={max_n, max_m} -> C
void bqf_fwd(KernelCtx& ctx) {
  const auto [k, m] = req_dims<2>("quad_form", ctx, {"k", "m"}, true);
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  if (k == 0 || m == 0) {
    fill_zero(ctx.out.data, max_m * max_m);
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM tmp = alloc_mat(mark, m, k);
  gemm_s(true, false, m, k, k, 1.0, ctx.in[1].data, max_n, ctx.in[0].data,
         max_n, 0.0, tmp.data(), m);
  gemm_s(false, false, m, m, k, 1.0, tmp.data(), m, ctx.in[1].data, max_n, 0.0,
         ctx.out.data, max_m);
  zero_pad_rect(ctx.out.data, max_m, max_m, m, m);
}

void bqf_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const auto [k, m] = req_dims<2>("quad_form", ctx, {"k", "m"});
  const int64_t max_n = ctx.idata[0], max_m = ctx.idata[1];
  if (k == 0 || m == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  const double* A = ctx.in[0].data;
  const double* B = ctx.in[1].data;
  const double* dC = ctx.out_adj_vec.data;
  if (has_adj(ctx, 0)) {
    MapM bd = alloc_mat(mark, k, m);
    MapM dA = alloc_mat(mark, k, k);
    gemm_s(false, false, k, m, m, 1.0, B, max_n, dC, max_m, 0.0, bd.data(), k);
    gemm_s(false, true, k, k, m, 1.0, bd.data(), k, B, max_n, 0.0, dA.data(),
           k);
    accum_sub(ctx.in_adj[0].data, max_n, dA);
  }
  if (has_adj(ctx, 1)) {
    MapM ab = alloc_mat(mark, k, m);
    MapM dB = alloc_mat(mark, k, m);
    MapM atb = alloc_mat(mark, k, m);
    gemm_s(false, false, k, m, k, 1.0, A, max_n, B, max_n, 0.0, ab.data(), k);
    gemm_s(false, true, k, m, m, 1.0, ab.data(), k, dC, max_m, 0.0, dB.data(),
           k);
    gemm_s(true, false, k, m, k, 1.0, A, max_n, B, max_n, 0.0, atb.data(), k);
    gemm_s(false, false, k, m, m, 1.0, atb.data(), k, dC, max_m, 1.0, dB.data(),
           k);
    accum_sub(ctx.in_adj[1].data, max_n, dB);
  }
}

// 10. OP_BOUNDED_QUAD_FORM_DIAG: in=(M, v, k), idata={max_n} -> C
void bqf_diag_fwd(KernelCtx& ctx) {
  check_idata("quad_form_diag", ctx, 1);
  const int64_t max_n = ctx.idata[0];
  const int64_t k = req_dim("quad_form_diag", ctx, 0, 2, "k");
  if (k == 0) {
    fill_zero(ctx.out.data, max_n * max_n);
    return;
  }
  const double* M = ctx.in[0].data;
  const double* v = ctx.in[1].data;
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = 0; i < k; ++i)
      ctx.out.data[i + j * max_n] = v[i] * M[i + j * max_n] * v[j];
  zero_pad_rect(ctx.out.data, max_n, max_n, k, k);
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
  const auto [r, k, c] = req_dims<3>("multiply", ctx, {"r", "k", "c"}, true);
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1],
                max_c = ctx.idata[2];
  if (r == 0 || k == 0 || c == 0) {
    fill_zero(ctx.out.data, max_r * max_c);
    return;
  }
  gemm_s(false, false, r, c, k, 1.0, ctx.in[0].data, max_r, ctx.in[1].data,
         max_k, 0.0, ctx.out.data, max_r);
  zero_pad_rect(ctx.out.data, max_r, max_c, r, c);
}

void bmm_bwd(KernelCtx& ctx) {
  if (!has_adj2(ctx)) return;
  const auto [r, k, c] = req_dims<3>("multiply", ctx, {"r", "k", "c"});
  const int64_t max_r = ctx.idata[0], max_k = ctx.idata[1];
  if (r == 0 || k == 0 || c == 0) return;
  if (has_adj(ctx, 0))
    gemm_s(false, true, r, k, c, 1.0, ctx.out_adj_vec.data, max_r,
           ctx.in[1].data, max_k, 1.0, ctx.in_adj[0].data, max_r);
  if (has_adj(ctx, 1))
    gemm_s(true, false, k, c, r, 1.0, ctx.in[0].data, max_r,
           ctx.out_adj_vec.data, max_r, 1.0, ctx.in_adj[1].data, max_k);
}

}  // namespace bounded_detail
}  // namespace

void register_matrix_bounded_kernels() {
  using namespace bounded_detail;
  auto reg = [](Opcode op, void (*f)(KernelCtx&), void (*b)(KernelCtx&)) {
    register_kernel(op, Kernel{f, b, nullptr});
  };
  reg(OP_BOUNDED_CHOLESKY, bchol_fwd, bchol_bwd);
  reg(OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW, bsolve_fwd<false>, bsolve_bwd<false>);
  reg(OP_BOUNDED_MDIVIDE_LEFT_SPD, bsolve_fwd<true>, bsolve_bwd<true>);
  reg(OP_BOUNDED_INVERSE_SPD, binv_spd_fwd, binv_spd_bwd);
  reg(OP_BOUNDED_LOG_DET_SPD, blogdet_spd_fwd, blogdet_spd_bwd);
  reg(OP_BOUNDED_DETERMINANT, bdet_fwd, bdet_bwd);
  reg(OP_BOUNDED_MULTI_NORMAL_CHOLESKY, bmn_fwd_impl<true>, bmn_bwd_impl<true>);
  reg(OP_BOUNDED_MULTI_NORMAL, bmn_fwd_impl<false>, bmn_bwd_impl<false>);
  reg(OP_BOUNDED_QUAD_FORM, bqf_fwd, bqf_bwd);
  reg(OP_BOUNDED_QUAD_FORM_DIAG, bqf_diag_fwd, bqf_diag_bwd);
  reg(OP_BOUNDED_MATMUL, bmm_fwd, bmm_bwd);
}

}  // namespace stanli
