// cholesky_decompose, inverse, inverse_spd, log_determinant and ldlt_d, split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/jit_small_linalg.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>

namespace stanli {
namespace {

// ---- cholesky_decompose(A) ------------------------------------------------
// The blocked reverse pass of Stan Math's cholesky_lambda (Iain Murray,
// "Differentiation of the Cholesky decomposition", 2016), step for step,
// with each block operation a dense BLAS call. Blocks are views into the
// n x n factor L and the working adjoint W, both column-major with leading
// dimension n; W starts as the lower triangle of the output adjoint.
void chol_dense_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const double* L = ctx.out.data;
  ScratchMark mark(ctx_scratch(ctx));
  double* W = mark.arena()->alloc<double>(static_cast<size_t>(n * n));
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = 0; r < n; ++r)
      W[r + c * n] = r >= c ? ctx.out_adj_vec.data[r + c * n] : 0.0;
  const auto at = [n](auto* base, int64_t r, int64_t c) {
    return base + r + c * n;
  };
  int64_t block = std::max<int64_t>(n / 8, 8);
  block = std::min<int64_t>(block, 128);
  for (int64_t k = n; k > 0; k -= block) {
    const int64_t j = std::max<int64_t>(0, k - block);
    const int64_t nb = k - j, mb = n - k;
    const double* R = at(L, j, 0);  // nb x j
    const double* D = at(L, j, j);  // nb x nb, lower
    const double* B = at(L, k, 0);  // mb x j
    const double* C = at(L, k, j);  // mb x nb
    double* R_adj = at(W, j, 0);
    double* D_adj = at(W, j, j);
    double* B_adj = at(W, k, 0);
    double* C_adj = at(W, k, j);
    if (mb > 0) {
      dense_blas::trsm_lower(false, false, mb, nb, 1.0, D, n, C_adj, n);
      dense_blas::gemm(false, false, mb, j, nb, -1.0, C_adj, n, R, n, 1.0,
                       B_adj, n);
      dense_blas::gemm(true, false, nb, nb, mb, -1.0, C_adj, n, C, n, 1.0,
                       D_adj, n);
    }
    // D_adj = D' * tril(D_adj), then copy its lower triangle to the upper.
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = 0.0;
    dense_blas::trmm_lower_left(true, nb, nb, 1.0, D, n, D_adj, n);
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = D_adj[c + r * n];
    dense_blas::trsm_lower(true, true, nb, nb, 1.0, D, n, D_adj, n);
    dense_blas::trsm_lower(false, false, nb, nb, 1.0, D, n, D_adj, n);
    dense_blas::gemm(true, false, nb, j, mb, -1.0, C_adj, n, B, n, 1.0, R_adj,
                     n);
    dense_blas::symm_lower_left(nb, j, -1.0, D_adj, n, R, n, 1.0, R_adj, n);
    for (int64_t d = 0; d < nb; ++d) D_adj[d + d * n] *= 0.5;
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = c; r < n; ++r) adj[r + c * n] += W[r + c * n];
}

// For a matrix statically proven symmetric (e.g. from OP_GP_COV), finite
// entries already satisfy a(i,j) == a(j,i) bit-identically. A single
// contiguous isfinite scan avoids the strided check_symmetric loop; any
// non-finite entry falls back to Stan Math's exact checks and error text.
void check_cholesky_input(const KernelCtx& ctx, const char* function,
                          const CMapM& a, int64_t n) {
  if (ctx.variant & kCholKnownSymmetric) {
    uint32_t nonfinite = 0;
    const double* p = a.data();
    const int64_t total = n * n;
    for (int64_t i = 0; i < total; ++i) nonfinite |= !std::isfinite(p[i]);
    if (!nonfinite) return;
  }
  stan::math::check_symmetric(function, "m", a);
  stan::math::check_not_nan(function, "m", a);
}

void chol_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (dense_blas::use_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    check_cholesky_input(ctx, function, a, n);
    double* l = ctx.out.data;
    if (l != a.data()) std::copy(a.data(), a.data() + n * n, l);
    const int info = dense_blas::potrf_lower(n, l, n);
    if (info >= 0) {
      bool positive = info == 0;
      for (int64_t j = 0; j < n; ++j) {
        positive = positive && l[j + j * n] > 0.0;
        for (int64_t i = 0; i < j; ++i) l[i + j * n] = 0.0;
      }
      if (!positive)
        stan::math::throw_domain_error(function, "Matrix",
                                       " is not positive definite", "m");
      return;
    }
  }
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  // Register-resident unrolled veclift Cholesky covers n <= 4; n = 5..16 uses
  // a generic scalar loop that is slower than Eigen LLT on x86-64 (measured
  // +11-13% on 8x8 brms GP/cosy models).
  if (n >= 1 && n <= 4) {
    double* l = ctx.out.data;
    if (jit_small_linalg::potrf_lower(n, ctx.in[0].data, n, l, n,
                                      stan::math::CONSTRAINT_TOLERANCE) == 0)
      return;
  }
#endif
  // Stan Math's cholesky_decompose: the same checks and Eigen's LLT, which
  // here factors the output in place instead of in a new matrix.
  static constexpr const char* function = "cholesky_decompose";
  CMapM a(ctx.in[0].data, n, n);
  check_cholesky_input(ctx, function, a, n);
  MapM l(ctx.out.data, n, n);
  if (l.data() != a.data()) l = a;
  // For n < 32, Eigen::LLT itself dispatches to llt_inplace::unblocked; calling
  // it directly preserves bitwise parity with Stan Math while skipping wrapper
  // overhead. For n >= 32, Eigen::LLT uses blocked factorization.
  const bool ok =
      (n < 32)
          ? (Eigen::internal::llt_inplace<double, Eigen::Lower>::unblocked(l) ==
                 -1 &&
             (l.diagonal().array() > 0.0).all())
          : (Eigen::LLT<Eigen::Ref<MatD>>(l).info() == Eigen::Success &&
             (l.diagonal().array() > 0.0).all());
  if (!ok)
    stan::math::throw_domain_error(function, "Matrix",
                                   " is not positive definite", "m");
  l.triangularView<Eigen::StrictlyUpper>().setZero();
}
// Stan Math's unblocked_cholesky_lambda step for step, with its working
// matrices in the scratch arena instead of on the heap, and with the lower
// triangle of L_A transposed once into row-major L_rm so the inner k loop
// reads and writes four contiguous unit-stride rows.
void chol_bwd_unblocked(KernelCtx& ctx, int64_t n) {
  const double* __restrict L_A = ctx.out.data;  // column-major factor
  const double* L_adj = ctx.out_adj_vec.data;
  ScratchMark mark(ctx_scratch(ctx));
  // adjL and L_rm are row-major and adjA column-major.
  double* __restrict adjL = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict L_rm = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict adjA = mark.alloc_zero<double>(static_cast<size_t>(n * n));
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = j; i < n; ++i) {
      adjL[i * n + j] = L_adj[j * n + i];
      L_rm[i * n + j] = L_A[j * n + i];
    }
  }
  for (int64_t i = n - 1; i >= 0; --i) {
    double* __restrict adjL_i = adjL + i * n;
    const double* __restrict L_i = L_rm + i * n;
    // Diagonal step (j == i) separated so the j < i inner loop has disjoint
    // adjL_i / adjL_j rows and auto-vectorizes cleanly.
    const double a_ii = 0.5 * adjL_i[i] / L_i[i];
    adjA[i * n + i] = a_ii;
    for (int64_t k = 0; k < i; ++k) {
      adjL_i[k] -= a_ii * L_i[k];
      adjL_i[k] -= a_ii * L_i[k];
    }
    for (int64_t j = i - 1; j >= 0; --j) {
      double* __restrict adjL_j = adjL + j * n;
      const double* __restrict L_j = L_rm + j * n;
      const double L_jj = L_j[j];
      const double a_ij = adjL_i[j] / L_jj;
      adjL_j[j] -= adjL_i[j] * L_i[j] / L_jj;
      adjA[j * n + i] = a_ij;
      // Independent across k; ascending unit-stride loops vectorize cleanly.
      for (int64_t k = 0; k < j; ++k) {
        adjL_i[k] -= a_ij * L_j[k];
        adjL_j[k] -= a_ij * L_i[k];
      }
    }
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t k = 0; k < n * n; ++k) adj[k] += adjA[k];
}
// Unrolled / stack-backed exact mirror of chol_bwd_unblocked for n <= 4.
void chol_bwd_small(KernelCtx& ctx, int64_t n) {
  const double* L_A = ctx.out.data;
  const double* L_adj = ctx.out_adj_vec.data;
  double* adj = ctx.in_adj[0].data;
  if (n == 0) return;
  if (n == 1) {
    adj[0] += 0.5 * L_adj[0] / L_A[0];
    return;
  }
  if (n == 2) {
    const double l00 = L_A[0], l10 = L_A[1], l11 = L_A[3];
    double g00 = L_adj[0], g10 = L_adj[1], g11 = L_adj[3];
    const double a11 = 0.5 * g11 / l11;
    g10 -= a11 * l10;
    g10 -= a11 * l10;
    const double a10 = g10 / l00;
    g00 -= g10 * l10 / l00;
    const double a00 = 0.5 * g00 / l00;
    adj[0] += a00;
    adj[1] += a10;
    adj[2] += 0.0;
    adj[3] += a11;
    return;
  }
  double adjL[16];
  double L_rm[16];
  double adjA[16] = {};
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = j; i < n; ++i) {
      adjL[i * n + j] = L_adj[j * n + i];
      L_rm[i * n + j] = L_A[j * n + i];
    }
  }
  for (int64_t i = n - 1; i >= 0; --i) {
    double* adjL_i = adjL + i * n;
    const double* L_i = L_rm + i * n;
    const double a_ii = 0.5 * adjL_i[i] / L_i[i];
    adjA[i * n + i] = a_ii;
    for (int64_t k = 0; k < i; ++k) {
      adjL_i[k] -= a_ii * L_i[k];
      adjL_i[k] -= a_ii * L_i[k];
    }
    for (int64_t j = i - 1; j >= 0; --j) {
      double* adjL_j = adjL + j * n;
      const double* L_j = L_rm + j * n;
      const double L_jj = L_j[j];
      const double a_ij = adjL_i[j] / L_jj;
      adjL_j[j] -= adjL_i[j] * L_i[j] / L_jj;
      adjA[j * n + i] = a_ij;
      for (int64_t k = 0; k < j; ++k) {
        adjL_i[k] -= a_ij * L_j[k];
        adjL_j[k] -= a_ij * L_i[k];
      }
    }
  }
  for (int64_t k = 0; k < n * n; ++k) adj[k] += adjA[k];
}
// Stan Math's blocked cholesky_lambda (Iain Murray, "Differentiation of
// the Cholesky decomposition", 2016) expression for expression, on the
// saved factor and the executor's adjoints, backed by the scratch arena.
void chol_bwd_blocked(KernelCtx& ctx, int64_t n) {
  using Eigen::Lower;
  using Eigen::StrictlyUpper;
  using Eigen::Upper;
  const CMapM L_A(ctx.out.data, n, n);
  const int M_ = static_cast<int>(n);
  int block_size_ = std::max(M_ / 8, 8);
  block_size_ = std::min(block_size_, 128);
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t bb =
      static_cast<size_t>(block_size_) * static_cast<size_t>(block_size_);
  double* d_ptr = mark.alloc<double>(bb);
  double* tmp_d_ptr = mark.alloc<double>(bb);
  MapM L_adj(mark.alloc_zero<double>(nn), n, n);
  L_adj.triangularView<Lower>() = CMapM(ctx.out_adj_vec.data, n, n);
  for (int k = M_; k > 0; k -= block_size_) {
    const int j = std::max(0, k - block_size_);
    const int nb = k - j;
    const int mb = M_ - k;
    auto R = L_A.block(j, 0, nb, j);
    MapM D(d_ptr, nb, nb);
    D = L_A.block(j, j, nb, nb);
    auto B = L_A.block(k, 0, mb, j);
    auto C = L_A.block(k, j, mb, nb);
    auto R_adj = L_adj.block(j, 0, nb, j);
    auto D_adj = L_adj.block(j, j, nb, nb);
    auto B_adj = L_adj.block(k, 0, mb, j);
    auto C_adj = L_adj.block(k, j, mb, nb);
    D.transposeInPlace();
    if (mb > 0) {
      D.template triangularView<Upper>().solveInPlace(C_adj.transpose());
      B_adj.noalias() -= C_adj * R;
      D_adj.noalias() -= C_adj.transpose() * C;
    }
    MapM tmp_d(tmp_d_ptr, nb, nb);
    tmp_d.noalias() = D * D_adj.template triangularView<Lower>();
    D_adj = tmp_d;
    D_adj.template triangularView<StrictlyUpper>() =
        D_adj.adjoint().template triangularView<StrictlyUpper>();
    D.template triangularView<Upper>().solveInPlace(D_adj);
    D.template triangularView<Upper>().solveInPlace(D_adj.transpose());
    R_adj.noalias() -= C_adj.transpose() * B;
    R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
    D_adj.diagonal() *= 0.5;
  }
  MapM(ctx.in_adj[0].data, n, n).triangularView<Lower>() += L_adj;
}
// Pure C++ column-major rank-1 Murray (2016) reverse pass for Cholesky
// (L = chol(A)). All inner loops over rows i > k are unit-stride with 4-column
// j blocking so C_adj is loaded once per 4 columns. Zero Eigen, zero heap,
// uses only n*n + n scratch doubles. Falls back to chol_bwd_blocked if any
// diagonal entry is non-normal/zero/non-finite.
void chol_bwd_blocked(KernelCtx& ctx, int64_t n);
void chol_bwd_murray_col(KernelCtx& ctx, int64_t n) {
  const double* __restrict L = ctx.out.data;
  const double* __restrict G = ctx.out_adj_vec.data;
  ScratchMark mark(ctx_scratch(ctx));
  double* __restrict W = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict inv_d = mark.alloc<double>(static_cast<size_t>(n));
  uint32_t nonfinite = 0;
  for (int64_t c = 0; c < n; ++c) {
    const double d = L[c + c * n];
    const double inv = 1.0 / d;
    if (!(d > 0.0) || !std::isfinite(d) || !std::isfinite(inv) || inv == 0.0) {
      chol_bwd_blocked(ctx, n);
      return;
    }
    inv_d[c] = inv;
    const double* __restrict gc = G + c * n;
    const double* __restrict lc = L + c * n;
    double* __restrict wc = W + c * n;
    for (int64_t r = c; r < n; ++r) {
      const double gr = gc[r];
      nonfinite |= !std::isfinite(gr) | !std::isfinite(lc[r]);
      wc[r] = gr;
    }
  }
  if (nonfinite) {
    chol_bwd_blocked(ctx, n);
    return;
  }
  for (int64_t k = n - 1; k >= 0; --k) {
    const double inv = inv_d[k];
    const int64_t k1 = k + 1;
    const double* __restrict C = L + k * n + k1;
    double* __restrict C_adj = W + k * n + k1;
    const int64_t mb = n - k1;
    double d_adj = W[k + k * n];
    double dot_cc = 0.0;
    for (int64_t i = 0; i < mb; ++i) {
      const double ci = C_adj[i] * inv;
      C_adj[i] = ci;
      dot_cc += ci * C[i];
    }
    d_adj = (d_adj - dot_cc) * inv;
    int64_t j = 0;
    for (; j + 3 < k; j += 4) {
      const double r0 = L[k + (j + 0) * n], r1 = L[k + (j + 1) * n];
      const double r2 = L[k + (j + 2) * n], r3 = L[k + (j + 3) * n];
      const double* __restrict B0 = L + (j + 0) * n + k1;
      const double* __restrict B1 = L + (j + 1) * n + k1;
      const double* __restrict B2 = L + (j + 2) * n + k1;
      const double* __restrict B3 = L + (j + 3) * n + k1;
      double* __restrict Ba0 = W + (j + 0) * n + k1;
      double* __restrict Ba1 = W + (j + 1) * n + k1;
      double* __restrict Ba2 = W + (j + 2) * n + k1;
      double* __restrict Ba3 = W + (j + 3) * n + k1;
      double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
      for (int64_t i = 0; i < mb; ++i) {
        const double ci = C_adj[i];
        Ba0[i] -= ci * r0;
        d0 += ci * B0[i];
        Ba1[i] -= ci * r1;
        d1 += ci * B1[i];
        Ba2[i] -= ci * r2;
        d2 += ci * B2[i];
        Ba3[i] -= ci * r3;
        d3 += ci * B3[i];
      }
      W[k + (j + 0) * n] -= d0 + d_adj * r0;
      W[k + (j + 1) * n] -= d1 + d_adj * r1;
      W[k + (j + 2) * n] -= d2 + d_adj * r2;
      W[k + (j + 3) * n] -= d3 + d_adj * r3;
    }
    for (; j < k; ++j) {
      const double rj = L[k + j * n];
      const double* __restrict Bj = L + j * n + k1;
      double* __restrict Baj = W + j * n + k1;
      double dj = 0.0;
      for (int64_t i = 0; i < mb; ++i) {
        const double ci = C_adj[i];
        Baj[i] -= ci * rj;
        dj += ci * Bj[i];
      }
      W[k + j * n] -= dj + d_adj * rj;
    }
    W[k + k * n] = 0.5 * d_adj;
  }
  double* __restrict adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c) {
    const double* __restrict wc = W + c * n;
    double* __restrict ac = adj + c * n;
    for (int64_t r = c; r < n; ++r) ac[r] += wc[r];
  }
}
void chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (dense_blas::use_cholesky(n)) {
    chol_dense_bwd(ctx);
    return;
  }
  if (n <= 4) return chol_bwd_small(ctx, n);
  // Keep chol_bwd_unblocked for n <= 35 to preserve memcmp bitwise parity
  // with Stan Math's unblocked_cholesky_lambda.
  if (n <= 35) return chol_bwd_unblocked(ctx, n);
  // Close the n = 36..63 Eigen cliff with zero-Eigen column-major Murray bwd.
  chol_bwd_murray_col(ctx, n);
}

// ---- inverse / inverse_spd / log_determinant -----------------------------
// The forwards are Stan Math's double overloads. The backwards are Stan
// Math's closed-form adjoints in double, with no nested var tape: the
// inverse's backward reads its saved output, and log_determinant's
// recomputes the column-pivoted QR that its rev overload keeps.
void inverse_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) = stan::math::inverse(CMapM(ctx.in[0].data, n, n));
}
// For Y = A^-1: adj(A) -= Y' adj(Y) Y', as stan/math/rev/fun/inverse.hpp.
void inverse_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM y(ctx.out.data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM t1(mark.alloc<double>(nn), n, n);
  MapM t2(mark.alloc<double>(nn), n, n);
  t1.noalias() = y.transpose() * g;
  t2.noalias() = t1 * y.transpose();
  MapM(ctx.in_adj[0].data, n, n) -= t2;
}

void inverse_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) =
      stan::math::inverse_spd(CMapM(ctx.in[0].data, n, n));
}
// inverse_spd inverts M = (A + A') / 2, so with Y = M^-1 the adjoint of M is
// -Y' adj(Y) Y', and A takes its symmetric part. Stan Math's var overload
// differentiates the LDLT solve step by step; this is the same derivative
// without the tape, and it agrees to rounding.
void inverse_spd_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM y(ctx.out.data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM t1(mark.alloc<double>(nn), n, n);
  MapM adj_m(mark.alloc<double>(nn), n, n);
  t1.noalias() = y.transpose() * g;
  adj_m.noalias() = -(t1 * y.transpose());
  // Halve before adding: (x + x) / 2 overflows for a finite x near the
  // double maximum, while x / 2 + x / 2 is x exactly.
  MapM(ctx.in_adj[0].data, n, n) += 0.5 * adj_m + 0.5 * adj_m.transpose();
}

void log_det_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  ctx.out.data[0] = stan::math::log_determinant(CMapM(ctx.in[0].data, n, n));
}
// adj(A) += adj(out) A^-T, with A^-1 from the column-pivoted QR, as
// stan/math/rev/fun/log_determinant.hpp.
void log_det_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const MatD inv = CMapM(ctx.in[0].data, n, n).colPivHouseholderQr().inverse();
  MapM(ctx.in_adj[0].data, n, n) += ctx.out_adj * inv.transpose();
}

// ---- ldlt_d(matrix): the D of Eigen's pivoted LDLT (stdlib_ldlt_d) -----
// in = {a}, idata = {rows}. A runtime/stdlib check reads it: values only.
void ldlt_d_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  Eigen::Map<VecD>(ctx.out.data, n) =
      stdlib_ldlt_d(CMapM(ctx.in[0].data, n, n));
}

}  // namespace

void register_matrix_factor_kernels() {
  register_kernel(OP_LDLT_D, Kernel{ldlt_d_fwd, nullptr, nullptr});
  register_kernel(OP_CHOLESKY, Kernel{chol_fwd, chol_bwd, nullptr, nullptr,
                                      backward_reads_out0_only});
  register_kernel(OP_INVERSE, Kernel{inverse_fwd, inverse_bwd, nullptr, nullptr,
                                     backward_reads_out0_only});
  register_kernel(OP_INVERSE_SPD,
                  Kernel{inverse_spd_fwd, inverse_spd_bwd, nullptr, nullptr,
                         backward_reads_out0_only});
  register_kernel(OP_LOG_DETERMINANT, Kernel{log_det_fwd, log_det_bwd, nullptr,
                                             nullptr, backward_reads_in0_only});
}

}  // namespace stanli
