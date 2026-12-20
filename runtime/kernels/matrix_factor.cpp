// cholesky_decompose, inverse, inverse_spd, log_determinant and ldlt_d, split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/jit_blas.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>

namespace stanli {
namespace {

// ---- cholesky_decompose(A) ------------------------------------------------
#ifdef STANLI_ACCELERATE
inline bool use_blas_cholesky(int64_t n) {
  return n >= blas::thresholds().cholesky_min_n && blas::active();
}

// The blocked reverse pass of Stan Math's cholesky_lambda (Iain Murray,
// "Differentiation of the Cholesky decomposition", 2016), step for step,
// with each block operation a BLAS call. Blocks are views into the n x n
// factor L and the working adjoint W, both column-major with leading
// dimension n; W starts as the lower triangle of the output adjoint.
void chol_blas_bwd(KernelCtx& ctx) {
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
      blas::trsm_lower(false, false, mb, nb, 1.0, D, n, C_adj, n);
      blas::gemm(false, false, mb, j, nb, -1.0, C_adj, n, R, n, 1.0, B_adj, n);
      blas::gemm(true, false, nb, nb, mb, -1.0, C_adj, n, C, n, 1.0, D_adj, n);
    }
    // D_adj = D' * tril(D_adj), then copy its lower triangle to the upper.
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = 0.0;
    blas::trmm_lower_left(true, nb, nb, 1.0, D, n, D_adj, n);
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = D_adj[c + r * n];
    blas::trsm_lower(true, true, nb, nb, 1.0, D, n, D_adj, n);
    blas::trsm_lower(false, false, nb, nb, 1.0, D, n, D_adj, n);
    blas::gemm(true, false, nb, j, mb, -1.0, C_adj, n, B, n, 1.0, R_adj, n);
    blas::symm_lower_left(nb, j, -1.0, D_adj, n, R, n, 1.0, R_adj, n);
    for (int64_t d = 0; d < nb; ++d) D_adj[d + d * n] *= 0.5;
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = c; r < n; ++r) adj[r + c * n] += W[r + c * n];
}

#elif defined(STANLI_HAS_JIT_BLAS)
void chol_jit_blas_bwd(KernelCtx& ctx) {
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
    const double* R = at(L, j, 0);
    const double* D = at(L, j, j);
    const double* B = at(L, k, 0);
    const double* C = at(L, k, j);
    double* R_adj = at(W, j, 0);
    double* D_adj = at(W, j, j);
    double* B_adj = at(W, k, 0);
    double* C_adj = at(W, k, j);
    if (mb > 0) {
      jit_blas::trsm_lower(false, false, mb, nb, 1.0, D, n, C_adj, n);
      jit_blas::gemm(false, false, mb, j, nb, -1.0, C_adj, n, R, n, 1.0, B_adj,
                     n);
      jit_blas::gemm(true, false, nb, nb, mb, -1.0, C_adj, n, C, n, 1.0, D_adj,
                     n);
    }
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = 0.0;
    jit_blas::trmm_lower_left(true, nb, nb, 1.0, D, n, D_adj, n);
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = D_adj[c + r * n];
    jit_blas::trsm_lower(true, true, nb, nb, 1.0, D, n, D_adj, n);
    jit_blas::trsm_lower(false, false, nb, nb, 1.0, D, n, D_adj, n);
    jit_blas::gemm(true, false, nb, j, mb, -1.0, C_adj, n, B, n, 1.0, R_adj, n);
    jit_blas::symm_lower_left(nb, j, -1.0, D_adj, n, R, n, 1.0, R_adj, n);
    for (int64_t d = 0; d < nb; ++d) D_adj[d + d * n] *= 0.5;
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = c; r < n; ++r) adj[r + c * n] += W[r + c * n];
}
#endif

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
#ifdef STANLI_ACCELERATE
  if (use_blas_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    check_cholesky_input(ctx, function, a, n);
    double* l = ctx.out.data;
    std::copy(a.data(), a.data() + n * n, l);
    const int info = blas::potrf_lower(n, l, n);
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
#elif defined(STANLI_HAS_JIT_BLAS)
  if (jit_blas::use_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    check_cholesky_input(ctx, function, a, n);
    double* l = ctx.out.data;
    if (l != a.data()) std::copy(a.data(), a.data() + n * n, l);
    const int info = jit_blas::potrf_lower(n, l, n);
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
#endif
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
  Eigen::LLT<Eigen::Ref<MatD>> llt(l);
  if (llt.info() != Eigen::Success || !(l.diagonal().array() > 0.0).all())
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
// Stan Math's blocked cholesky_lambda (Iain Murray, "Differentiation of
// the Cholesky decomposition", 2016) expression for expression, on the
// saved factor and the executor's adjoints.
void chol_bwd_blocked(KernelCtx& ctx, int64_t n) {
  using Eigen::Lower;
  using Eigen::StrictlyUpper;
  using Eigen::Upper;
  const CMapM L_A(ctx.out.data, n, n);
  Eigen::MatrixXd L_adj = Eigen::MatrixXd::Zero(n, n);
  L_adj.triangularView<Lower>() = CMapM(ctx.out_adj_vec.data, n, n);
  const int M_ = static_cast<int>(n);
  int block_size_ = std::max(M_ / 8, 8);
  block_size_ = std::min(block_size_, 128);
  for (int k = M_; k > 0; k -= block_size_) {
    int j = std::max(0, k - block_size_);
    auto R = L_A.block(j, 0, k - j, j);
    auto D = L_A.block(j, j, k - j, k - j).eval();
    auto B = L_A.block(k, 0, M_ - k, j);
    auto C = L_A.block(k, j, M_ - k, k - j);
    auto R_adj = L_adj.block(j, 0, k - j, j);
    auto D_adj = L_adj.block(j, j, k - j, k - j);
    auto B_adj = L_adj.block(k, 0, M_ - k, j);
    auto C_adj = L_adj.block(k, j, M_ - k, k - j);
    D.transposeInPlace();
    if (C_adj.size() > 0) {
      C_adj = D.template triangularView<Upper>()
                  .solve(C_adj.transpose())
                  .transpose();
      B_adj.noalias() -= C_adj * R;
      D_adj.noalias() -= C_adj.transpose() * C;
    }
    D_adj = (D * D_adj.template triangularView<Lower>()).eval();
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
void chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
#ifdef STANLI_ACCELERATE
  if (use_blas_cholesky(n)) {
    chol_blas_bwd(ctx);
    return;
  }
#elif defined(STANLI_HAS_JIT_BLAS)
  if (jit_blas::use_cholesky(n)) {
    chol_jit_blas_bwd(ctx);
    return;
  }
#endif
  // chol_bwd_unblocked uses the scratch bump arena and compiled -O3 loops,
  // beating veclift's generic scalar chol_bwd_gen loop on x86-64 (n = 8).
  if (n <= 35) return chol_bwd_unblocked(ctx, n);
  chol_bwd_blocked(ctx, n);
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
  MapM(ctx.in_adj[0].data, n, n) -= y.transpose() * g * y.transpose();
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
  const MatD adj_m = -(y.transpose() * g * y.transpose());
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
