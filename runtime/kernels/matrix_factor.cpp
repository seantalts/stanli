// cholesky_decompose, inverse, inverse_spd, log_determinant and ldlt_d, split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/cholesky_decompose.hpp>
#include <stan/math/rev/fun/inverse.hpp>
#include <stan/math/rev/fun/log_determinant.hpp>
#include <stan/math/rev/fun/value_of.hpp>

namespace stanli {
namespace {

// ---- cholesky_decompose(A) ------------------------------------------------
template <int N>
void chol_fwd_t(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  FixM<N, N> a = FixCMap<N, N>(ctx.in[0].data, n, n);
  FixMap<N, N>(ctx.out.data, n, n) = stan::math::cholesky_decompose(a);
}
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

#endif

void chol_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    stan::math::check_symmetric(function, "m", a);
    stan::math::check_not_nan(function, "m", a);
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
#endif
  if (n == 2 && fixed_small_matrices()) return chol_fwd_t<2>(ctx);
  // Stan Math's cholesky_decompose: the same checks and Eigen's LLT, which
  // here factors the output in place instead of in a new matrix.
  static constexpr const char* function = "cholesky_decompose";
  CMapM a(ctx.in[0].data, n, n);
  stan::math::check_symmetric(function, "m", a);
  stan::math::check_not_nan(function, "m", a);
  MapM l(ctx.out.data, n, n);
  if (l.data() != a.data()) l = a;
  Eigen::LLT<Eigen::Ref<MatD>> llt(l);
  if (llt.info() != Eigen::Success || !(l.diagonal().array() > 0.0).all())
    stan::math::throw_domain_error(function, "Matrix",
                                   " is not positive definite", "m");
  l.triangularView<Eigen::StrictlyUpper>().setZero();
}
// Minimal adjoint views let the pinned Stan Math pullbacks operate directly
// on the saved factor and executor adjoints, with no vari or nested tape.
struct MatrixAdjointView {
  MapM storage;
  Eigen::Index rows() const { return storage.rows(); }
  Eigen::Index cols() const { return storage.cols(); }
  MapM& adj() { return storage; }
};
void chol_bwd_small(KernelCtx& ctx, int n) {
  const double* L_A = ctx.out.data;
  double adjL[4], adjA[4] = {};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j)
      adjL[i * n + j] = ctx.out_adj_vec.data[j * n + i];
  for (int i = n - 1; i >= 0; --i) {
    for (int j = i; j >= 0; --j) {
      if (i == j) {
        adjA[j * n + i] = 0.5 * adjL[i * n + j] / L_A[j * n + i];
      } else {
        adjA[j * n + i] = adjL[i * n + j] / L_A[j * n + j];
        adjL[j * n + j] -= adjL[i * n + j] * L_A[j * n + i] / L_A[j * n + j];
      }
      for (int k = j - 1; k >= 0; --k) {
        adjL[i * n + k] -= adjA[j * n + i] * L_A[k * n + j];
        adjL[j * n + k] -= adjA[j * n + i] * L_A[k * n + i];
      }
    }
  }
  for (int i = 0; i < n * n; ++i) ctx.in_adj[0].data[i] += adjA[i];
}
// Stan Math's unblocked_cholesky_lambda step for step, with its two working
// matrices in the scratch arena instead of on the heap.
void chol_bwd_unblocked(KernelCtx& ctx, int64_t n) {
  const double* __restrict L_A = ctx.out.data;  // column-major factor
  const double* L_adj = ctx.out_adj_vec.data;
  ScratchMark mark(ctx_scratch(ctx));
  // adjL is row-major and adjA column-major, as in Stan Math.
  double* __restrict adjL = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict adjA = mark.alloc_zero<double>(static_cast<size_t>(n * n));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) adjL[i * n + j] = L_adj[j * n + i];
  for (int64_t i = n - 1; i >= 0; --i) {
    for (int64_t j = i; j >= 0; --j) {
      double a_ij;
      if (i == j) {
        a_ij = 0.5 * adjL[i * n + j] / L_A[j * n + i];
      } else {
        a_ij = adjL[i * n + j] / L_A[j * n + j];
        adjL[j * n + j] -= adjL[i * n + j] * L_A[j * n + i] / L_A[j * n + j];
      }
      adjA[j * n + i] = a_ij;
      for (int64_t k = j - 1; k >= 0; --k) {
        adjL[i * n + k] -= a_ij * L_A[k * n + j];
        adjL[j * n + k] -= a_ij * L_A[k * n + i];
      }
    }
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t k = 0; k < n * n; ++k) adj[k] += adjA[k];
}
void chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_cholesky(n)) {
    chol_blas_bwd(ctx);
    return;
  }
#endif
  if (n <= 2 && fixed_small_matrices())
    return chol_bwd_small(ctx, static_cast<int>(n));
  if (n <= 35) return chol_bwd_unblocked(ctx, n);
  CMapM factor(ctx.out.data, n, n);
  MatrixAdjointView out{MapM(ctx.out_adj_vec.data, n, n)};
  MatrixAdjointView in{MapM(ctx.in_adj[0].data, n, n)};
  stan::math::internal::cholesky_lambda(factor, out, in)();
}

// ---- inverse / inverse_spd / log_determinant -----------------------------
// All three use Stan Math itself in both sweeps. Inverse and log_determinant
// have specialized rev overloads whose forward values are their double
// implementations. inverse_spd is a scalar-templated LDLT, so its active
// forward must run on Matrix<var> too: Eigen can otherwise choose different
// packet arithmetic from the CmdStan expression.
void inverse_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) = stan::math::inverse(CMapM(ctx.in[0].data, n, n));
}
void inverse_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::inverse(a);
  });
}

void inverse_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (ctx.variant == 0) {
    MapM(ctx.out.data, n, n) =
        stan::math::inverse_spd(CMapM(ctx.in[0].data, n, n));
    return;
  }
  stan::math::nested_rev_autodiff nested;
  VarM a(n, n);
  for (int64_t i = 0; i < n * n; ++i) a.data()[i] = ctx.in[0].data[i];
  MapM(ctx.out.data, n, n) = stan::math::value_of(stan::math::inverse_spd(a));
}
void inverse_spd_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::inverse_spd(a);
  });
}

void log_det_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  ctx.out.data[0] = stan::math::log_determinant(CMapM(ctx.in[0].data, n, n));
}
void log_det_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::log_determinant(a);
  });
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
                                     backward_reads_in0_only});
  register_kernel(OP_INVERSE_SPD,
                  Kernel{inverse_spd_fwd, inverse_spd_bwd, nullptr, nullptr,
                         backward_reads_in0_only});
  register_kernel(OP_LOG_DETERMINANT, Kernel{log_det_fwd, log_det_bwd, nullptr,
                                             nullptr, backward_reads_in0_only});
}

}  // namespace stanli
