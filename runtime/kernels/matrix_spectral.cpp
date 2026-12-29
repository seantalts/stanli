// The symmetric eigendecomposition and matrix_exp, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include <stanli/avx2_dispatch.hpp>
#include <stanli/eigen_instances.hpp>  // first: see the header
#include "matrix_exp_impl.hpp"
#include <stanli/math_checks.hpp>
#include "matrix_fns_impl.hpp"

#include <algorithm>

#include <stan/math/prim/fun/eigenvalues_sym.hpp>

namespace stanli {
namespace {

// ---- symmetric eigendecomposition ----------------------------------------
// idata = {n}. Values ascending, vectors as columns, matching Eigen's
// SelfAdjointEigenSolver, which is what stan-math uses.
//
// When both functions of one matrix run, pass_eigen_share
// (stanlir_passes.cpp) gives the first op an out2 for the half it otherwise
// keeps only in scratch, and makes the second op a reader: variant
// kEigFromPair, in = {A, vectors, values}. Outside values_only both forwards
// run the same statements on a copy of the same input, so the reader copies
// exactly the bytes its own solve would produce. Under values_only the reader
// solves as before and the owner writes no out2. The backwards are unchanged.
bool eigen_from_pair(const KernelCtx& ctx) {
  return (ctx.variant & kEigFromPair) != 0 && !values_only(ctx);
}

void eigvals_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[2].data, n, ctx.out.data);
    std::copy_n(ctx.in[1].data, n * n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  if (values_only(ctx)) {
    Eigen::Map<VecD>(ctx.out.data, n) = stan::math::eigenvalues_sym(a);
    return;
  }
  // Keep the decomposition that stan-math's reverse callback would retain.
  // The old backward rebuilt a nested var matrix and decomposed it again;
  // retaining the vectors makes the pullback the same two GEMMs with no
  // second eigensolve or tape.  Use stan-math's exact check spelling before
  // dropping to the Eigen solver its prim implementation wraps.
  stanli::checks::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  Eigen::Map<VecD>(ctx.out.data, n) = solver.eigenvalues();
  MapM(ctx.scratch, n, n) = solver.eigenvectors();
  if (ctx.out2.data) std::copy_n(ctx.scratch, n * n, ctx.out2.data);
}
void eigvals_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.scratch, n, n);
  CMapV eigenvals_adj(ctx.out_adj_vec.data, n);
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
  if (n >= 16 && avx2::available()) {
    ScratchMark mark(ctx_scratch(ctx));
    double* scaled =
        mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n));
    for (int64_t j = 0; j < n; ++j) {
      const double aj = eigenvals_adj[j];
      const double* src = ctx.scratch + j * n;
      double* dst = scaled + j * n;
      for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * aj;
    }
    avx2::dgemm_into(ctx.in_adj[0].data, n, n, n, scaled, n, false, ctx.scratch,
                     n, true, 1.0, 1.0);
    return;
  }
#endif
  // stan/math/rev/fun/eigenvalues_sym.hpp, in the same association order.
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * eigenvals_adj.asDiagonal() * eigenvecs.transpose();
}
void eigvecs_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[1].data, n * n, ctx.out.data);
    std::copy_n(ctx.in[2].data, n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  // eigenvectors_sym's prim check deliberately names eigenvalues_sym; retain
  // that observable spelling together with its underlying full solver.
  stanli::checks::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  MapM(ctx.out.data, n, n) = solver.eigenvectors();
  if (!values_only(ctx)) {
    Eigen::Map<VecD>(ctx.scratch, n) = solver.eigenvalues();
    if (ctx.out2.data) std::copy_n(ctx.scratch, n, ctx.out2.data);
  }
}
void eigvecs_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.out.data, n, n);
  CMapV eigenvals(ctx.scratch, n);
  CMapM eigenvecs_adj(ctx.out_adj_vec.data, n, n);
  // stan/math/rev/fun/eigenvectors_sym.hpp, expression for expression.
  // Off-diagonal repeated eigenvalues (diff == 0) are non-differentiable and
  // must propagate non-finite gradients matching Stan Math (kronecker_gp pt 2).
  if (n <= 8) {
    using FMat8 =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 8, 8>;
    FMat8 f(n, n);
    for (int64_t j = 0; j < n; ++j) {
      const double lj = eigenvals(j);
      for (int64_t i = 0; i < n; ++i)
        f(i, j) = (i == j) ? 0.0 : (1.0 / (lj - eigenvals(i)));
    }
    FMat8 v = eigenvecs;
    FMat8 g = eigenvecs_adj;
    MapM(ctx.in_adj[0].data, n, n) +=
        v * f.cwiseProduct(v.transpose() * g) * v.transpose();
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM f(mark.alloc<double>(nn), n, n);
  for (int64_t j = 0; j < n; ++j) {
    const double lj = eigenvals(j);
    double* fcol = f.data() + j * n;
    for (int64_t i = 0; i < n; ++i)
      fcol[i] = (i == j) ? 0.0 : (1.0 / (lj - eigenvals(i)));
  }
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
  if (n >= 16 && avx2::available()) {
    double* t1 = mark.alloc<double>(nn);
    double* t2 = mark.alloc<double>(nn);
    avx2::dgemm_into(t1, n, n, n, ctx.out.data, n, true, ctx.out_adj_vec.data,
                     n, false, 1.0, 0.0);
    double* fp = f.data();
    for (size_t i = 0; i < nn; ++i) t1[i] *= fp[i];
    avx2::dgemm_into(t2, n, n, n, ctx.out.data, n, false, t1, n, false, 1.0,
                     0.0);
    avx2::dgemm_into(ctx.in_adj[0].data, n, n, n, t2, n, false, ctx.out.data, n,
                     true, 1.0, 1.0);
    return;
  }
#endif
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * f.cwiseProduct(eigenvecs.transpose() * eigenvecs_adj) *
      eigenvecs.transpose();
}

int64_t eigvals_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  return n * n;
}

int64_t eigvecs_scratch(const KernelShape& shape) { return shape.idata[0]; }

// ---- matrix_exp(A) ---------------------------------------------------------
void matrix_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  ScratchMark mark(ctx_scratch(ctx));
  matrix_exp_eval(mark.arena(), CMapM(ctx.in[0].data, n, n),
                  MapM(ctx.out.data, n, n));
}

void matrix_exp_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  // A zero seed pulls back to exactly zero, even where exp(A) overflows.
  const double* gp = ctx.out_adj_vec.data;
  if (std::all_of(gp, gp + n * n, [](double x) { return x == 0; })) return;
  ScratchMark mark(ctx_scratch(ctx));
  matrix_exp_pullback(mark.arena(), CMapM(ctx.in[0].data, n, n),
                      CMapM(gp, n, n), MapM(ctx.in_adj[0].data, n, n));
}

}  // namespace

void register_matrix_spectral_kernels() {
  register_kernel(OP_EIGENVALUES_SYM,
                  Kernel{eigvals_fwd, eigvals_bwd, eigvals_scratch});
  register_kernel(OP_EIGENVECTORS_SYM,
                  Kernel{eigvecs_fwd, eigvecs_bwd, eigvecs_scratch});
  register_kernel(OP_MATRIX_EXP, Kernel{matrix_exp_fwd, matrix_exp_bwd, nullptr,
                                        nullptr, backward_reads_in0_only});
}

}  // namespace stanli
