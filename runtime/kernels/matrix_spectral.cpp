// The symmetric eigendecomposition and matrix_exp, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/eigenvalues_sym.hpp>
#include <stan/math/prim/fun/matrix_exp.hpp>
#include <stan/math/rev/fun/eigenvalues_sym.hpp>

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
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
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
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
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
  Eigen::MatrixXd f = (1 / (eigenvals.rowwise().replicate(n).transpose() -
                            eigenvals.rowwise().replicate(n))
                               .array());
  f.diagonal().setZero();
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
  MapM(ctx.out.data, n, n) =
      stan::math::matrix_exp(CMapM(ctx.in[0].data, n, n));
}
void matrix_exp_bwd_n(KernelCtx& ctx, int64_t n) {
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM a(ctx.in[0].data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  const MatD at = a.transpose();
  const double gmax = g.cwiseAbs().maxCoeff();
  // Exact power-of-2 scaling avoids both overflow of gnorm (1e308) and
  // underflow of scale = gnorm / anorm (1e-308 / 1e20) with 0 ULP rounding.
  double scale = 1.0;
  if (gmax > 0.0 && std::isfinite(gmax)) {
    const int exp_g = std::ilogb(gmax);
    scale = std::ldexp(1.0, std::clamp(exp_g, -1000, 1000));
  }
  MatD block = MatD::Zero(2 * n, 2 * n);
  block.topLeftCorner(n, n) = at;
  block.bottomRightCorner(n, n) = at;
  block.topRightCorner(n, n) = g / scale;
  const MatD e = stan::math::matrix_exp(block);
  MapM(ctx.in_adj[0].data, n, n) += e.topRightCorner(n, n) * scale;
}
void matrix_exp_bwd(KernelCtx& ctx) { matrix_exp_bwd_n(ctx, ctx.idata[0]); }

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
