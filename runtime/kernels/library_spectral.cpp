// eigendecompose_sym and svd in double. The forwards are Stan Math's prim
// functions: Eigen's SelfAdjointEigenSolver, and JacobiSVD with thin U and
// V, which are also what Stan Math's reverse mode decomposes with. The
// backwards are the pullbacks that Stan Math's reverse pass applies,
// expression for expression, using the factors from the output.
//
// Repeated eigenvalues or singular values divide by zero, as they do in
// Stan Math, and give the same non-finite adjoints.
#include "library_double.hpp"

#include <stan/math/prim/fun/eigendecompose_sym.hpp>
#include <stan/math/prim/fun/svd.hpp>

#include <algorithm>
#include <limits>

namespace stanli {
namespace {

using libdbl::MatD;

// Output: the eigenvectors (n x n), then the eigenvalues (n). idata = {n, n}.
void eigendecompose_sym_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const auto parts =
      stan::math::eigendecompose_sym(libdbl::in_mat(ctx, 0, n, ctx.idata[1]));
  libdbl::store_out(ctx, 0, std::get<0>(parts));
  libdbl::store_out(ctx, std::get<0>(parts).size(), std::get<1>(parts));
}
void eigendecompose_sym_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t p = ctx.idata[0];
  if (p == 0) return;
  const libdbl::CMat eigenvecs = libdbl::out_mat(ctx, 0, p, p);
  const libdbl::CMat eigenvals = libdbl::out_mat(ctx, p * p, p, 1);
  const libdbl::CMat eigenvecs_adj = libdbl::seed_mat(ctx, 0, p, p);
  const libdbl::CMat eigenvals_adj = libdbl::seed_mat(ctx, p * p, p, 1);
  const MatD value_adj =
      eigenvecs * eigenvals_adj.col(0).asDiagonal() * eigenvecs.transpose();
  MatD diffs = eigenvals.rowwise().replicate(p).transpose() -
               eigenvals.rowwise().replicate(p);
  MatD f = (1.0 / diffs.array()).matrix();
  f.diagonal().setZero();
  const MatD eTe_adj = eigenvecs.transpose() * eigenvecs_adj;
  const MatD scaled = f.cwiseProduct(eTe_adj);
  const MatD vector_adj = eigenvecs * scaled * eigenvecs.transpose();
  libdbl::adj_mat(ctx, 0, p, p) += value_adj + vector_adj;
}

// Output: U (m x k), the singular values (k), V (n x k), with k = min(m, n).
// idata = {m, n}.
void svd_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  const MatD a = libdbl::in_mat(ctx, 0, m, n);
  if (!a.allFinite()) {
    // Eigen's JacobiSVD returns early on non-finite input without initializing
    // matrixU()/matrixV(); fill deterministic NaNs instead of reading UB.
    const int64_t k = std::min(m, n);
    const int64_t total = m * k + k + n * k;
    std::fill_n(ctx.out.data, total, std::numeric_limits<double>::quiet_NaN());
    return;
  }
  const auto parts = stan::math::svd(a);
  int64_t offset = 0;
  libdbl::store_out(ctx, offset, std::get<0>(parts));
  offset += std::get<0>(parts).size();
  libdbl::store_out(ctx, offset, std::get<1>(parts));
  offset += std::get<1>(parts).size();
  libdbl::store_out(ctx, offset, std::get<2>(parts));
}
void svd_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  if (m * n == 0) return;
  const int64_t k = std::min(m, n);
  const libdbl::CMat U = libdbl::out_mat(ctx, 0, m, k);
  const libdbl::CMat d = libdbl::out_mat(ctx, m * k, k, 1);
  const libdbl::CMat V = libdbl::out_mat(ctx, m * k + k, n, k);
  const libdbl::CMat U_adj = libdbl::seed_mat(ctx, 0, m, k);
  const libdbl::CMat d_adj = libdbl::seed_mat(ctx, m * k, k, 1);
  const libdbl::CMat V_adj = libdbl::seed_mat(ctx, m * k + k, n, k);
  MatD Fp(k, k), Fm(k, k);
  for (int64_t i = 0; i < k; i++) {
    for (int64_t j = 0; j < k; j++) {
      const double a = 1.0 / (d(j) - d(i));
      const double b = 1.0 / (d(i) + d(j));
      Fp(i, j) = a + b;
      Fm(i, j) = a - b;
    }
  }
  Fp.diagonal().setZero();
  Fm.diagonal().setZero();
  const MatD UUadjT = U.transpose() * U_adj;
  const MatD u_skew =
      (Fp.array() * (UUadjT - UUadjT.transpose()).array()).matrix();
  MatD Im_UUt = -(U * U.transpose());
  Im_UUt.diagonal().array() += 1.0;
  const MatD u_adj_1 = (0.5 * U) * u_skew * V.transpose();
  const Eigen::VectorXd d_inv_vec = d.col(0).cwiseInverse();
  const auto d_inv = d_inv_vec.asDiagonal();
  const MatD u_adj_2 = Im_UUt * U_adj * d_inv * V.transpose();
  const MatD s_adj = U * d_adj.col(0).asDiagonal() * V.transpose();
  const MatD VTVadj = V.transpose() * V_adj;
  const MatD v_skew =
      (Fm.array() * (VTVadj - VTVadj.transpose()).array()).matrix();
  MatD In_VVt = -(V * V.transpose());
  In_VVt.diagonal().array() += 1.0;
  const MatD v_adj_1 = (0.5 * U) * v_skew * V.transpose();
  const MatD v_adj_2 = U * d_inv * V_adj.transpose() * In_VVt;
  MatD u_adj = u_adj_1;
  u_adj += u_adj_2;
  MatD v_adj = v_adj_1;
  v_adj += v_adj_2;
  MatD delta = u_adj + s_adj;
  delta += v_adj;
  libdbl::adj_mat(ctx, 0, m, n) += delta;
}

}  // namespace

void register_library_spectral_kernels() {
  register_kernel(
      OP_EIGENDECOMPOSE_SYM,
      Kernel{eigendecompose_sym_fwd, eigendecompose_sym_bwd, nullptr});
  register_kernel(OP_SVD, Kernel{svd_fwd, svd_bwd, nullptr});
}

}  // namespace stanli
