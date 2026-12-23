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
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  const size_t p2 = static_cast<size_t>(p * p);
  const libdbl::CMat eigenvecs = libdbl::out_mat(ctx, 0, p, p);
  const libdbl::CMat eigenvals = libdbl::out_mat(ctx, p * p, p, 1);
  const libdbl::CMat eigenvecs_adj = libdbl::seed_mat(ctx, 0, p, p);
  const libdbl::CMat eigenvals_adj = libdbl::seed_mat(ctx, p * p, p, 1);
  Eigen::Map<MatD> tmp(arena->alloc<double>(p2), p, p);
  Eigen::Map<MatD> value_adj(arena->alloc<double>(p2), p, p);
  tmp.noalias() = eigenvecs * eigenvals_adj.col(0).asDiagonal();
  value_adj.noalias() = tmp * eigenvecs.transpose();
  Eigen::Map<MatD> f(arena->alloc<double>(p2), p, p);
  for (int64_t j = 0; j < p; ++j) {
    const double ej = eigenvals(j, 0);
    for (int64_t i = 0; i < p; ++i)
      f(i, j) = (i == j) ? 0.0 : 1.0 / (ej - eigenvals(i, 0));
  }
  Eigen::Map<MatD> eTe_adj(arena->alloc<double>(p2), p, p);
  eTe_adj.noalias() = eigenvecs.transpose() * eigenvecs_adj;
  tmp.noalias() = eigenvecs * f.cwiseProduct(eTe_adj);
  Eigen::Map<MatD> vector_adj(arena->alloc<double>(p2), p, p);
  vector_adj.noalias() = tmp * eigenvecs.transpose();
  libdbl::adj_mat(ctx, 0, p, p) += value_adj + vector_adj;
}

// Output: U (m x k), the singular values (k), V (n x k), with k = min(m, n).
// idata = {m, n}.
void svd_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  const libdbl::CMat a = libdbl::in_mat(ctx, 0, m, n);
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
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  const size_t ksz = static_cast<size_t>(k);
  const size_t k2sz = static_cast<size_t>(k * k);
  const size_t m2sz = static_cast<size_t>(m * m);
  const size_t n2sz = static_cast<size_t>(n * n);
  const size_t mksz = static_cast<size_t>(m * k);
  const size_t nksz = static_cast<size_t>(n * k);
  const size_t mnsz = static_cast<size_t>(m * n);
  Eigen::Map<MatD> Fp(arena->alloc<double>(k2sz), k, k);
  Eigen::Map<MatD> Fm(arena->alloc<double>(k2sz), k, k);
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
  Eigen::Map<MatD> UUadjT(arena->alloc<double>(k2sz), k, k);
  UUadjT.noalias() = U.transpose() * U_adj;
  Eigen::Map<MatD> u_skew(arena->alloc<double>(k2sz), k, k);
  u_skew.noalias() =
      (Fp.array() * (UUadjT - UUadjT.transpose()).array()).matrix();
  Eigen::Map<MatD> Im_UUt(arena->alloc<double>(m2sz), m, m);
  Im_UUt.noalias() = -(U * U.transpose());
  Im_UUt.diagonal().array() += 1.0;
  Eigen::Map<MatD> tmp_mk(arena->alloc<double>(mksz), m, k);
  tmp_mk.noalias() = (0.5 * U) * u_skew;
  Eigen::Map<MatD> u_adj(arena->alloc<double>(mnsz), m, n);
  u_adj.noalias() = tmp_mk * V.transpose();
  Eigen::Map<Eigen::VectorXd> d_inv_vec(arena->alloc<double>(ksz), k);
  d_inv_vec = d.col(0).cwiseInverse();
  const auto d_inv = d_inv_vec.asDiagonal();
  tmp_mk.noalias() = Im_UUt * U_adj;
  Eigen::Map<MatD> tmp_mk2(arena->alloc<double>(mksz), m, k);
  tmp_mk2.noalias() = tmp_mk * d_inv;
  Eigen::Map<MatD> u_adj_2(arena->alloc<double>(mnsz), m, n);
  u_adj_2.noalias() = tmp_mk2 * V.transpose();
  u_adj += u_adj_2;
  tmp_mk.noalias() = U * d_adj.col(0).asDiagonal();
  Eigen::Map<MatD> s_adj(arena->alloc<double>(mnsz), m, n);
  s_adj.noalias() = tmp_mk * V.transpose();
  Eigen::Map<MatD> VTVadj(arena->alloc<double>(k2sz), k, k);
  VTVadj.noalias() = V.transpose() * V_adj;
  Eigen::Map<MatD> v_skew(arena->alloc<double>(k2sz), k, k);
  v_skew.noalias() =
      (Fm.array() * (VTVadj - VTVadj.transpose()).array()).matrix();
  Eigen::Map<MatD> In_VVt(arena->alloc<double>(n2sz), n, n);
  In_VVt.noalias() = -(V * V.transpose());
  In_VVt.diagonal().array() += 1.0;
  tmp_mk.noalias() = (0.5 * U) * v_skew;
  Eigen::Map<MatD> v_adj(arena->alloc<double>(mnsz), m, n);
  v_adj.noalias() = tmp_mk * V.transpose();
  Eigen::Map<MatD> tmp_kn(arena->alloc<double>(nksz), k, n);
  tmp_mk.noalias() = U * d_inv;
  tmp_kn.noalias() = V_adj.transpose() * In_VVt;
  Eigen::Map<MatD> v_adj_2(arena->alloc<double>(mnsz), m, n);
  v_adj_2.noalias() = tmp_mk * tmp_kn;
  v_adj += v_adj_2;
  Eigen::Map<MatD> delta(arena->alloc<double>(mnsz), m, n);
  delta.noalias() = u_adj + s_adj;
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
