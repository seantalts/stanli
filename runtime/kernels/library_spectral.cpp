// eigendecompose_sym and svd in double. The forwards are Stan Math's prim
// functions: Eigen's SelfAdjointEigenSolver, and JacobiSVD with thin U and
// V, which are also what Stan Math's reverse mode decomposes with. The
// backwards are the pullbacks that Stan Math's reverse pass applies,
// expression for expression, using the factors from the output.
//
// Repeated eigenvalues or singular values divide by zero, as they do in
// Stan Math, and give the same non-finite adjoints.
#include "library_double.hpp"

#include <stanli/eigen_instances.hpp>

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
  for (int64_t j = 0; j < p; ++j) {
    const double s = eigenvals_adj(j, 0);
    double* dst = tmp.data() + j * p;
    const double* src = eigenvecs.data() + j * p;
    for (int64_t i = 0; i < p; ++i) dst[i] = src[i] * s;
  }
  eigen_dgemm_into(value_adj.data(), p, p, p, tmp.data(), p, false,
                   eigenvecs.data(), p, true, 1.0, 0.0);
  Eigen::Map<MatD> f(arena->alloc<double>(p2), p, p);
  for (int64_t j = 0; j < p; ++j) {
    const double ej = eigenvals(j, 0);
    for (int64_t i = 0; i < p; ++i)
      f(i, j) = (i == j) ? 0.0 : 1.0 / (ej - eigenvals(i, 0));
  }
  Eigen::Map<MatD> eTe_adj(arena->alloc<double>(p2), p, p);
  eigen_dgemm_into(eTe_adj.data(), p, p, p, eigenvecs.data(), p, true,
                   eigenvecs_adj.data(), p, false, 1.0, 0.0);
  for (size_t i = 0; i < p2; ++i) f.data()[i] *= eTe_adj.data()[i];
  eigen_dgemm_into(tmp.data(), p, p, p, eigenvecs.data(), p, false, f.data(), p,
                   false, 1.0, 0.0);
  Eigen::Map<MatD> vector_adj(arena->alloc<double>(p2), p, p);
  eigen_dgemm_into(vector_adj.data(), p, p, p, tmp.data(), p, false,
                   eigenvecs.data(), p, true, 1.0, 0.0);
  double* out_adj = ctx.in_adj[0].data;
  const double* va = value_adj.data();
  const double* vca = vector_adj.data();
  for (size_t i = 0; i < p2; ++i) out_adj[i] += va[i] + vca[i];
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
  eigen_dgemm_into(UUadjT.data(), k, k, m, U.data(), m, true, U_adj.data(), m,
                   false, 1.0, 0.0);
  Eigen::Map<MatD> u_skew(arena->alloc<double>(k2sz), k, k);
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = 0; i < k; ++i)
      u_skew(i, j) = Fp(i, j) * (UUadjT(i, j) - UUadjT(j, i));
  Eigen::Map<MatD> Im_UUt(arena->alloc<double>(m2sz), m, m);
  eigen_dgemm_into(Im_UUt.data(), m, m, k, U.data(), m, false, U.data(), m,
                   true, -1.0, 0.0);
  Im_UUt.diagonal().array() += 1.0;
  Eigen::Map<MatD> tmp_mk(arena->alloc<double>(mksz), m, k);
  eigen_dgemm_into(tmp_mk.data(), m, k, k, U.data(), m, false, u_skew.data(), k,
                   false, 0.5, 0.0);
  Eigen::Map<MatD> u_adj(arena->alloc<double>(mnsz), m, n);
  eigen_dgemm_into(u_adj.data(), m, n, k, tmp_mk.data(), m, false, V.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<Eigen::VectorXd> d_inv_vec(arena->alloc<double>(ksz), k);
  d_inv_vec = d.col(0).cwiseInverse();
  eigen_dgemm_into(tmp_mk.data(), m, k, m, Im_UUt.data(), m, false,
                   U_adj.data(), m, false, 1.0, 0.0);
  Eigen::Map<MatD> tmp_mk2(arena->alloc<double>(mksz), m, k);
  for (int64_t j = 0; j < k; ++j) {
    const double s = d_inv_vec(j);
    double* dst = tmp_mk2.data() + j * m;
    const double* src = tmp_mk.data() + j * m;
    for (int64_t i = 0; i < m; ++i) dst[i] = src[i] * s;
  }
  Eigen::Map<MatD> u_adj_2(arena->alloc<double>(mnsz), m, n);
  eigen_dgemm_into(u_adj_2.data(), m, n, k, tmp_mk2.data(), m, false, V.data(),
                   n, true, 1.0, 0.0);
  for (size_t i = 0; i < mnsz; ++i) u_adj.data()[i] += u_adj_2.data()[i];
  for (int64_t j = 0; j < k; ++j) {
    const double s = d_adj(j, 0);
    double* dst = tmp_mk.data() + j * m;
    const double* src = U.data() + j * m;
    for (int64_t i = 0; i < m; ++i) dst[i] = src[i] * s;
  }
  Eigen::Map<MatD> s_adj(arena->alloc<double>(mnsz), m, n);
  eigen_dgemm_into(s_adj.data(), m, n, k, tmp_mk.data(), m, false, V.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<MatD> VTVadj(arena->alloc<double>(k2sz), k, k);
  eigen_dgemm_into(VTVadj.data(), k, k, n, V.data(), n, true, V_adj.data(), n,
                   false, 1.0, 0.0);
  Eigen::Map<MatD> v_skew(arena->alloc<double>(k2sz), k, k);
  for (int64_t j = 0; j < k; ++j)
    for (int64_t i = 0; i < k; ++i)
      v_skew(i, j) = Fm(i, j) * (VTVadj(i, j) - VTVadj(j, i));
  Eigen::Map<MatD> In_VVt(arena->alloc<double>(n2sz), n, n);
  eigen_dgemm_into(In_VVt.data(), n, n, k, V.data(), n, false, V.data(), n,
                   true, -1.0, 0.0);
  In_VVt.diagonal().array() += 1.0;
  eigen_dgemm_into(tmp_mk.data(), m, k, k, U.data(), m, false, v_skew.data(), k,
                   false, 0.5, 0.0);
  Eigen::Map<MatD> v_adj(arena->alloc<double>(mnsz), m, n);
  eigen_dgemm_into(v_adj.data(), m, n, k, tmp_mk.data(), m, false, V.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<MatD> tmp_mn(arena->alloc<double>(mnsz), m, n);
  for (int64_t j = 0; j < k; ++j) {
    const double s = d_inv_vec(j);
    double* dst = tmp_mk.data() + j * m;
    const double* src = U.data() + j * m;
    for (int64_t i = 0; i < m; ++i) dst[i] = src[i] * s;
  }
  eigen_dgemm_into(tmp_mn.data(), m, n, k, tmp_mk.data(), m, false,
                   V_adj.data(), n, true, 1.0, 0.0);
  Eigen::Map<MatD> v_adj_2(arena->alloc<double>(mnsz), m, n);
  eigen_dgemm_into(v_adj_2.data(), m, n, n, tmp_mn.data(), m, false,
                   In_VVt.data(), n, false, 1.0, 0.0);
  double* out_adj = ctx.in_adj[0].data;
  for (size_t i = 0; i < mnsz; ++i) {
    const double va = v_adj.data()[i] + v_adj_2.data()[i];
    out_adj[i] += (u_adj.data()[i] + s_adj.data()[i]) + va;
  }
}

}  // namespace

void register_library_spectral_kernels() {
  register_kernel(
      OP_EIGENDECOMPOSE_SYM,
      Kernel{eigendecompose_sym_fwd, eigendecompose_sym_bwd, nullptr});
  register_kernel(OP_SVD, Kernel{svd_fwd, svd_bwd, nullptr});
}

}  // namespace stanli
