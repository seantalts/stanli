// generalized_inverse(G) in double. The forward is Stan Math's prim function.
// The backward is the pullback of Stan Math's reverse mode, with the same
// three branches:
//
// - square G of full rank (by the rank of its complete orthogonal
//   decomposition): the inverse, with the inverse's pullback;
// - square G of lower rank: the pseudoinverse from that decomposition;
// - G with fewer rows than columns, or more: the pseudoinverse from LDLT
//   of G G^T or G^T G.
//
// The last two take the Golub-Pereyra pullback (Golub and Pereyra, "The
// Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems
// Whose Variables Separate", SIAM J. Numer. Anal. 10(2), 1973), in the form
// that Stan Math's reverse pass writes it.
#include "library_double.hpp"

#include <stanli/eigen_instances.hpp>

#include <stan/math/prim/fun/generalized_inverse.hpp>

namespace stanli {
namespace {

void ginv_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  libdbl::store_out(
      ctx, 0, stan::math::generalized_inverse(libdbl::in_mat(ctx, 0, m, n)));
}

void ginv_bwd(KernelCtx& ctx) {
  using libdbl::MatD;
  if (!ctx.in_adj[0].data) return;
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  if (m * n == 0) return;
  const libdbl::CMat G = libdbl::in_mat(ctx, 0, m, n);
  // The seed of inv(G), which is n x m.
  const libdbl::CMat inv_adj = libdbl::seed_mat(ctx, 0, n, m);
  libdbl::AdjMat G_adj = libdbl::adj_mat(ctx, 0, m, n);
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  const size_t mn = static_cast<size_t>(m * n);
  const size_t mm = static_cast<size_t>(m * m);
  const size_t nn = static_cast<size_t>(n * n);
  Eigen::Map<MatD> inv_G(arena->alloc<double>(mn), n, m);
  if (m == n) {
    Eigen::CompleteOrthogonalDecomposition<MatD> cod =
        G.completeOrthogonalDecomposition();
    if (!(cod.rank() < m)) {
      inv_G.noalias() = G.inverse();
      Eigen::Map<MatD> tmp(arena->alloc<double>(mm), m, m);
      eigen_dgemm_into(tmp.data(), m, m, n, inv_G.data(), n, true,
                       inv_adj.data(), n, false, 1.0, 0.0);
      eigen_dgemm_into(G_adj.data(), m, n, m, tmp.data(), m, false,
                       inv_G.data(), n, true, -1.0, 1.0);
      return;
    }
    inv_G.noalias() = cod.pseudoInverse();
  } else if (m < n) {
    Eigen::Map<MatD> ggt(arena->alloc<double>(mm), m, m);
    eigen_dgemm_into(ggt.data(), m, m, n, G.data(), m, false, G.data(), m, true,
                     1.0, 0.0);
    inv_G.noalias() = ggt.ldlt().solve(G).transpose();
  } else {
    Eigen::Map<MatD> gtg(arena->alloc<double>(nn), n, n);
    eigen_dgemm_into(gtg.data(), n, n, m, G.data(), m, true, G.data(), m, false,
                     1.0, 0.0);
    inv_G.noalias() = gtg.ldlt().solve(G.transpose());
  }
  // Materialize each product left-to-right (preserving the original grouping
  // so seed scaling happens before multiplying two inv_G factors) and sum
  // into a single delta before adding to G_adj (avoiding premature
  // cancellation against a pre-existing adjoint).
  Eigen::Map<MatD> t1a(arena->alloc<double>(mm), m, m);
  eigen_dgemm_into(t1a.data(), m, m, n, inv_G.data(), n, true, inv_adj.data(),
                   n, false, 1.0, 0.0);
  Eigen::Map<MatD> term1(arena->alloc<double>(mn), m, n);
  eigen_dgemm_into(term1.data(), m, n, m, t1a.data(), m, false, inv_G.data(), n,
                   true, -1.0, 0.0);
  Eigen::Map<MatD> mg(arena->alloc<double>(mm), m, m);
  eigen_dgemm_into(mg.data(), m, m, n, G.data(), m, false, inv_G.data(), n,
                   false, -1.0, 0.0);
  mg.diagonal().array() += 1.0;
  Eigen::Map<MatD> t2a(arena->alloc<double>(mn), m, n);
  eigen_dgemm_into(t2a.data(), m, n, m, mg.data(), m, false, inv_adj.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<MatD> t2b(arena->alloc<double>(mm), m, m);
  eigen_dgemm_into(t2b.data(), m, m, n, t2a.data(), m, false, inv_G.data(), n,
                   false, 1.0, 0.0);
  Eigen::Map<MatD> term2(arena->alloc<double>(mn), m, n);
  eigen_dgemm_into(term2.data(), m, n, m, t2b.data(), m, false, inv_G.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<MatD> gm(arena->alloc<double>(nn), n, n);
  eigen_dgemm_into(gm.data(), n, n, m, inv_G.data(), n, false, G.data(), m,
                   false, -1.0, 0.0);
  gm.diagonal().array() += 1.0;
  Eigen::Map<MatD> t3a(arena->alloc<double>(mm), m, m);
  eigen_dgemm_into(t3a.data(), m, m, n, inv_G.data(), n, true, inv_G.data(), n,
                   false, 1.0, 0.0);
  Eigen::Map<MatD> t3b(arena->alloc<double>(mn), m, n);
  eigen_dgemm_into(t3b.data(), m, n, m, t3a.data(), m, false, inv_adj.data(), n,
                   true, 1.0, 0.0);
  Eigen::Map<MatD> term3(arena->alloc<double>(mn), m, n);
  eigen_dgemm_into(term3.data(), m, n, n, t3b.data(), m, false, gm.data(), n,
                   false, 1.0, 0.0);
  double* ga = G_adj.data();
  const double* t1 = term1.data();
  const double* t2 = term2.data();
  const double* t3 = term3.data();
  for (size_t i = 0; i < mn; ++i) ga[i] += (t1[i] + t2[i]) + t3[i];
}

}  // namespace

void register_library_ginv_kernels() {
  register_kernel(OP_GENERALIZED_INVERSE, Kernel{ginv_fwd, ginv_bwd, nullptr});
}

}  // namespace stanli
