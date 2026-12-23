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
      tmp.noalias() = inv_G.transpose() * inv_adj;
      G_adj.noalias() -= tmp * inv_G.transpose();
      return;
    }
    inv_G.noalias() = cod.pseudoInverse();
  } else if (m < n) {
    Eigen::Map<MatD> ggt(arena->alloc<double>(mm), m, m);
    ggt.noalias() = G * G.transpose();
    inv_G.noalias() = ggt.ldlt().solve(G).transpose();
  } else {
    Eigen::Map<MatD> gtg(arena->alloc<double>(nn), n, n);
    gtg.noalias() = G.transpose() * G;
    inv_G.noalias() = gtg.ldlt().solve(G.transpose());
  }
  // Materialize each product left-to-right (preserving the original grouping
  // so seed scaling happens before multiplying two inv_G factors) and sum
  // into a single delta before adding to G_adj (avoiding premature
  // cancellation against a pre-existing adjoint).
  Eigen::Map<MatD> t1a(arena->alloc<double>(mm), m, m);
  t1a.noalias() = inv_G.transpose() * inv_adj;
  Eigen::Map<MatD> term1(arena->alloc<double>(mn), m, n);
  term1.noalias() = -(t1a * inv_G.transpose());
  Eigen::Map<MatD> mg(arena->alloc<double>(mm), m, m);
  mg.noalias() = -(G * inv_G);
  mg.diagonal().array() += 1.0;
  Eigen::Map<MatD> t2a(arena->alloc<double>(mn), m, n);
  t2a.noalias() = mg * inv_adj.transpose();
  Eigen::Map<MatD> t2b(arena->alloc<double>(mm), m, m);
  t2b.noalias() = t2a * inv_G;
  Eigen::Map<MatD> term2(arena->alloc<double>(mn), m, n);
  term2.noalias() = t2b * inv_G.transpose();
  Eigen::Map<MatD> gm(arena->alloc<double>(nn), n, n);
  gm.noalias() = -(inv_G * G);
  gm.diagonal().array() += 1.0;
  Eigen::Map<MatD> t3a(arena->alloc<double>(mm), m, m);
  t3a.noalias() = inv_G.transpose() * inv_G;
  Eigen::Map<MatD> t3b(arena->alloc<double>(mn), m, n);
  t3b.noalias() = t3a * inv_adj.transpose();
  Eigen::Map<MatD> term3(arena->alloc<double>(mn), m, n);
  term3.noalias() = t3b * gm;
  Eigen::Map<MatD> delta(arena->alloc<double>(mn), m, n);
  delta.noalias() = term1 + term2;
  delta += term3;
  G_adj += delta;
}

}  // namespace

void register_library_ginv_kernels() {
  register_kernel(OP_GENERALIZED_INVERSE, Kernel{ginv_fwd, ginv_bwd, nullptr});
}

}  // namespace stanli
