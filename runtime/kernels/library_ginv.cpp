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
  MatD inv_G;
  if (m == n) {
    Eigen::CompleteOrthogonalDecomposition<MatD> cod =
        G.completeOrthogonalDecomposition();
    if (!(cod.rank() < m)) {
      inv_G = G.inverse();
      G_adj -= inv_G.transpose() * inv_adj * inv_G.transpose();
      return;
    }
    inv_G = cod.pseudoInverse();
  } else if (m < n) {
    inv_G = (G * G.transpose()).ldlt().solve(G).transpose();
  } else {
    inv_G = (G.transpose() * G).ldlt().solve(G.transpose());
  }
  // Materialize each product left-to-right (preserving the original grouping
  // so seed scaling happens before multiplying two inv_G factors) and sum
  // into a single delta before adding to G_adj (avoiding premature
  // cancellation against a pre-existing adjoint).
  const MatD t1a = inv_G.transpose() * inv_adj;
  const MatD term1 = -(t1a * inv_G.transpose());
  MatD mg = -(G * inv_G);
  mg.diagonal().array() += 1.0;
  const MatD t2a = mg * inv_adj.transpose();
  const MatD t2b = t2a * inv_G;
  const MatD term2 = t2b * inv_G.transpose();
  MatD gm = -(inv_G * G);
  gm.diagonal().array() += 1.0;
  const MatD t3a = inv_G.transpose() * inv_G;
  const MatD t3b = t3a * inv_adj.transpose();
  const MatD term3 = t3b * gm;
  MatD delta = term1 + term2;
  delta += term3;
  G_adj += delta;
}

}  // namespace

void register_library_ginv_kernels() {
  register_kernel(OP_GENERALIZED_INVERSE, Kernel{ginv_fwd, ginv_bwd, nullptr});
}

}  // namespace stanli
