// matrix_exp_multiply(A, B) = exp(A) B and scale_matrix_exp_multiply(t, A, B)
// = exp(tA) B in double. The forwards are Stan Math's prim functions, which
// use the Al-Mohy and Higham action of the exponential. Stan Math's reverse
// mode computes multiply(matrix_exp(tA), B) and differentiates that. Here the
// backward is the same derivative in closed form. With Y = exp(tA) B and
// seed Ybar:
//
//   Bbar = exp(tA)^T Ybar
//   Abar = t L(tA^T, Ybar B^T)
//   tbar = <A, L(tA^T, Ybar B^T)>
//
// where L(X, E) is the Frechet derivative of the exponential at X in the
// direction E. L(tA^T, E) is the top right block of the exponential of the
// block matrix [tA^T E; 0 tA^T] (Najfeld and Havel 1995; Higham, Functions
// of Matrices, 2008, theorem 3.6), as in matrix_exp's own backward
// (matrix_spectral.cpp). Its top left block is exp(tA)^T, which gives Bbar.
#include "library_double.hpp"

#include <stan/math/prim/fun/matrix_exp.hpp>
#include <stan/math/prim/fun/matrix_exp_multiply.hpp>
#include <stan/math/prim/fun/scale_matrix_exp_multiply.hpp>

#include <algorithm>
#include <cmath>

namespace stanli {
namespace {

using libdbl::MatD;

// Adds the adjoints of exp(tA) B to A, B and t. a_adj, b_adj and t_adj may
// each be null. idata = {A rows, A cols, B rows, B cols}.
void exp_multiply_bwd(KernelCtx& ctx, double t, int a_slot, int b_slot,
                      double* t_adj) {
  const int64_t n = ctx.idata[0], cols = ctx.idata[3];
  double* a_adj = ctx.in_adj[a_slot].data;
  double* b_adj = ctx.in_adj[b_slot].data;
  if (n == 0 || (!a_adj && !b_adj && !t_adj)) return;
  const libdbl::CMat A = libdbl::in_mat(ctx, a_slot, n, n);
  const libdbl::CMat B = libdbl::in_mat(ctx, b_slot, n, cols);
  const libdbl::CMat Y_adj = libdbl::seed_mat(ctx, 0, n, cols);
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  const size_t n2 = static_cast<size_t>(n * n);
  const size_t nc = static_cast<size_t>(n * cols);
  Eigen::Map<MatD> tAt(arena->alloc<double>(n2), n, n);
  tAt.noalias() = t * A.transpose();
  // Always compute Bbar = exp(tA)^T Ybar directly so overflow/underflow in
  // the 2n x 2n Frechet block exponential can never contaminate Bbar.
  if (b_adj)
    libdbl::adj_mat(ctx, b_slot, n, cols).noalias() +=
        stan::math::matrix_exp(tAt) * Y_adj;
  if ((!a_adj && !t_adj) || cols == 0) return;
  const double ymax = Y_adj.cwiseAbs().maxCoeff();
  const double bmax = B.cwiseAbs().maxCoeff();
  if ((ymax == 0.0 || bmax == 0.0) && tAt.allFinite()) return;
  Eigen::Map<MatD> E(arena->alloc<double>(n2), n, n);
  int total_exp = 0;
  if (ymax == 0.0 || bmax == 0.0) {
    E.setZero();
  } else if (std::isfinite(ymax) && std::isfinite(bmax)) {
    // Form E = Ybar B^T unscaled first so mixed-magnitude entries whose
    // product is already finite (e.g. [2^600, 2^-600] * [0, 2^600]^T = 1)
    // do not lose small entries to pre-scaling underflow. Only fall back to
    // separate power-of-two factor scaling when unscaled E overflows or
    // underflows near subnormal range.
    E.noalias() = Y_adj * B.transpose();
    double emax = E.cwiseAbs().maxCoeff();
    if (!E.allFinite() || emax < 1e-290) {
      const int e_y = std::clamp(std::ilogb(ymax), -1022, 1022);
      const int e_b = std::clamp(std::ilogb(bmax), -1022, 1022);
      // Materialize the scaled factors before multiplying so Eigen cannot fold
      // the two scalar factors together and form (Ybar * B^T) * (s_y * s_b).
      Eigen::Map<MatD> Ys(arena->alloc<double>(nc), n, cols);
      Eigen::Map<MatD> Bs(arena->alloc<double>(nc), cols, n);
      Ys.noalias() = Y_adj * std::ldexp(1.0, -e_y);
      Bs.noalias() = B.transpose() * std::ldexp(1.0, -e_b);
      E.noalias() = Ys * Bs;
      total_exp = e_y + e_b;
      emax = E.cwiseAbs().maxCoeff();
    }
    if (emax > 0.0 && std::isfinite(emax)) {
      const int e_e = std::clamp(std::ilogb(emax), -1022, 1022);
      E *= std::ldexp(1.0, -e_e);
      total_exp += e_e;
    }
  } else {
    E.noalias() = Y_adj * B.transpose();
  }
  Eigen::Map<MatD> block(
      arena->alloc_zero<double>(static_cast<size_t>(4 * n * n)), 2 * n, 2 * n);
  block.topLeftCorner(n, n) = tAt;
  block.bottomRightCorner(n, n) = tAt;
  block.topRightCorner(n, n) = E;
  const MatD X = stan::math::matrix_exp(block);
  const auto Ls = X.topRightCorner(n, n);
  if (a_adj) {
    if (std::isfinite(t)) {
      int e_t = 0;
      const double ts = std::frexp(t, &e_t);
      const int shift = total_exp + e_t;
      libdbl::adj_mat(ctx, a_slot, n, n) += Ls.unaryExpr(
          [ts, shift](double v) { return std::ldexp(ts * v, shift); });
    } else {
      libdbl::adj_mat(ctx, a_slot, n, n) +=
          t * Ls.unaryExpr(
                  [total_exp](double v) { return std::ldexp(v, total_exp); });
    }
  }
  if (t_adj) {
    const double amax = A.cwiseAbs().maxCoeff();
    if (amax > 0.0 && std::isfinite(amax)) {
      const int e_a = std::clamp(std::ilogb(amax), -1022, 1022);
      const double inv_a = std::ldexp(1.0, -e_a);
      *t_adj += std::ldexp((A * inv_a).cwiseProduct(Ls).sum(), total_exp + e_a);
    } else {
      *t_adj += std::ldexp(A.cwiseProduct(Ls).sum(), total_exp);
    }
  }
}

void matrix_exp_multiply_fwd(KernelCtx& ctx) {
  const int* d = ctx.idata;
  libdbl::store_out(
      ctx, 0,
      stan::math::matrix_exp_multiply(libdbl::in_mat(ctx, 0, d[0], d[1]),
                                      libdbl::in_mat(ctx, 1, d[2], d[3])));
}
void matrix_exp_multiply_bwd(KernelCtx& ctx) {
  exp_multiply_bwd(ctx, 1.0, 0, 1, nullptr);
}

void scale_matrix_exp_multiply_fwd(KernelCtx& ctx) {
  const int* d = ctx.idata;
  libdbl::store_out(ctx, 0,
                    stan::math::scale_matrix_exp_multiply(
                        ctx.in[0].data[0], libdbl::in_mat(ctx, 1, d[0], d[1]),
                        libdbl::in_mat(ctx, 2, d[2], d[3])));
}
void scale_matrix_exp_multiply_bwd(KernelCtx& ctx) {
  exp_multiply_bwd(ctx, ctx.in[0].data[0], 1, 2, ctx.in_adj[0].data);
}

}  // namespace

void register_library_matrix_exp_kernels() {
  register_kernel(
      OP_MATRIX_EXP_MULTIPLY,
      Kernel{matrix_exp_multiply_fwd, matrix_exp_multiply_bwd, nullptr});
  register_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY,
                  Kernel{scale_matrix_exp_multiply_fwd,
                         scale_matrix_exp_multiply_bwd, nullptr});
}

}  // namespace stanli
