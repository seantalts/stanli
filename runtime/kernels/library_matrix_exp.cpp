// matrix_exp_multiply(A, B) = exp(A) B and scale_matrix_exp_multiply(t, A, B)
// = exp(tA) B in double. For small matrices with safe norms, the forwards use
// the shared scratch-backed matrix_exp_eval (matrix_exp_impl.hpp); otherwise
// they delegate to Stan Math's prim Al-Mohy and Higham action. In reverse,
// with Y = exp(tA) B and seed Ybar:
//
//   Bbar = exp(tA)^T Ybar
//   Abar = t L(tA^T, Ybar B^T)
//   tbar = <A, L(tA^T, Ybar B^T)>
//
// where L(X, E) is the Frechet derivative of the exponential at X in the
// direction E. Since <Ybar, (D exp(X)[dX]) B> = <D exp(X)^*[Ybar B^T], dX>,
// L(tA^T, E) is computed directly via matrix_exp_pullback(arena, tA, E, Ls)
// instead of exponentiating the 2n x 2n block matrix [tA^T E; 0 tA^T].
#include "library_double.hpp"
#include "matrix_exp_impl.hpp"

#include <stanli/eigen_instances.hpp>

#include <stan/math/prim/fun/matrix_exp_multiply.hpp>
#include <stan/math/prim/fun/scale_matrix_exp_multiply.hpp>

#include <algorithm>
#include <cmath>

namespace stanli {
namespace {

using libdbl::MatD;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;

constexpr int64_t kExpMulPadeMax = 64;
constexpr int64_t kExpMulUncachedPadeMax = 128;

int64_t exp_mul_scratch(const KernelShape& shape) {
  if (shape.n_idata < 4 || shape.idata == nullptr) return 0;
  const int64_t n = shape.idata[0];
  if (n <= 0 || n > kExpMulPadeMax || shape.idata[1] != n ||
      shape.idata[2] != n || shape.idata[3] <= 0)
    return 0;
  // [valid_flag, exp(tA) (n x n column-major)]
  return 1 + n * n;
}

inline void reset_exp_mul_scratch(KernelCtx& ctx, int64_t n) {
  if (ctx.scratch != nullptr && n > 0 && n <= kExpMulPadeMax)
    ctx.scratch[0] = 0.0;
}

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
  const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t nc = static_cast<size_t>(n) * static_cast<size_t>(cols);
  Eigen::Map<MatD> tA(arena->alloc<double>(n2), n, n);
  tA.noalias() = t * A;
  // Compute Bbar = exp(tA)^T Ybar directly from the forward scratch cache when
  // available, avoiding a redundant dense exp(tA^T) evaluation. Otherwise fall
  // back to matrix_exp_eval(tA^T) so overflow or underflow in E = Ybar B^T
  // never contaminates Bbar.
  if (b_adj) {
    MapM b_tmp(arena->alloc<double>(nc), n, cols);
    if (ctx.scratch != nullptr && n <= kExpMulPadeMax &&
        ctx.scratch[0] == 1.0) {
      eigen_dgemm_into(b_tmp.data(), n, cols, n, ctx.scratch + 1, n, true,
                       Y_adj.data(), n, false, 1.0, 0.0);
    } else {
      MapM tAt(arena->alloc<double>(n2), n, n);
      tAt.noalias() = tA.transpose();
      MapM exp_tAt(arena->alloc<double>(n2), n, n);
      matrix_exp_eval(arena, CMapM(tAt.data(), n, n), exp_tAt);
      eigen_dgemm_into(b_tmp.data(), n, cols, n, exp_tAt.data(), n, false,
                       Y_adj.data(), n, false, 1.0, 0.0);
    }
    libdbl::adj_mat(ctx, b_slot, n, cols) += b_tmp;
  }
  if ((!a_adj && !t_adj) || cols == 0) return;
  const double ymax = Y_adj.cwiseAbs().maxCoeff();
  const double bmax = B.cwiseAbs().maxCoeff();
  if ((ymax == 0.0 || bmax == 0.0) && tA.allFinite()) return;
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
    eigen_dgemm_into(E.data(), n, n, cols, Y_adj.data(), n, false, B.data(), n,
                     true, 1.0, 0.0);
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
      eigen_dgemm_into(E.data(), n, n, cols, Ys.data(), n, false, Bs.data(),
                       cols, false, 1.0, 0.0);
      total_exp = e_y + e_b;
      emax = E.cwiseAbs().maxCoeff();
    }
    if (emax > 0.0 && std::isfinite(emax)) {
      const int e_e = std::clamp(std::ilogb(emax), -1022, 1022);
      E *= std::ldexp(1.0, -e_e);
      total_exp += e_e;
    }
  } else {
    eigen_dgemm_into(E.data(), n, n, cols, Y_adj.data(), n, false, B.data(), n,
                     true, 1.0, 0.0);
  }
  MapM Ls(arena->alloc_zero<double>(n2), n, n);
  matrix_exp_pullback(arena, CMapM(tA.data(), n, n), CMapM(E.data(), n, n), Ls);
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

// Bound where exp(M) cannot overflow to Inf or underflow to 0 against
// extreme-magnitude B (e.g. diag(-750, 0) * [1e300, 0]').
inline bool exp_norm_safe(const CMapM& m) {
  const double l1norm = m.cwiseAbs().colwise().sum().maxCoeff();
  const double linfnorm = m.cwiseAbs().rowwise().sum().maxCoeff();
  return std::isfinite(l1norm) && l1norm <= 350.0 && std::isfinite(linfnorm) &&
         linfnorm <= 350.0;
}

void matrix_exp_multiply_fwd(KernelCtx& ctx) {
  const int* d = ctx.idata;
  const int64_t n = d[0], cols = d[3];
  reset_exp_mul_scratch(ctx, n);
  if (n > 0 && d[0] == d[1] && d[2] == n && cols > 0) {
    const CMapM A(ctx.in[0].data, n, n);
    // Stan Math's matrix_exp_action_handler::set_approx_order converts NaN or
    // +Inf cost to INT_MIN and divides by m == 0 (SIGFPE on x86-64).
    if (!A.allFinite()) {
      std::fill_n(ctx.out.data, n * cols,
                  std::numeric_limits<double>::quiet_NaN());
      return;
    }
    if (n <= kExpMulUncachedPadeMax && exp_norm_safe(A)) {
      ScratchMark scratch(ctx_scratch(ctx));
      ScratchArena* arena = scratch.arena();
      const CMapM B(ctx.in[1].data, n, cols);
      const bool save_exp =
          ctx.scratch != nullptr && n <= kExpMulPadeMax && !values_only(ctx);
      double* exp_buf = save_exp
                            ? (ctx.scratch + 1)
                            : arena->alloc<double>(static_cast<size_t>(n * n));
      MapM expA(exp_buf, n, n);
      matrix_exp_eval(arena, A, expA);
      if (expA.allFinite()) {
        MapM out(ctx.out.data, n, cols);
        eigen_dgemm_into(ctx.out.data, n, cols, n, expA.data(), n, false,
                         B.data(), n, false, 1.0, 0.0);
        if (out.allFinite()) {
          if (save_exp) ctx.scratch[0] = 1.0;
          return;
        }
      }
    }
  }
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
  const double t = ctx.in[0].data[0];
  const int64_t n = d[0], cols = d[3];
  reset_exp_mul_scratch(ctx, n);
  if (n > 0 && d[0] == d[1] && d[2] == n && cols > 0) {
    const CMapM A(ctx.in[1].data, n, n);
    // Keep t == 0 and infinite scalar t delegating to Stan Math (both bypass
    // set_approx_order()'s INT_MIN / 0 SIGFPE), while guarding non-zero finite
    // t with non-finite A.
    if (t != 0.0 && !A.allFinite()) {
      std::fill_n(ctx.out.data, n * cols,
                  std::numeric_limits<double>::quiet_NaN());
      return;
    }
    if (std::isfinite(t) && n <= kExpMulUncachedPadeMax) {
      ScratchMark scratch(ctx_scratch(ctx));
      ScratchArena* arena = scratch.arena();
      const size_t n2 = static_cast<size_t>(n * n);
      MapM tA(arena->alloc<double>(n2), n, n);
      tA.noalias() = t * A;
      const CMapM tA_c(tA.data(), n, n);
      if (exp_norm_safe(tA_c)) {
        const bool save_exp =
            ctx.scratch != nullptr && n <= kExpMulPadeMax && !values_only(ctx);
        double* exp_buf =
            save_exp ? (ctx.scratch + 1) : arena->alloc<double>(n2);
        MapM exptA(exp_buf, n, n);
        matrix_exp_eval(arena, tA_c, exptA);
        if (exptA.allFinite()) {
          MapM out(ctx.out.data, n, cols);
          eigen_dgemm_into(ctx.out.data, n, cols, n, exptA.data(), n, false,
                           ctx.in[2].data, n, false, 1.0, 0.0);
          if (out.allFinite()) {
            if (save_exp) ctx.scratch[0] = 1.0;
            return;
          }
        }
      }
    }
  }
  libdbl::store_out(ctx, 0,
                    stan::math::scale_matrix_exp_multiply(
                        t, libdbl::in_mat(ctx, 1, d[0], d[1]),
                        libdbl::in_mat(ctx, 2, d[2], d[3])));
}
void scale_matrix_exp_multiply_bwd(KernelCtx& ctx) {
  exp_multiply_bwd(ctx, ctx.in[0].data[0], 1, 2, ctx.in_adj[0].data);
}

}  // namespace

void register_library_matrix_exp_kernels() {
  register_kernel(OP_MATRIX_EXP_MULTIPLY,
                  Kernel{matrix_exp_multiply_fwd, matrix_exp_multiply_bwd,
                         exp_mul_scratch});
  register_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY,
                  Kernel{scale_matrix_exp_multiply_fwd,
                         scale_matrix_exp_multiply_bwd, exp_mul_scratch});
}

}  // namespace stanli
