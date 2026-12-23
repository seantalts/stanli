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
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;

constexpr int64_t kScratchExpMaxDim = 32;

// Scratch-backed in-place PartialPivLU for column-major m x m matrices.
void exp_lu_factor(double* lu, int64_t m, int64_t* piv) {
  for (int64_t k = 0; k < m; ++k) {
    int64_t pivot = k;
    double max_val = std::abs(lu[k + k * m]);
    for (int64_t i = k + 1; i < m; ++i) {
      const double v = std::abs(lu[i + k * m]);
      if (v > max_val) {
        max_val = v;
        pivot = i;
      }
    }
    piv[k] = pivot;
    if (pivot != k) {
      for (int64_t j = 0; j < m; ++j)
        std::swap(lu[k + j * m], lu[pivot + j * m]);
    }
    const double diag = lu[k + k * m];
    if (diag != 0.0) {
      const double inv = 1.0 / diag;
      if (std::isfinite(inv)) {
        for (int64_t i = k + 1; i < m; ++i) lu[i + k * m] *= inv;
      } else {
        for (int64_t i = k + 1; i < m; ++i) lu[i + k * m] /= diag;
      }
      for (int64_t j = k + 1; j < m; ++j) {
        const double ukj = lu[k + j * m];
        double* col = lu + j * m;
        const double* piv_col = lu + k * m;
        for (int64_t i = k + 1; i < m; ++i) col[i] -= piv_col[i] * ukj;
      }
    }
  }
}

void exp_lu_solve(const double* lu, int64_t m, const int64_t* piv, double* rhs,
                  int64_t nrhs) {
  for (int64_t k = 0; k < m; ++k) {
    const int64_t p = piv[k];
    if (p != k) {
      for (int64_t j = 0; j < nrhs; ++j)
        std::swap(rhs[k + j * m], rhs[p + j * m]);
    }
  }
  for (int64_t j = 0; j < nrhs; ++j) {
    double* __restrict x = rhs + j * m;
    // Unit-lower forward substitution (L * y = P * rhs), unit-stride columns.
    for (int64_t k = 0; k < m; ++k) {
      const double xk = x[k];
      const double* __restrict lcol = lu + k * m;
      for (int64_t i = k + 1; i < m; ++i) x[i] -= lcol[i] * xk;
    }
    // Upper backward substitution (U * z = y), unit-stride columns.
    // Direct division preserves IEEE 0/0 -> NaN and subnormal accuracy.
    for (int64_t k = m; k-- > 0;) {
      const double* __restrict ucol = lu + k * m;
      const double xk = (x[k] /= ucol[k]);
      for (int64_t i = 0; i < k; ++i) x[i] -= ucol[i] * xk;
    }
  }
}

const double* exp_pade_coefficients(int order) {
  static constexpr double b3[] = {120., 60., 12., 1.};
  static constexpr double b5[] = {30240., 15120., 3360., 420., 30., 1.};
  static constexpr double b7[] = {17297280., 8648640., 1995840., 277200.,
                                  25200.,    1512.,    56.,      1.};
  static constexpr double b9[] = {
      17643225600., 8821612800., 2075673600., 302702400., 30270240.,
      2162160.,     110880.,     3960.,       90.,        1.};
  static constexpr double b13[] = {64764752532480000.,
                                   32382376266240000.,
                                   7771770303897600.,
                                   1187353796428800.,
                                   129060195264000.,
                                   10559470521600.,
                                   670442572800.,
                                   33522128640.,
                                   1323241920.,
                                   40840800.,
                                   960960.,
                                   16380.,
                                   182.,
                                   1.};
  switch (order) {
    case 3:
      return b3;
    case 5:
      return b5;
    case 7:
      return b7;
    case 9:
      return b9;
    default:
      return b13;
  }
}

void exp_pade_order(double l1norm, int* order, int* squarings) {
  *squarings = 0;
  if (l1norm < 1.495585217958292e-002) {
    *order = 3;
  } else if (l1norm < 2.539398330063230e-001) {
    *order = 5;
  } else if (l1norm < 9.504178996162932e-001) {
    *order = 7;
  } else if (l1norm < 2.097847961257068e+000) {
    *order = 9;
  } else {
    *order = 13;
    std::frexp(l1norm / 5.371920351148152, squarings);
    if (*squarings < 0) *squarings = 0;
  }
}

// Zero-heap scaling-and-squaring Pade matrix exponential backed by `arena`.
// Writes exp(a_in) into `out` (which must not alias `a_in`). Returns false to
// fall back to stan::math::matrix_exp for large matrices or non-finite inputs.
bool matrix_exp_scratch(ScratchArena* arena, const CMapM& a_in, MapM out) {
  const int64_t m = a_in.rows();
  if (m == 0) return true;
  if (m > kScratchExpMaxDim) return false;
  if (m == 1) {
    out(0, 0) = std::exp(a_in(0, 0));
    return true;
  }
  const size_t mm = static_cast<size_t>(m) * static_cast<size_t>(m);
  const double l1norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  if (!std::isfinite(l1norm)) return false;
  int order = 13, s = 0;
  exp_pade_order(l1norm, &order, &s);
  const double* b = exp_pade_coefficients(order);
  const int top = order == 13 ? 3 : order / 2;

  ScratchMark mark(arena);
  const double* a_ptr = a_in.data();
  if (s > 0) {
    double* a_scaled = mark.alloc<double>(mm);
    for (size_t i = 0; i < mm; ++i)
      a_scaled[i] = std::ldexp(a_in.data()[i], -s);
    a_ptr = a_scaled;
  }
  const CMapM a(a_ptr, m, m);

  double* p_ptrs[5] = {};
  for (int j = 1; j <= top; ++j) p_ptrs[j] = mark.alloc<double>(mm);
  MapM p1(p_ptrs[1], m, m);
  p1.noalias() = a * a;
  for (int j = 2; j <= top; ++j) {
    MapM pj(p_ptrs[j], m, m);
    pj.noalias() = MapM(p_ptrs[j - 1], m, m) * p1;
  }

  MapM tmp(mark.alloc<double>(mm), m, m);
  MapM v(mark.alloc<double>(mm), m, m);
  MapM u(mark.alloc<double>(mm), m, m);
  if (order == 13) {
    MapM p2(p_ptrs[2], m, m), p3(p_ptrs[3], m, m);
    MapM t(mark.alloc<double>(mm), m, m);
    t.noalias() = b[13] * p3 + b[11] * p2 + b[9] * p1;
    tmp.noalias() = p3 * t;
    tmp.noalias() += b[7] * p3 + b[5] * p2 + b[3] * p1;
    for (int64_t i = 0; i < m; ++i) tmp(i, i) += b[1];
    u.noalias() = a * tmp;
    t.noalias() = b[12] * p3 + b[10] * p2 + b[8] * p1;
    v.noalias() = p3 * t;
    v.noalias() += b[6] * p3 + b[4] * p2 + b[2] * p1;
    for (int64_t i = 0; i < m; ++i) v(i, i) += b[0];
  } else {
    tmp.noalias() = b[3] * p1;
    v.noalias() = b[2] * p1;
    for (int j = 2; j <= top; ++j) {
      MapM pj(p_ptrs[j], m, m);
      tmp.noalias() += b[2 * j + 1] * pj;
      v.noalias() += b[2 * j] * pj;
    }
    for (int64_t i = 0; i < m; ++i) {
      tmp(i, i) += b[1];
      v(i, i) += b[0];
    }
    u.noalias() = a * tmp;
  }

  double* denom_ptr = mark.alloc<double>(mm);
  int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(m));
  MapM denom(denom_ptr, m, m);
  denom.noalias() = v - u;
  exp_lu_factor(denom_ptr, m, piv);

  double* cur_ptr = (s > 0) ? mark.alloc<double>(mm) : out.data();
  MapM(cur_ptr, m, m).noalias() = u + v;
  exp_lu_solve(denom_ptr, m, piv, cur_ptr, m);
  if (s > 0) {
    double* next_ptr = mark.alloc<double>(mm);
    for (int k = 0; k < s; ++k) {
      if (k == s - 1) {
        out.noalias() = CMapM(cur_ptr, m, m) * CMapM(cur_ptr, m, m);
      } else {
        MapM(next_ptr, m, m).noalias() =
            CMapM(cur_ptr, m, m) * CMapM(cur_ptr, m, m);
        std::swap(cur_ptr, next_ptr);
      }
    }
  }
  return true;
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
  const size_t n2 = static_cast<size_t>(n * n);
  const size_t nc = static_cast<size_t>(n * cols);
  Eigen::Map<MatD> tAt(arena->alloc<double>(n2), n, n);
  tAt.noalias() = t * A.transpose();
  // Always compute Bbar = exp(tA)^T Ybar directly so overflow/underflow in
  // the 2n x 2n Frechet block exponential can never contaminate Bbar.
  if (b_adj) {
    if (n <= kScratchExpMaxDim) {
      MapM exp_tAt(arena->alloc<double>(n2), n, n);
      if (matrix_exp_scratch(arena, CMapM(tAt.data(), n, n), exp_tAt)) {
        MapM b_tmp(arena->alloc<double>(nc), n, cols);
        b_tmp.noalias() = exp_tAt * Y_adj;
        libdbl::adj_mat(ctx, b_slot, n, cols) += b_tmp;
      } else {
        libdbl::adj_mat(ctx, b_slot, n, cols).noalias() +=
            stan::math::matrix_exp(tAt) * Y_adj;
      }
    } else {
      libdbl::adj_mat(ctx, b_slot, n, cols).noalias() +=
          stan::math::matrix_exp(tAt) * Y_adj;
    }
  }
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
  const size_t n2x2 = static_cast<size_t>(4 * n * n);
  Eigen::Map<MatD> block(arena->alloc_zero<double>(n2x2), 2 * n, 2 * n);
  block.topLeftCorner(n, n) = tAt;
  block.bottomRightCorner(n, n) = tAt;
  block.topRightCorner(n, n) = E;
  double* x_scratch_ptr = nullptr;
  bool used_scratch = false;
  if (2 * n <= kScratchExpMaxDim) {
    x_scratch_ptr = arena->alloc<double>(n2x2);
    MapM X_scratch(x_scratch_ptr, 2 * n, 2 * n);
    used_scratch =
        matrix_exp_scratch(arena, CMapM(block.data(), 2 * n, 2 * n), X_scratch);
  }
  MatD X_heap;
  if (!used_scratch) X_heap = stan::math::matrix_exp(block);
  const CMapM X(used_scratch ? x_scratch_ptr : X_heap.data(), 2 * n, 2 * n);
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
  if (n > 0 && n <= 16 && d[0] == d[1] && d[2] == n && cols > 0) {
    const CMapM A(ctx.in[0].data, n, n);
    if (exp_norm_safe(A)) {
      ScratchMark scratch(ctx_scratch(ctx));
      ScratchArena* arena = scratch.arena();
      const CMapM B(ctx.in[1].data, n, cols);
      MapM expA(arena->alloc<double>(static_cast<size_t>(n * n)), n, n);
      if (matrix_exp_scratch(arena, A, expA) && expA.allFinite()) {
        MapM out(ctx.out.data, n, cols);
        out.noalias() = expA * B;
        if (out.allFinite()) return;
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
  if (std::isfinite(t) && n > 0 && n <= 16 && d[0] == d[1] && d[2] == n &&
      cols > 0) {
    ScratchMark scratch(ctx_scratch(ctx));
    ScratchArena* arena = scratch.arena();
    const size_t n2 = static_cast<size_t>(n * n);
    MapM tA(arena->alloc<double>(n2), n, n);
    tA.noalias() = t * CMapM(ctx.in[1].data, n, n);
    const CMapM tA_c(tA.data(), n, n);
    if (exp_norm_safe(tA_c)) {
      MapM exptA(arena->alloc<double>(n2), n, n);
      if (matrix_exp_scratch(arena, tA_c, exptA) && exptA.allFinite()) {
        MapM out(ctx.out.data, n, cols);
        out.noalias() = exptA * CMapM(ctx.in[2].data, n, cols);
        if (out.allFinite()) return;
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
  register_kernel(
      OP_MATRIX_EXP_MULTIPLY,
      Kernel{matrix_exp_multiply_fwd, matrix_exp_multiply_bwd, nullptr});
  register_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY,
                  Kernel{scale_matrix_exp_multiply_fwd,
                         scale_matrix_exp_multiply_bwd, nullptr});
}

}  // namespace stanli
