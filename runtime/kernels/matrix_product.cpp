// quad_form, quad_form_sym, the general matrix product, crossprod and
// multiply_lower_tri_self_transpose, split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include <stanli/eigen_instances.hpp>  // first: see the header

#include <algorithm>
#include "matrix_fns_impl.hpp"

#include <stanli/math_checks.hpp>
#include <stanli/stanlir_matprop.hpp>
#include <stan/math/prim/fun/quad_form.hpp>
#include <stan/math/prim/fun/quad_form_sym.hpp>

namespace stanli {
namespace {

// ---- quad_form(A, B) ------------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. Variant bit 0 marks a vector
// B, whose result is a scalar.
using FMat4 = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 4, 4>;
using FVec4 = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 4, 1>;

void qf_fwd_impl(KernelCtx& ctx, bool sym) {
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const bool vec = (ctx.variant & 1u) != 0;
  const bool active_qfs_vec = sym && (ctx.variant & 3u) == 3u;
  const CMapM a(ctx.in[0].data, n, n);
  if (vec) {
    const CMapV b(ctx.in[1].data, n);
    if (sym) {
      stanli::checks::check_multiplicable("quad_form_sym", "A", a, "B", b);
      stanli::checks::check_symmetric("quad_form_sym", "A", a);
    } else {
      stanli::checks::check_multiplicable("quad_form", "A", a, "B", b);
    }
    if (n == 0) {
      ctx.out.data[0] = 0.0;
      return;
    }
    if (n <= 4) {
      if (active_qfs_vec) {
        // Match Stan Math's var overload: c = (b' * A) * b, 0.5 * (c + c').
        double c = 0.0;
        for (int64_t j = 0; j < n; ++j) {
          const double* col = a.data() + j * n;
          double row_j = 0.0;
          for (int64_t i = 0; i < n; ++i) row_j += b[i] * col[i];
          c += row_j * b[j];
        }
        ctx.out.data[0] = 0.5 * (c + c);
      } else {
        double ab[4] = {};
        for (int64_t j = 0; j < n; ++j) {
          const double bj = b[j];
          const double* col = a.data() + j * n;
          for (int64_t i = 0; i < n; ++i) ab[i] += col[i] * bj;
        }
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += b[i] * ab[i];
        ctx.out.data[0] = s;
      }
      return;
    }
    ScratchMark mark(ctx_scratch(ctx));
    Eigen::Map<VecD> tmp(mark.alloc<double>(static_cast<size_t>(n)), n);
    if (active_qfs_vec) {
      eigen_dgemm_into(tmp.data(), n, 1, n, a.data(), n, true, b.data(), n,
                       false, 1.0, 0.0);
      const double c = tmp.dot(b);
      ctx.out.data[0] = 0.5 * (c + c);
    } else {
      eigen_dgemm_into(tmp.data(), n, 1, n, a.data(), n, false, b.data(), n,
                       false, 1.0, 0.0);
      ctx.out.data[0] = b.dot(tmp);
    }
    return;
  }
  const CMapM b(ctx.in[1].data, n, m);
  if (sym) {
    stanli::checks::check_multiplicable("quad_form_sym", "A", a, "B", b);
    stanli::checks::check_symmetric("quad_form_sym", "A", a);
  } else {
    stanli::checks::check_multiplicable("quad_form", "A", a, "B", b);
  }
  if (m == 0) return;
  if (n == 0) {
    std::fill_n(ctx.out.data, m * m, 0.0);
    return;
  }
  if (n <= 4 && m <= 4) {
    FMat4 bta(m, n), c(m, m);
    bta.noalias() = b.transpose() * a;
    c.noalias() = bta * b;
    if (sym)
      MapM(ctx.out.data, m, m) = 0.5 * (c + c.transpose());
    else
      MapM(ctx.out.data, m, m) = c;
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM bta(mark.alloc<double>(static_cast<size_t>(m) * static_cast<size_t>(n)),
           m, n);
  MapM c(mark.alloc<double>(static_cast<size_t>(m) * static_cast<size_t>(m)), m,
         m);
  eigen_dgemm_into(bta.data(), m, n, n, b.data(), n, true, a.data(), n, false,
                   1.0, 0.0);
  eigen_dgemm_into(c.data(), m, m, n, bta.data(), m, false, b.data(), n, false,
                   1.0, 0.0);
  if (sym)
    MapM(ctx.out.data, m, m) = 0.5 * (c + c.transpose());
  else
    MapM(ctx.out.data, m, m) = c;
}
void qf_fwd(KernelCtx& ctx) { qf_fwd_impl(ctx, /*sym=*/false); }
inline bool is_exact_symmetric(const CMapM& a) {
  const int64_t n = a.rows();
  const double* p = a.data();
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = j + 1; i < n; ++i)
      if (p[i + j * n] != p[j + i * n]) return false;
  return true;
}

inline bool all_finite(const double* p, int64_t len) {
  uint32_t bad = 0;
  for (int64_t i = 0; i < len; ++i) bad |= !std::isfinite(p[i]);
  return bad == 0;
}

void qf_bwd_impl(KernelCtx& ctx, bool vec, bool sym) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t n = ctx.idata[0], m = vec ? 1 : ctx.idata[1];
  if (n == 0 || m == 0) return;
  const CMapM a(ctx.in[0].data, n, n);
  const CMapM b(ctx.in[1].data, n, m);
  const bool need_a = ctx.in_adj[0].data != nullptr;
  const bool need_b = ctx.in_adj[1].data != nullptr;
  // check_symmetric allows differences up to CONSTRAINT_TOLERANCE (1e-8), so
  // only reuse A * B for A' * B when A is bit-for-bit symmetric (also rejects
  // NaN off-diagonals). When kQfsExactSym is set, exact bitwise symmetry was
  // statically proven by the MatProp lattice (and qfs_fwd already rejected
  // NaN).
  const bool exact_sym =
      sym && need_b &&
      (((ctx.variant & kQfsExactSym) != 0) || is_exact_symmetric(a));
  if (vec) {
    const double g = ctx.out_adj;
    const CMapV bv(ctx.in[1].data, n);
    if (n <= 4) {
      if (need_a) {
        double* dA = ctx.in_adj[0].data;
        for (int64_t j = 0; j < n; ++j) {
          const double gj = bv[j] * g;
          double* col = dA + j * n;
          for (int64_t i = 0; i < n; ++i) col[i] += bv[i] * gj;
        }
      }
      if (need_b) {
        double* dB = ctx.in_adj[1].data;
        FVec4 ab(n);
        ab.noalias() = a * bv;
        if (exact_sym) {
          for (int64_t i = 0; i < n; ++i) {
            const double t = ab[i] * g;
            const double tt = t + t;
            if (std::isfinite(tt)) {
              dB[i] += tt;
            } else {
              dB[i] += t;
              dB[i] += t;
            }
          }
        } else {
          FVec4 atb(n);
          atb.noalias() = a.transpose() * bv;
          for (int64_t i = 0; i < n; ++i) dB[i] += ab[i] * g + atb[i] * g;
        }
      }
      return;
    }
    ScratchMark mark(ctx_scratch(ctx));
    if (need_a) {
      double* bvg = mark.alloc<double>(static_cast<size_t>(n));
      for (int64_t i = 0; i < n; ++i) bvg[i] = bv[i] * g;
      double* dA = ctx.in_adj[0].data;
      for (int64_t j = 0; j < n; ++j) {
        const double bj = bv[j];
        double* col = dA + j * n;
        for (int64_t i = 0; i < n; ++i) col[i] += bvg[i] * bj;
      }
    }
    if (need_b) {
      Eigen::Map<VecD> ab(mark.alloc<double>(static_cast<size_t>(n)), n);
      eigen_dgemm_into(ab.data(), n, 1, n, a.data(), n, false, bv.data(), n,
                       false, 1.0, 0.0);
      Eigen::Map<VecD> dB(ctx.in_adj[1].data, n);
      if (exact_sym) {
        for (int64_t i = 0; i < n; ++i) {
          const double t = ab[i] * g;
          const double tt = t + t;
          if (std::isfinite(tt)) {
            dB[i] += tt;
          } else {
            dB[i] += t;
            dB[i] += t;
          }
        }
      } else {
        Eigen::Map<VecD> atb(mark.alloc<double>(static_cast<size_t>(n)), n);
        eigen_dgemm_into(atb.data(), n, 1, n, a.data(), n, true, bv.data(), n,
                         false, 1.0, 0.0);
        for (int64_t i = 0; i < n; ++i) dB[i] += ab[i] * g + atb[i] * g;
      }
    }
    return;
  }
  const CMapM g(ctx.out_adj_vec.data, m, m);
  if (n <= 4 && m <= 4) {
    if (need_a) {
      FMat4 bg(n, m), tmp(n, n);
      bg.noalias() = b * g;
      tmp.noalias() = bg * b.transpose();
      MapM(ctx.in_adj[0].data, n, n) += tmp;
    }
    if (need_b) {
      FMat4 ab(n, m), t1(n, m), t2(n, m);
      ab.noalias() = a * b;
      t1.noalias() = ab * g.transpose();
      if (exact_sym) {
        t2.noalias() = ab * g;
      } else {
        FMat4 atb(n, m);
        atb.noalias() = a.transpose() * b;
        t2.noalias() = atb * g;
      }
      MapM(ctx.in_adj[1].data, n, m) += t1 + t2;
    }
    return;
  }
  using AMapM = Eigen::Map<MatD, Eigen::Aligned64>;
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nm = static_cast<size_t>(n) * static_cast<size_t>(m);
  if (need_a) {
    AMapM bg(mark.alloc<double>(nm), n, m);
    AMapM tmp(
        mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)), n,
        n);
    eigen_dgemm_into(bg.data(), n, m, m, b.data(), n, false, g.data(), m, false,
                     1.0, 0.0);
    eigen_dgemm_into(tmp.data(), n, n, m, bg.data(), n, false, b.data(), n,
                     true, 1.0, 0.0);
    MapM(ctx.in_adj[0].data, n, n) += tmp;
  }
  if (need_b) {
    AMapM ab(mark.alloc<double>(nm), n, m);
    AMapM t1(mark.alloc<double>(nm), n, m);
    AMapM t2(mark.alloc<double>(nm), n, m);
    eigen_dgemm_into(ab.data(), n, m, n, a.data(), n, false, b.data(), n, false,
                     1.0, 0.0);
    eigen_dgemm_into(t1.data(), n, m, m, ab.data(), n, false, g.data(), m, true,
                     1.0, 0.0);
    if (exact_sym) {
      eigen_dgemm_into(t2.data(), n, m, m, ab.data(), n, false, g.data(), m,
                       false, 1.0, 0.0);
    } else {
      AMapM atb(mark.alloc<double>(nm), n, m);
      eigen_dgemm_into(atb.data(), n, m, n, a.data(), n, true, b.data(), n,
                       false, 1.0, 0.0);
      eigen_dgemm_into(t2.data(), n, m, m, atb.data(), n, false, g.data(), m,
                       false, 1.0, 0.0);
    }
    double* dB = ctx.in_adj[1].data;
    for (size_t i = 0; i < nm; ++i) dB[i] += t1.data()[i] + t2.data()[i];
  }
}
void qf_bwd(KernelCtx& ctx) {
  qf_bwd_impl(ctx, (ctx.variant & 1u) != 0, /*sym=*/false);
}

// ---- quad_form_sym(A, B) --------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. The output is the m x m
// matrix 0.5 * (C + C') with C = B' A B, or a scalar when B is a vector
// (variant bit 0). stan-math checks A for symmetry and throws what CmdStan
// would when it is not.
//
// Variant bit 1 marks an active result. For a vector B, Stan Math's double
// overload returns B.dot(A * B), while its var overload forms the 1 x 1
// matrix C = (B' A) B and returns 0.5 * (C + C'). The sum C + C' overflows
// to +-inf when |C| is above half of DBL_MAX (A = [1e308], B = [1]), so an
// active result keeps that arithmetic, as pass_inline_small_matrix does.
void qfs_fwd(KernelCtx& ctx) { qf_fwd_impl(ctx, /*sym=*/true); }
void qfs_bwd(KernelCtx& ctx) {
  qf_bwd_impl(ctx, (ctx.variant & 1u) != 0, /*sym=*/true);
}

// ---- general matrix product: out = A * B ----------------------------------
// idata = {rows_a, cols_a, cols_b}; either side may carry adjoints.
// Variant bits (see stanlir_matprop.hpp) mark a square triangular left or
// right operand whose structurally zero triangle is skipped when all operands
// that could produce 0 * Inf = NaN are finite.
template <Eigen::UpLoType Tri>
void gemm_fwd_left_tri(KernelCtx& ctx, int64_t n, int64_t cb) {
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  double* O_ptr = ctx.out.data;
  const bool overlap_a =
      dense_blas::buffers_overlap(O_ptr, n * cb, A_ptr, n * n);
  const bool overlap_b =
      dense_blas::buffers_overlap(O_ptr, n * cb, B_ptr, n * cb);
  if (!overlap_a && !overlap_b) {
    if constexpr (Tri == Eigen::Lower) {
      if (dense_blas::use_cholesky(n)) {
        if (dense_blas::needs_trmm_pad(n, cb)) {
          constexpr int64_t kPad = dense_blas::kTrmmPadCols;
          ScratchMark mark(ctx_scratch(ctx));
          double* pad = mark.alloc<double>(static_cast<size_t>(n) * kPad);
          std::copy_n(B_ptr, n * cb, pad);
          std::fill_n(pad + n * cb, n * (kPad - cb), 0.0);
          if (dense_blas::trmm_lower_left(false, n, kPad, 1.0, A_ptr, n, pad,
                                          n)) {
            std::copy_n(pad, n * cb, O_ptr);
            return;
          }
        }
        std::copy_n(B_ptr, n * cb, O_ptr);
        if (dense_blas::trmm_lower_left(false, n, cb, 1.0, A_ptr, n, O_ptr, n))
          return;
      }
    } else if (dense_blas::use_trmm(n, cb)) {
      std::copy_n(B_ptr, n * cb, O_ptr);
      if (dense_blas::trmm(true, false, false, false, n, cb, 1.0, A_ptr, n,
                           O_ptr, n))
        return;
    }
    CMapM A(A_ptr, n, n);
    CMapM B(B_ptr, n, cb);
    MapM(O_ptr, n, cb).noalias() = A.triangularView<Tri>() * B;
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM tmp(mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(cb)),
           n, cb);
  CMapM A(A_ptr, n, n);
  CMapM B(B_ptr, n, cb);
  tmp.noalias() = A.triangularView<Tri>() * B;
  MapM(O_ptr, n, cb) = tmp;
}

template <Eigen::UpLoType Tri>
void gemm_fwd_right_tri(KernelCtx& ctx, int64_t ra, int64_t n) {
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  double* O_ptr = ctx.out.data;
  const bool overlap_a =
      dense_blas::buffers_overlap(O_ptr, ra * n, A_ptr, ra * n);
  const bool overlap_b =
      dense_blas::buffers_overlap(O_ptr, ra * n, B_ptr, n * n);
  CMapM A(A_ptr, ra, n);
  CMapM B(B_ptr, n, n);
  if (!overlap_a && !overlap_b) {
    if (n >= 8 && dense_blas::use_trmm(n, ra)) {
      std::copy_n(A_ptr, ra * n, O_ptr);
      if (dense_blas::trmm(false, Tri == Eigen::Lower, false, false, ra, n, 1.0,
                           B_ptr, n, O_ptr, ra))
        return;
    }
    MapM(O_ptr, ra, n).noalias() = A * B.triangularView<Tri>();
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM tmp(mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(n)),
           ra, n);
  tmp.noalias() = A * B.triangularView<Tri>();
  MapM(O_ptr, ra, n) = tmp;
}

void accum_left_tri_dA(double* __restrict dA_ptr,
                       const double* __restrict B_ptr,
                       const double* __restrict dO_ptr, int64_t n, int64_t cb,
                       bool lower) {
  const double* dO_cols[8];
  for (int64_t k = 0; k < cb; ++k) dO_cols[k] = dO_ptr + k * n;

  const auto accum_col = [&](int64_t j, int64_t i_lo, int64_t i_hi) {
    double* __restrict col = dA_ptr + j * n;
    double b[8];
    for (int64_t k = 0; k < cb; ++k) b[k] = B_ptr[j + k * n];
    for (int64_t i = i_lo; i < i_hi; ++i) {
      double acc = col[i];
      for (int64_t k = 0; k < cb; ++k) acc += dO_cols[k][i] * b[k];
      col[i] = acc;
    }
  };
  const auto accum_rect4 = [&](int64_t j, int64_t i_lo, int64_t i_hi) {
    double* __restrict c0 = dA_ptr + (j + 0) * n;
    double* __restrict c1 = dA_ptr + (j + 1) * n;
    double* __restrict c2 = dA_ptr + (j + 2) * n;
    double* __restrict c3 = dA_ptr + (j + 3) * n;
    double b0[8], b1[8], b2[8], b3[8];
    for (int64_t k = 0; k < cb; ++k) {
      const int64_t off = j + k * n;
      b0[k] = B_ptr[off + 0];
      b1[k] = B_ptr[off + 1];
      b2[k] = B_ptr[off + 2];
      b3[k] = B_ptr[off + 3];
    }
    for (int64_t i = i_lo; i < i_hi; ++i) {
      double a0 = c0[i], a1 = c1[i], a2 = c2[i], a3 = c3[i];
      for (int64_t k = 0; k < cb; ++k) {
        const double ok = dO_cols[k][i];
        a0 += ok * b0[k];
        a1 += ok * b1[k];
        a2 += ok * b2[k];
        a3 += ok * b3[k];
      }
      c0[i] = a0;
      c1[i] = a1;
      c2[i] = a2;
      c3[i] = a3;
    }
  };
  int64_t j = 0;
  for (; j + 3 < n; j += 4) {
    if (lower) {
      accum_col(j + 0, j + 0, j + 4);
      accum_col(j + 1, j + 1, j + 4);
      accum_col(j + 2, j + 2, j + 4);
      accum_col(j + 3, j + 3, j + 4);
      accum_rect4(j, j + 4, n);
    } else {
      accum_rect4(j, 0, j);
      accum_col(j + 0, j, j + 1);
      accum_col(j + 1, j, j + 2);
      accum_col(j + 2, j, j + 3);
      accum_col(j + 3, j, j + 4);
    }
  }
  for (; j < n; ++j) {
    const int64_t i_lo = lower ? j : 0;
    const int64_t i_hi = lower ? n : j + 1;
    accum_col(j, i_lo, i_hi);
  }
}

template <Eigen::UpLoType Tri>
void gemm_bwd_left_tri(KernelCtx& ctx, int64_t n, int64_t cb, bool full_adj) {
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  const double* dO_ptr = ctx.out_adj_vec.data;
  if (ctx.in_adj[0].data) {
    double* dA_ptr = ctx.in_adj[0].data;
    const bool overlap =
        dense_blas::buffers_overlap(dA_ptr, n * n, dO_ptr, n * cb) ||
        dense_blas::buffers_overlap(dA_ptr, n * n, B_ptr, n * cb);
    if (full_adj) {
      if (!overlap) {
        eigen_dgemm_into(dA_ptr, n, n, cb, dO_ptr, n, false, B_ptr, n, true,
                         1.0, 1.0);
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        MapM tmp(
            mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
            n, n);
        eigen_dgemm_into(tmp.data(), n, n, cb, dO_ptr, n, false, B_ptr, n, true,
                         1.0, 0.0);
        MapM(dA_ptr, n, n) += tmp;
      }
    } else if (!overlap && cb <= 8) {
      // Single-pass column accumulation over k = 0..cb-1 with 4-column j
      // blocking on the shared rectangular body so each dO(i, k) is loaded
      // once per 4 columns and each dA(i, j) is loaded and stored once.
      accum_left_tri_dA(dA_ptr, B_ptr, dO_ptr, n, cb, Tri == Eigen::Lower);
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
          n, n);
      eigen_dgemm_into(tmp.data(), n, n, cb, dO_ptr, n, false, B_ptr, n, true,
                       1.0, 0.0);
      MapM(dA_ptr, n, n).triangularView<Tri>() += tmp;
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB_ptr = ctx.in_adj[1].data;
    const bool overlap =
        dense_blas::buffers_overlap(dB_ptr, n * cb, A_ptr, n * n) ||
        dense_blas::buffers_overlap(dB_ptr, n * cb, dO_ptr, n * cb);
    if constexpr (Tri == Eigen::Lower) {
      if (dense_blas::use_cholesky(n)) {
        if (dense_blas::needs_trmm_pad(n, cb)) {
          constexpr int64_t kPad = dense_blas::kTrmmPadCols;
          ScratchMark mark(ctx_scratch(ctx));
          double* pad = mark.alloc<double>(static_cast<size_t>(n) * kPad);
          std::copy_n(dO_ptr, n * cb, pad);
          std::fill_n(pad + n * cb, n * (kPad - cb), 0.0);
          if (dense_blas::trmm_lower_left(true, n, kPad, 1.0, A_ptr, n, pad,
                                          n)) {
            MapM(dB_ptr, n, cb) += MapM(pad, n, cb);
            return;
          }
        }
        ScratchMark mark(ctx_scratch(ctx));
        double* tmp_ptr = mark.alloc<double>(static_cast<size_t>(n) *
                                             static_cast<size_t>(cb));
        std::copy_n(dO_ptr, n * cb, tmp_ptr);
        if (dense_blas::trmm_lower_left(true, n, cb, 1.0, A_ptr, n, tmp_ptr,
                                        n)) {
          MapM(dB_ptr, n, cb) += MapM(tmp_ptr, n, cb);
          return;
        }
      }
    } else if (dense_blas::use_trmm(n, cb)) {
      ScratchMark mark(ctx_scratch(ctx));
      double* tmp_ptr =
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(cb));
      std::copy_n(dO_ptr, n * cb, tmp_ptr);
      if (dense_blas::trmm(true, false, true, false, n, cb, 1.0, A_ptr, n,
                           tmp_ptr, n)) {
        MapM(dB_ptr, n, cb) += MapM(tmp_ptr, n, cb);
        return;
      }
    }
    constexpr Eigen::UpLoType kTransTri =
        (Tri == Eigen::Lower) ? Eigen::Upper : Eigen::Lower;
    static_assert(Tri == Eigen::Lower || Tri == Eigen::Upper,
                  "gemm_bwd_left_tri only supports Lower/Upper");
    CMapM A(A_ptr, n, n);
    CMapM dO(dO_ptr, n, cb);
    if (!overlap) {
      MapM(dB_ptr, n, cb).noalias() +=
          A.transpose().template triangularView<kTransTri>() * dO;
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(cb)),
          n, cb);
      tmp.noalias() = A.transpose().template triangularView<kTransTri>() * dO;
      MapM(dB_ptr, n, cb) += tmp;
    }
  }
}

template <Eigen::UpLoType Tri>
void gemm_bwd_right_tri(KernelCtx& ctx, int64_t ra, int64_t n, bool full_adj) {
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  const double* dO_ptr = ctx.out_adj_vec.data;
  if (ctx.in_adj[0].data) {
    double* dA_ptr = ctx.in_adj[0].data;
    const bool overlap =
        dense_blas::buffers_overlap(dA_ptr, ra * n, dO_ptr, ra * n) ||
        dense_blas::buffers_overlap(dA_ptr, ra * n, B_ptr, n * n);
    bool done = false;
    if (n >= 8 && dense_blas::use_trmm(n, ra)) {
      ScratchMark mark(ctx_scratch(ctx));
      double* tmp_ptr =
          mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(n));
      std::copy_n(dO_ptr, ra * n, tmp_ptr);
      if (dense_blas::trmm(false, Tri == Eigen::Lower, true, false, ra, n, 1.0,
                           B_ptr, n, tmp_ptr, ra)) {
        MapM(dA_ptr, ra, n) += MapM(tmp_ptr, ra, n);
        done = true;
      }
    }
    if (!done) {
      constexpr Eigen::UpLoType kTransTri =
          (Tri == Eigen::Lower) ? Eigen::Upper : Eigen::Lower;
      static_assert(Tri == Eigen::Lower || Tri == Eigen::Upper,
                    "gemm_bwd_right_tri only supports Lower/Upper");
      CMapM dO(dO_ptr, ra, n);
      CMapM B(B_ptr, n, n);
      if (!overlap) {
        MapM(dA_ptr, ra, n).noalias() +=
            dO * B.transpose().template triangularView<kTransTri>();
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        MapM tmp(mark.alloc<double>(static_cast<size_t>(ra) *
                                    static_cast<size_t>(n)),
                 ra, n);
        tmp.noalias() = dO * B.transpose().template triangularView<kTransTri>();
        MapM(dA_ptr, ra, n) += tmp;
      }
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB_ptr = ctx.in_adj[1].data;
    const bool overlap =
        dense_blas::buffers_overlap(dB_ptr, n * n, A_ptr, ra * n) ||
        dense_blas::buffers_overlap(dB_ptr, n * n, dO_ptr, ra * n);
    if (full_adj) {
      if (!overlap) {
        eigen_dgemm_into(dB_ptr, n, n, ra, A_ptr, ra, true, dO_ptr, ra, false,
                         1.0, 1.0);
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        MapM tmp(
            mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
            n, n);
        eigen_dgemm_into(tmp.data(), n, n, ra, A_ptr, ra, true, dO_ptr, ra,
                         false, 1.0, 0.0);
        MapM(dB_ptr, n, n) += tmp;
      }
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
          n, n);
      eigen_dgemm_into(tmp.data(), n, n, ra, A_ptr, ra, true, dO_ptr, ra, false,
                       1.0, 0.0);
      MapM(dB_ptr, n, n).triangularView<Tri>() += tmp;
    }
  }
}

void gemm_fwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = ctx.idata[0], ca = ctx.idata[1], cb = ctx.idata[2];
  const uint8_t v = ctx.variant;
  if ((v & kGemmTriMask) && ra > 0 && ca > 0 && cb > 0) {
    if ((v & (kGemmLeftLowerTri | kGemmLeftUpperTri)) && ra == ca &&
        all_finite(ctx.in[1].data, ra * cb) &&
        (!(v & kGemmCheckLeftFinite) || all_finite(ctx.in[0].data, ra * ra))) {
      if (v & kGemmLeftLowerTri)
        gemm_fwd_left_tri<Eigen::Lower>(ctx, ra, cb);
      else
        gemm_fwd_left_tri<Eigen::Upper>(ctx, ra, cb);
      return;
    }
    if ((v & (kGemmRightLowerTri | kGemmRightUpperTri)) && ca == cb &&
        all_finite(ctx.in[0].data, ra * ca) &&
        (!(v & kGemmCheckRightFinite) || all_finite(ctx.in[1].data, ca * ca))) {
      if (v & kGemmRightLowerTri)
        gemm_fwd_right_tri<Eigen::Lower>(ctx, ra, ca);
      else
        gemm_fwd_right_tri<Eigen::Upper>(ctx, ra, ca);
      return;
    }
  }
  if (dense_blas::use_gemm(ra, cb, ca) &&
      !dense_blas::buffers_overlap(ctx.out.data, ra * cb, ctx.in[0].data,
                                   ra * ca) &&
      !dense_blas::buffers_overlap(ctx.out.data, ra * cb, ctx.in[1].data,
                                   ca * cb)) {
    if (dense_blas::gemm(false, false, ra, cb, ca, 1.0, ctx.in[0].data, ra,
                         ctx.in[1].data, ca, 0.0, ctx.out.data, ra))
      return;
  }
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  double* O_ptr = ctx.out.data;
  const bool overlap_a =
      dense_blas::buffers_overlap(O_ptr, ra * cb, A_ptr, ra * ca);
  const bool overlap_b =
      dense_blas::buffers_overlap(O_ptr, ra * cb, B_ptr, ca * cb);
  if (v == 0 && cb == 1 && ra >= 1 && ra <= 128 && ca >= 1 && ca < 128 &&
      !overlap_a && !overlap_b &&
      dense_blas::small_gemv_fwd(ra, ca, A_ptr, B_ptr, O_ptr)) {
    return;
  }
  if (!overlap_a && !overlap_b) {
    eigen_dgemm_into(O_ptr, ra, cb, ca, A_ptr, ra, false, B_ptr, ca, false, 1.0,
                     0.0);
  } else {
    ScratchMark mark(ctx_scratch(ctx));
    MapM tmp(
        mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(cb)),
        ra, cb);
    eigen_dgemm_into(tmp.data(), ra, cb, ca, A_ptr, ra, false, B_ptr, ca, false,
                     1.0, 0.0);
    std::copy_n(tmp.data(), ra * cb, O_ptr);
  }
}
void gemm_bwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = ctx.idata[0], ca = ctx.idata[1], cb = ctx.idata[2];
  const uint8_t v = ctx.variant;
  if ((v & kGemmTriMask) && ra > 0 && ca > 0 && cb > 0 &&
      all_finite(ctx.out_adj_vec.data, ra * cb)) {
    const bool full_adj = (v & kGemmFullTriAdj) != 0;
    if ((v & (kGemmLeftLowerTri | kGemmLeftUpperTri)) && ra == ca &&
        (!ctx.in_adj[0].data || all_finite(ctx.in[1].data, ra * cb)) &&
        (!(v & kGemmCheckLeftFinite) || all_finite(ctx.in[0].data, ra * ra))) {
      if (v & kGemmLeftLowerTri)
        gemm_bwd_left_tri<Eigen::Lower>(ctx, ra, cb, full_adj);
      else
        gemm_bwd_left_tri<Eigen::Upper>(ctx, ra, cb, full_adj);
      return;
    }
    if ((v & (kGemmRightLowerTri | kGemmRightUpperTri)) && ca == cb &&
        (!ctx.in_adj[1].data || all_finite(ctx.in[0].data, ra * ca)) &&
        (!(v & kGemmCheckRightFinite) || all_finite(ctx.in[1].data, ca * ca))) {
      if (v & kGemmRightLowerTri)
        gemm_bwd_right_tri<Eigen::Lower>(ctx, ra, ca, full_adj);
      else
        gemm_bwd_right_tri<Eigen::Upper>(ctx, ra, ca, full_adj);
      return;
    }
  }
  if (dense_blas::use_gemm(ra, cb, ca)) {
    const double* dO = ctx.out_adj_vec.data;
    const bool ok0 = !ctx.in_adj[0].data ||
                     (!dense_blas::buffers_overlap(ctx.in_adj[0].data, ra * ca,
                                                   dO, ra * cb) &&
                      !dense_blas::buffers_overlap(ctx.in_adj[0].data, ra * ca,
                                                   ctx.in[1].data, ca * cb));
    const bool ok1 = !ctx.in_adj[1].data ||
                     (!dense_blas::buffers_overlap(ctx.in_adj[1].data, ca * cb,
                                                   ctx.in[0].data, ra * ca) &&
                      !dense_blas::buffers_overlap(ctx.in_adj[1].data, ca * cb,
                                                   dO, ra * cb));
    if (ok0 && ok1) {
      bool ok = true;
      if (ctx.in_adj[0].data)
        ok = dense_blas::gemm(false, true, ra, ca, cb, 1.0, dO, ra,
                              ctx.in[1].data, ca, 1.0, ctx.in_adj[0].data, ra);
      if (ok && ctx.in_adj[1].data)
        ok = dense_blas::gemm(true, false, ca, cb, ra, 1.0, ctx.in[0].data, ra,
                              dO, ra, 1.0, ctx.in_adj[1].data, ca);
      if (ok) return;
    }
  }
  const double* A_ptr = ctx.in[0].data;
  const double* B_ptr = ctx.in[1].data;
  const double* dO_ptr = ctx.out_adj_vec.data;
  if (v == 0 && cb == 1 && ra >= 1 && ra <= 128 && ca >= 1 && ca < 128) {
    double* dA_ptr = ctx.in_adj[0].data;
    double* dB_ptr = ctx.in_adj[1].data;
    const bool ok_a =
        !dA_ptr || (!dense_blas::buffers_overlap(dA_ptr, ra * ca, dO_ptr, ra) &&
                    !dense_blas::buffers_overlap(dA_ptr, ra * ca, B_ptr, ca));
    const bool ok_b =
        !dB_ptr || (!dense_blas::buffers_overlap(dB_ptr, ca, dO_ptr, ra) &&
                    !dense_blas::buffers_overlap(dB_ptr, ca, A_ptr, ra * ca));
    const bool ok_ab =
        !dA_ptr || !dB_ptr ||
        !dense_blas::buffers_overlap(dA_ptr, ra * ca, dB_ptr, ca);
    if (ok_a && ok_b && ok_ab && dense_blas::small_gemv_active()) {
      if (dA_ptr) dense_blas::small_gemv_outer(ra, ca, dO_ptr, B_ptr, dA_ptr);
      if (dB_ptr) dense_blas::small_gemv_bwd(ra, ca, A_ptr, dO_ptr, dB_ptr);
      return;
    }
  }
  if (cb == 1 && ra > 0 && ca > 0 &&
      ra + ca + 1 < EIGEN_GEMM_TO_COEFFBASED_THRESHOLD) {
    if (ctx.in_adj[0].data) {
      double* dA_ptr = ctx.in_adj[0].data;
      if (!dense_blas::buffers_overlap(dA_ptr, ra * ca, dO_ptr, ra) &&
          !dense_blas::buffers_overlap(dA_ptr, ra * ca, B_ptr, ca)) {
        for (int64_t k = 0; k < ca; ++k) {
          const double bk = B_ptr[k];
          double* __restrict dA_k = dA_ptr + k * ra;
          for (int64_t i = 0; i < ra; ++i) dA_k[i] += dO_ptr[i] * bk;
        }
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        double* tmp = mark.alloc<double>(static_cast<size_t>(ra) *
                                         static_cast<size_t>(ca));
        eigen_dgemm_into(tmp, ra, ca, 1, dO_ptr, ra, false, B_ptr, ca, true,
                         1.0, 0.0);
        for (int64_t i = 0; i < ra * ca; ++i) dA_ptr[i] += tmp[i];
      }
    }
    if (ctx.in_adj[1].data) {
      double* dB_ptr = ctx.in_adj[1].data;
      if (!dense_blas::buffers_overlap(dB_ptr, ca, A_ptr, ra * ca) &&
          !dense_blas::buffers_overlap(dB_ptr, ca, dO_ptr, ra)) {
        const CMapV dO_v(dO_ptr, ra);
        for (int64_t k = 0; k < ca; ++k) {
          dB_ptr[k] += CMapV(A_ptr + k * ra, ra).dot(dO_v);
        }
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        double* tmp = mark.alloc<double>(static_cast<size_t>(ca));
        eigen_dgemm_into(tmp, ca, 1, ra, A_ptr, ra, true, dO_ptr, ra, false,
                         1.0, 0.0);
        for (int64_t i = 0; i < ca; ++i) dB_ptr[i] += tmp[i];
      }
    }
    return;
  }
  if (ctx.in_adj[0].data) {
    double* dA_ptr = ctx.in_adj[0].data;
    if (!dense_blas::buffers_overlap(dA_ptr, ra * ca, dO_ptr, ra * cb) &&
        !dense_blas::buffers_overlap(dA_ptr, ra * ca, B_ptr, ca * cb)) {
      eigen_dgemm_into(dA_ptr, ra, ca, cb, dO_ptr, ra, false, B_ptr, ca, true,
                       1.0, 1.0);
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(ca)),
          ra, ca);
      eigen_dgemm_into(tmp.data(), ra, ca, cb, dO_ptr, ra, false, B_ptr, ca,
                       true, 1.0, 0.0);
      for (int64_t i = 0; i < ra * ca; ++i) dA_ptr[i] += tmp.data()[i];
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB_ptr = ctx.in_adj[1].data;
    if (!dense_blas::buffers_overlap(dB_ptr, ca * cb, A_ptr, ra * ca) &&
        !dense_blas::buffers_overlap(dB_ptr, ca * cb, dO_ptr, ra * cb)) {
      eigen_dgemm_into(dB_ptr, ca, cb, ra, A_ptr, ra, true, dO_ptr, ra, false,
                       1.0, 1.0);
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(ca) * static_cast<size_t>(cb)),
          ca, cb);
      eigen_dgemm_into(tmp.data(), ca, cb, ra, A_ptr, ra, true, dO_ptr, ra,
                       false, 1.0, 0.0);
      for (int64_t i = 0; i < ca * cb; ++i) dB_ptr[i] += tmp.data()[i];
    }
  }
}
void gemm_fwd(KernelCtx& ctx) {
  // A data X that pass_sparse_data_products compressed.
  if (ctx.udata != nullptr && sparse_gemm_forward(ctx)) return;
  gemm_fwd_dynamic(ctx);
}
void gemm_bwd(KernelCtx& ctx) {
  if (ctx.udata != nullptr && sparse_gemm_backward(ctx)) return;
  gemm_bwd_dynamic(ctx);
}

// ---- crossprod(A): out = A' * A ------------------------------------------
// idata = {rows, cols}. A general matrix product, as Stan Math's var
// overload computes the value.
void crossprod_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (dense_blas::use_syrk(cols, rows) &&
      !dense_blas::buffers_overlap(ctx.out.data, cols * cols, ctx.in[0].data,
                                   rows * cols) &&
      dense_blas::syrk(true, true, cols, rows, 1.0, ctx.in[0].data, rows, 0.0,
                       ctx.out.data, cols)) {
    for (int64_t j = 1; j < cols; ++j)
      for (int64_t i = 0; i < j; ++i)
        ctx.out.data[i + j * cols] = ctx.out.data[j + i * cols];
    return;
  }
  const double* a_ptr = ctx.in[0].data;
  double* o_ptr = ctx.out.data;
  const CMapM a(a_ptr, rows, cols);
  if (!dense_blas::buffers_overlap(o_ptr, cols * cols, a_ptr, rows * cols)) {
    MapM(o_ptr, cols, cols).noalias() = a.transpose() * a;
  } else {
    ScratchMark mark(ctx_scratch(ctx));
    MapM tmp(mark.alloc<double>(static_cast<size_t>(cols) *
                                static_cast<size_t>(cols)),
             cols, cols);
    tmp.noalias() = a.transpose() * a;
    MapM(o_ptr, cols, cols) = tmp;
  }
}
// Stan Math's crossprod(A) is tcrossprod(A'), whose reverse pass adds
// (G + G') A' to the adjoint of A'. The same product, transposed into the
// adjoint of A; G is not assumed symmetric, so no factor of 1/2.
void crossprod_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (rows == 0 || cols == 0) return;
  const CMapM a(ctx.in[0].data, rows, cols);
  const CMapM g(ctx.out_adj_vec.data, cols, cols);
  ScratchMark mark(ctx_scratch(ctx));
  MapM gsym(
      mark.alloc<double>(static_cast<size_t>(cols) * static_cast<size_t>(cols)),
      cols, cols);
  MapM at_adj(
      mark.alloc<double>(static_cast<size_t>(cols) * static_cast<size_t>(rows)),
      cols, rows);
  gsym.noalias() = g + g.transpose();
  at_adj.noalias() = gsym * a.transpose();
  MapM(ctx.in_adj[0].data, rows, cols) += at_adj.transpose();
}

// ---- multiply_lower_tri_self_transpose(L): out = tril(L) * tril(L)' -------
// idata = {rows, cols}. The upper triangle is dropped, not read: a plain
// L * L' agrees only when L already has zeros above the diagonal, which a
// cholesky_factor_* parameter does and an ordinary matrix does not. The
// product is triangular times dense, as Stan Math's var overload computes
// the value; an eigendecomposition downstream can amplify any other
// rounding of it far beyond the accuracy contract.
void mlt_self_transpose_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const MatD masked =
      CMapM(ctx.in[0].data, rows, cols).triangularView<Eigen::Lower>();
  MapM(ctx.out.data, rows, rows) =
      masked.triangularView<Eigen::Lower>() * masked.transpose();
}
void mlt_self_transpose_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (!ctx.in_adj[0].data || !rows || !cols) return;
  const CMapM a(ctx.in[0].data, rows, cols);
  const MatD masked = a.triangularView<Eigen::Lower>();
  // Match the existing weighted-sum tape's initially zero output adjoints,
  // then its triangular callback and final input scatter. In particular,
  // direct assignment of the seed would change negative-zero behavior.
  const MatD seed =
      (CMapM(ctx.out_adj_vec.data, rows, rows).array() + 0.0).matrix();
  MatD local = MatD::Zero(rows, cols);
  local += ((seed.transpose() + seed) * masked.triangularView<Eigen::Lower>())
               .triangularView<Eigen::Lower>();
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += local.data()[i];
}

BackwardPrimalReads quad_form_primal_reads(uint8_t variant, uint8_t in_active,
                                           int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  return BackwardPrimalReads{static_cast<uint8_t>(((in_active & 2u) ? 3u : 0u) |
                                                  ((in_active & 1u) ? 2u : 0u)),
                             0};
}

}  // namespace

void register_matrix_product_kernels() {
  register_kernel(OP_QUAD_FORM, Kernel{qf_fwd, qf_bwd, nullptr, nullptr,
                                       quad_form_primal_reads});
  register_kernel(OP_QUAD_FORM_SYM, Kernel{qfs_fwd, qfs_bwd, nullptr, nullptr,
                                           quad_form_primal_reads});
  register_kernel(OP_GEMM, Kernel{gemm_fwd, gemm_bwd, nullptr, nullptr,
                                  backward_reads_bilinear});
  register_kernel(OP_CROSSPROD, Kernel{crossprod_fwd, crossprod_bwd, nullptr,
                                       nullptr, backward_reads_in0_only});
  register_kernel(OP_MULT_LOWER_TRI_SELF_TRANSPOSE,
                  Kernel{mlt_self_transpose_fwd, mlt_self_transpose_bwd,
                         nullptr, nullptr, backward_reads_in0_only});
}

}  // namespace stanli
