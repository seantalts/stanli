// quad_form, quad_form_sym, the general matrix product, crossprod and
// multiply_lower_tri_self_transpose, split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/stanlir_matprop.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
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
      stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
      stan::math::check_symmetric("quad_form_sym", "A", a);
    } else {
      stan::math::check_multiplicable("quad_form", "A", a, "B", b);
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
      tmp.noalias() = a.transpose() * b;
      const double c = tmp.dot(b);
      ctx.out.data[0] = 0.5 * (c + c);
    } else {
      tmp.noalias() = a * b;
      ctx.out.data[0] = b.dot(tmp);
    }
    return;
  }
  const CMapM b(ctx.in[1].data, n, m);
  if (sym) {
    stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
    stan::math::check_symmetric("quad_form_sym", "A", a);
  } else {
    stan::math::check_multiplicable("quad_form", "A", a, "B", b);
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
  bta.noalias() = b.transpose() * a;
  c.noalias() = bta * b;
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
      MapM dA(ctx.in_adj[0].data, n, n);
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
          n, n);
      tmp = (bv * g) * bv.transpose();
      dA += tmp;
    }
    if (need_b) {
      Eigen::Map<VecD> ab(mark.alloc<double>(static_cast<size_t>(n)), n);
      ab.noalias() = a * bv;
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
        atb.noalias() = a.transpose() * bv;
        Eigen::Map<VecD> tmp(mark.alloc<double>(static_cast<size_t>(n)), n);
        tmp.noalias() = ab * g;
        tmp.noalias() += atb * g;
        dB += tmp;
      }
    }
    return;
  }
  const CMapM g(ctx.out_adj_vec.data, m, m);
  if (n <= 4 && m <= 4) {
    if (need_a) {
      FMat4 bg(n, m), tmp(n, n);
      bg = b * g;
      tmp = bg * b.transpose();
      MapM(ctx.in_adj[0].data, n, n) += tmp;
    }
    if (need_b) {
      FMat4 ab(n, m), t1(n, m), t2(n, m);
      ab = a * b;
      t1 = ab * g.transpose();
      if (exact_sym) {
        t2 = ab * g;
      } else {
        FMat4 atb(n, m);
        atb = a.transpose() * b;
        t2 = atb * g;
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
    bg = b * g;
    tmp = bg * b.transpose();
    MapM(ctx.in_adj[0].data, n, n) += tmp;
  }
  if (need_b) {
    AMapM ab(mark.alloc<double>(nm), n, m);
    AMapM t1(mark.alloc<double>(nm), n, m);
    AMapM t2(mark.alloc<double>(nm), n, m);
    ab = a * b;
    t1 = ab * g.transpose();
    if (exact_sym) {
      t2 = ab * g;
    } else {
      AMapM atb(mark.alloc<double>(nm), n, m);
      atb = a.transpose() * b;
      t2 = atb * g;
    }
    MapM(ctx.in_adj[1].data, n, m) += t1 + t2;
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
        std::copy_n(B_ptr, n * cb, O_ptr);
        if (dense_blas::trmm_lower_left(false, n, cb, 1.0, A_ptr, n, O_ptr, n))
          return;
      }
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
    MapM(O_ptr, ra, n).noalias() = A * B.triangularView<Tri>();
    return;
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM tmp(mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(n)),
           ra, n);
  tmp.noalias() = A * B.triangularView<Tri>();
  MapM(O_ptr, ra, n) = tmp;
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
      CMapM dO(dO_ptr, n, cb);
      CMapM B(B_ptr, n, cb);
      if (!overlap) {
        MapM(dA_ptr, n, n) += dO * B.transpose();
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        MapM tmp(
            mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
            n, n);
        tmp.noalias() = dO * B.transpose();
        MapM(dA_ptr, n, n) += tmp;
      }
    } else if (!overlap && cb <= 8) {
      for (int64_t j = 0; j < n; ++j) {
        double* col = dA_ptr + j * n;
        const int64_t i_lo = (Tri == Eigen::Lower) ? j : 0;
        const int64_t i_hi = (Tri == Eigen::Lower) ? n : j + 1;
        for (int64_t k = 0; k < cb; ++k) {
          const double b_jk = B_ptr[j + k * n];
          const double* dO_k = dO_ptr + k * n;
          for (int64_t i = i_lo; i < i_hi; ++i) col[i] += dO_k[i] * b_jk;
        }
      }
    } else if (!overlap) {
      CMapM dO(dO_ptr, n, cb);
      CMapM B(B_ptr, n, cb);
      MapM(dA_ptr, n, n).triangularView<Tri>() += dO * B.transpose();
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
          n, n);
      CMapM dO(dO_ptr, n, cb);
      CMapM B(B_ptr, n, cb);
      tmp.noalias() = dO * B.transpose();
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
    }
    CMapM A(A_ptr, n, n);
    CMapM dO(dO_ptr, n, cb);
    if (!overlap) {
      MapM(dB_ptr, n, cb).noalias() += A.triangularView<Tri>().transpose() * dO;
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(cb)),
          n, cb);
      tmp.noalias() = A.triangularView<Tri>().transpose() * dO;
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
    CMapM dO(dO_ptr, ra, n);
    CMapM B(B_ptr, n, n);
    if (!overlap) {
      MapM(dA_ptr, ra, n).noalias() += dO * B.triangularView<Tri>().transpose();
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(ra) * static_cast<size_t>(n)),
          ra, n);
      tmp.noalias() = dO * B.triangularView<Tri>().transpose();
      MapM(dA_ptr, ra, n) += tmp;
    }
  }
  if (ctx.in_adj[1].data) {
    double* dB_ptr = ctx.in_adj[1].data;
    const bool overlap =
        dense_blas::buffers_overlap(dB_ptr, n * n, A_ptr, ra * n) ||
        dense_blas::buffers_overlap(dB_ptr, n * n, dO_ptr, ra * n);
    CMapM A(A_ptr, ra, n);
    CMapM dO(dO_ptr, ra, n);
    if (full_adj) {
      if (!overlap) {
        MapM(dB_ptr, n, n) += A.transpose() * dO;
      } else {
        ScratchMark mark(ctx_scratch(ctx));
        MapM tmp(
            mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
            n, n);
        tmp.noalias() = A.transpose() * dO;
        MapM(dB_ptr, n, n) += tmp;
      }
    } else if (!overlap) {
      MapM(dB_ptr, n, n).triangularView<Tri>() += A.transpose() * dO;
    } else {
      ScratchMark mark(ctx_scratch(ctx));
      MapM tmp(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n)),
          n, n);
      tmp.noalias() = A.transpose() * dO;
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
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  MapM(ctx.out.data, ra, cb) = A * B;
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
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  CMapM dO(ctx.out_adj_vec.data, ra, cb);
  if (ctx.in_adj[0].data)
    MapM(ctx.in_adj[0].data, ra, ca) += dO * B.transpose();
  if (ctx.in_adj[1].data)
    MapM(ctx.in_adj[1].data, ca, cb) += A.transpose() * dO;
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
  const CMapM a(ctx.in[0].data, rows, cols);
  MapM(ctx.out.data, cols, cols) = a.transpose() * a;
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
  const Eigen::MatrixXd at_adj = (g + g.transpose()) * a.transpose();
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
