// quad_form, quad_form_sym, the general matrix product, crossprod and
// multiply_lower_tri_self_transpose, split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/jit_blas.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/fun/quad_form.hpp>
#include <stan/math/prim/fun/quad_form_sym.hpp>

namespace stanli {
namespace {

// ---- quad_form(A, B) ------------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. Variant bit 0 marks a vector
// B, whose result is a scalar.
void qf_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const CMapM a(ctx.in[0].data, n, n);
  if (ctx.variant & 1u)
    ctx.out.data[0] = stan::math::quad_form(a, VecD(CMapV(ctx.in[1].data, n)));
  else
    MapM(ctx.out.data, m, m) =
        stan::math::quad_form(a, CMapM(ctx.in[1].data, n, m));
}
void qf_bwd_impl(KernelCtx& ctx, bool vec) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t n = ctx.idata[0], m = vec ? 1 : ctx.idata[1];
  const CMapM a(ctx.in[0].data, n, n);
  const CMapM b(ctx.in[1].data, n, m);
  MatD g(m, m);
  if (vec) {
    g(0, 0) = ctx.out_adj;
  } else {
    g = CMapM(ctx.out_adj_vec.data, m, m);
  }
  if (ctx.in_adj[0].data)
    MapM(ctx.in_adj[0].data, n, n) += b * g * b.transpose();
  if (ctx.in_adj[1].data)
    MapM(ctx.in_adj[1].data, n, m) +=
        a * b * g.transpose() + a.transpose() * b * g;
}
void qf_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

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
void qfs_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const CMapM a(ctx.in[0].data, n, n);
  if ((ctx.variant & 3u) == 3u) {
    const VecD b = CMapV(ctx.in[1].data, n);
    stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
    stan::math::check_symmetric("quad_form_sym", "A", a);
    const MatD c = b.transpose() * a * b;
    ctx.out.data[0] = (0.5 * (c + c.transpose()))(0, 0);
  } else if (ctx.variant & 1u)
    ctx.out.data[0] =
        stan::math::quad_form_sym(a, VecD(CMapV(ctx.in[1].data, n)));
  else
    MapM(ctx.out.data, m, m) =
        stan::math::quad_form_sym(a, CMapM(ctx.in[1].data, n, m));
}
void qfs_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

// ---- general matrix product: out = A * B ----------------------------------
// idata = {rows_a, cols_a, cols_b}; either side may carry adjoints.
#ifdef STANLI_ACCELERATE
inline bool buffers_overlap(const double* a, int64_t na, const double* b,
                            int64_t nb) {
  if (na <= 0 || nb <= 0 || a == nullptr || b == nullptr) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto a1 = a0 + static_cast<std::uintptr_t>(na) * sizeof(double);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  const auto b1 = b0 + static_cast<std::uintptr_t>(nb) * sizeof(double);
  return a0 < b1 && b0 < a1;
}
inline bool use_blas_gemm(int64_t ra, int64_t ca, int64_t cb) {
  return std::min({ra, ca, cb}) >= blas::thresholds().gemm_min_dim &&
         blas::active();
}
#endif
void gemm_fwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = ctx.idata[0], ca = ctx.idata[1], cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (use_blas_gemm(ra, ca, cb) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[0].data, ra * ca) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[1].data, ca * cb)) {
    blas::gemm(false, false, ra, cb, ca, 1.0, ctx.in[0].data, ra,
               ctx.in[1].data, ca, 0.0, ctx.out.data, ra);
    return;
  }
#elif defined(STANLI_HAS_JIT_BLAS)
  if (jit_blas::use_gemm(ra, cb, ca) &&
      !jit_blas::buffers_overlap(ctx.out.data, ra * cb, ctx.in[0].data,
                                 ra * ca) &&
      !jit_blas::buffers_overlap(ctx.out.data, ra * cb, ctx.in[1].data,
                                 ca * cb)) {
    if (jit_blas::gemm(false, false, ra, cb, ca, 1.0, ctx.in[0].data, ra,
                       ctx.in[1].data, ca, 0.0, ctx.out.data, ra))
      return;
  }
#endif
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  MapM(ctx.out.data, ra, cb) = A * B;
}
void gemm_bwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = ctx.idata[0], ca = ctx.idata[1], cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (use_blas_gemm(ra, ca, cb)) {
    const double* dO = ctx.out_adj_vec.data;
    const bool ok0 =
        !ctx.in_adj[0].data ||
        (!buffers_overlap(ctx.in_adj[0].data, ra * ca, dO, ra * cb) &&
         !buffers_overlap(ctx.in_adj[0].data, ra * ca, ctx.in[1].data,
                          ca * cb));
    const bool ok1 =
        !ctx.in_adj[1].data ||
        (!buffers_overlap(ctx.in_adj[1].data, ca * cb, ctx.in[0].data,
                          ra * ca) &&
         !buffers_overlap(ctx.in_adj[1].data, ca * cb, dO, ra * cb));
    if (ok0 && ok1) {
      if (ctx.in_adj[0].data)
        blas::gemm(false, true, ra, ca, cb, 1.0, dO, ra, ctx.in[1].data, ca,
                   1.0, ctx.in_adj[0].data, ra);
      if (ctx.in_adj[1].data)
        blas::gemm(true, false, ca, cb, ra, 1.0, ctx.in[0].data, ra, dO, ra,
                   1.0, ctx.in_adj[1].data, ca);
      return;
    }
  }
#elif defined(STANLI_HAS_JIT_BLAS)
  if (jit_blas::use_gemm(ra, cb, ca)) {
    const double* dO = ctx.out_adj_vec.data;
    const bool ok0 =
        !ctx.in_adj[0].data ||
        (!jit_blas::buffers_overlap(ctx.in_adj[0].data, ra * ca, dO, ra * cb) &&
         !jit_blas::buffers_overlap(ctx.in_adj[0].data, ra * ca, ctx.in[1].data,
                                    ca * cb));
    const bool ok1 =
        !ctx.in_adj[1].data ||
        (!jit_blas::buffers_overlap(ctx.in_adj[1].data, ca * cb, ctx.in[0].data,
                                    ra * ca) &&
         !jit_blas::buffers_overlap(ctx.in_adj[1].data, ca * cb, dO, ra * cb));
    if (ok0 && ok1) {
      bool ok = true;
      if (ctx.in_adj[0].data)
        ok = jit_blas::gemm(false, true, ra, ca, cb, 1.0, dO, ra,
                            ctx.in[1].data, ca, 1.0, ctx.in_adj[0].data, ra);
      if (ok && ctx.in_adj[1].data)
        ok = jit_blas::gemm(true, false, ca, cb, ra, 1.0, ctx.in[0].data, ra,
                            dO, ra, 1.0, ctx.in_adj[1].data, ca);
      if (ok) return;
    }
  }
#endif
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
#if defined(STANLI_HAS_JIT_BLAS) && !defined(STANLI_ACCELERATE)
  if (jit_blas::use_gemm(cols, cols, rows) &&
      !jit_blas::buffers_overlap(ctx.out.data, cols * cols, ctx.in[0].data,
                                 rows * cols) &&
      jit_blas::syrk(true, true, cols, rows, 1.0, ctx.in[0].data, rows, 0.0,
                     ctx.out.data, cols)) {
    for (int64_t j = 1; j < cols; ++j)
      for (int64_t i = 0; i < j; ++i)
        ctx.out.data[i + j * cols] = ctx.out.data[j + i * cols];
    return;
  }
#endif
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
