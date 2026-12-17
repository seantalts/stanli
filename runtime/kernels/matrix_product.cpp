// quad_form, quad_form_sym, the general matrix product, crossprod and
// multiply_lower_tri_self_transpose, split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/err/check_multiplicable.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/fun/crossprod.hpp>
#include <stan/math/prim/fun/multiply_lower_tri_self_transpose.hpp>
#include <stan/math/prim/fun/quad_form.hpp>
#include <stan/math/prim/fun/quad_form_sym.hpp>
#include <stan/math/prim/fun/tcrossprod.hpp>
#include <stan/math/rev/fun/multiply_lower_tri_self_transpose.hpp>
#include <stan/math/rev/fun/quad_form.hpp>
#include <stan/math/rev/fun/quad_form_sym.hpp>
#include <stan/math/rev/fun/tcrossprod.hpp>

namespace stanli {
namespace {

// ---- quad_form(A, B) ------------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. Variant bits match the
// quad_form_sym convention: bit 0 marks vector B and bit 1 marks an active
// expression. The active vector overload associates B' * A * B, whereas the
// primitive overload uses B.dot(A * B).
template <int N, typename A, typename B>
FixM<N == Eigen::Dynamic ? Eigen::Dynamic : 1,
     N == Eigen::Dynamic ? Eigen::Dynamic : 1>
quad_vec_chain(const A& a, const B& b) {
  if constexpr (N == Eigen::Dynamic) {
    return b.transpose() * a * b;
  } else {
    const FixM<1, N> t = b.transpose() * a + FixM<1, N>::Zero();
    return t * b;
  }
}
template <int N, int M, bool Vec>
void qf_fwd_t(KernelCtx& ctx) {
  constexpr int K = (N == Eigen::Dynamic) ? Eigen::Dynamic : (Vec ? 1 : M);
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  if constexpr (!Vec) {
    const FixCMap<N, M> b(ctx.in[1].data, n, m);
    if constexpr (N == 2) {
      stan::math::check_square("quad_form", "A", a);
      stan::math::check_multiplicable("quad_form", "A", a, "B", b);
      FixMap<M, M>(ctx.out.data, m, m) =
          b.transpose() * a * b + FixM<M, M>::Zero();
    } else {
      FixMap<M, M>(ctx.out.data, m, m) = stan::math::quad_form(a, b);
    }
  } else {
    const FixM<N, 1> b = Eigen::Map<const FixM<N, 1>>(ctx.in[1].data, n);
    if (!(ctx.variant & 2u)) {
      if constexpr (N == Eigen::Dynamic) {
        ctx.out.data[0] = stan::math::quad_form(a, b);
      } else {
        stan::math::check_square("quad_form", "A", a);
        stan::math::check_multiplicable("quad_form", "A", a, "B", b);
        const FixM<N, 1> y = a * b + FixM<N, 1>::Zero();
        ctx.out.data[0] = b.dot(y);
      }
      return;
    }
    stan::math::check_square("quad_form", "A", a);
    stan::math::check_multiplicable("quad_form", "A", a, "B", b);
    const FixM<K, K> c = quad_vec_chain<N>(a, b);
    ctx.out.data[0] = c(0, 0);
  }
}
template <typename F>
void qf_shape_dispatch(const KernelCtx& ctx, F&& f) {
  const int64_t n = ctx.idata[0];
  const bool vec = ctx.variant & 1u;
  if (n == 2 && fixed_small_matrices()) {
    if (vec) return f(IntC<2>{}, IntC<1>{}, std::true_type{});
    if (ctx.idata[1] == 2) return f(IntC<2>{}, IntC<2>{}, std::false_type{});
  }
  if (vec) return f(IntC<-1>{}, IntC<-1>{}, std::true_type{});
  f(IntC<-1>{}, IntC<-1>{}, std::false_type{});
}
void qf_fwd(KernelCtx& ctx) {
  qf_shape_dispatch(
      ctx, [&](auto N, auto M, auto Vec) { qf_fwd_t<N, M, Vec>(ctx); });
}
template <int N, int M>
void qf_bwd_t(KernelCtx& ctx, bool vec) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t n = ctx.idata[0], m = vec ? 1 : ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  const FixCMap<N, M> b(ctx.in[1].data, n, m);
  FixM<M, M> g(m, m);
  if (vec) {
    g(0, 0) = ctx.out_adj;
  } else {
    g = FixCMap<M, M>(ctx.out_adj_vec.data, m, m);
  }
  if (ctx.in_adj[0].data)
    FixMap<N, N>(ctx.in_adj[0].data, n, n) += b * g * b.transpose();
  if (ctx.in_adj[1].data)
    FixMap<N, M>(ctx.in_adj[1].data, n, m) +=
        a * b * g.transpose() + a.transpose() * b * g;
}
void qf_bwd_impl(KernelCtx& ctx, bool vec) {
  with_small_nm(ctx.idata[0], vec ? 1 : ctx.idata[1],
                [&](auto N, auto M) { qf_bwd_t<N, M>(ctx, vec); });
}
void qf_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

// ---- quad_form_sym(A, B) --------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. The output is the m x m
// matrix 0.5 * (C + C') with C = B' A B, or the single scalar extracted from
// that 1 x 1 symmetrised matrix when B is a reverse-mode vector. The latter
// still performs the add and multiply: although algebraically redundant,
// those operations affect IEEE overflow and must match CmdStan exactly.
// stan-math checks A for symmetry and throws what CmdStan would when it is
// not.
//
// Variant bit 0 says the second operand is a vector; bit 1 says CmdStan
// would have typed this expression `var`. Only the vector overload needs
// that second bit, because stan-math associates it two ways: prim computes
// B.dot(A * B), a gemv and then a dot, while the rev path builds a
// quad_form_vari over a column vector and evaluates B' * A * B, grouping
// from the other end. The matrix overload has one association in both.
template <int N, int M, bool Vec>
void qfs_fwd_t(KernelCtx& ctx) {
  constexpr int K = (N == Eigen::Dynamic) ? Eigen::Dynamic : (Vec ? 1 : M);
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  if constexpr (!Vec) {
    const FixCMap<N, M> b(ctx.in[1].data, n, m);
    if constexpr (N == 2) {
      stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
      stan::math::check_symmetric("quad_form_sym", "A", a);
      const FixM<M, M> ret = b.transpose() * a * b + FixM<M, M>::Zero();
      FixMap<M, M>(ctx.out.data, m, m) = 0.5 * (ret + ret.transpose());
    } else {
      FixMap<M, M>(ctx.out.data, m, m) = stan::math::quad_form_sym(a, b);
    }
  } else {
    const FixM<N, 1> b = Eigen::Map<const FixM<N, 1>>(ctx.in[1].data, n);
    if (!(ctx.variant & 2u)) {
      if constexpr (N == Eigen::Dynamic) {
        ctx.out.data[0] = stan::math::quad_form_sym(a, b);
      } else {
        stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
        stan::math::check_symmetric("quad_form_sym", "A", a);
        const FixM<N, 1> y = a * b + FixM<N, 1>::Zero();
        ctx.out.data[0] = b.dot(y);
      }
      return;
    }
    stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
    stan::math::check_symmetric("quad_form_sym", "A", a);
    FixM<K, K> c = quad_vec_chain<N>(a, b);
    const FixM<K, K> sym = 0.5 * (c + c.transpose());
    c = sym;
    ctx.out.data[0] = c(0, 0);
  }
}
void qfs_fwd(KernelCtx& ctx) {
  qf_shape_dispatch(
      ctx, [&](auto N, auto M, auto Vec) { qfs_fwd_t<N, M, Vec>(ctx); });
}
void qfs_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

// ---- general matrix product: out = A * B ----------------------------------
// idata = {rows_a, cols_a, cols_b}; either side may carry adjoints.
// Dynamic lengths can give a matrix-vector product a live row count below
// idata[0]; the left operand then holds its live entries packed at the front.
int64_t gemm_rows(const KernelCtx& ctx, int64_t live) {
  return ctx.dyn_lengths ? live : ctx.idata[0];
}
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
  const int64_t ra = gemm_rows(ctx, ctx.out.len),
                ca = live_product_cols(ctx, 3), cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_gemm(ra, ca, cb) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[0].data, ra * ca) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[1].data, ca * cb)) {
    blas::gemm(false, false, ra, cb, ca, 1.0, ctx.in[0].data, ra,
               ctx.in[1].data, ca, 0.0, ctx.out.data, ra);
    return;
  }
#endif
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  MapM(ctx.out.data, ra, cb) = A * B;
}
void gemm_bwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = gemm_rows(ctx, ctx.out_adj_vec.len),
                ca = live_product_cols(ctx, 3), cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_gemm(ra, ca, cb)) {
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
#endif
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  CMapM dO(ctx.out_adj_vec.data, ra, cb);
  const auto scalar_adjoint = dO.unaryExpr([](double value) { return value; });
  // The mixed Stan Math overloads consume Matrix<var>::adj_op() directly;
  // only the two-active-input overload evaluates that view into doubles.
  if (ctx.in_adj[0].data) {
    if (ctx.in_adj[1].data)
      MapM(ctx.in_adj[0].data, ra, ca) += dO * B.transpose();
    else
      MapM(ctx.in_adj[0].data, ra, ca) += scalar_adjoint * B.transpose();
  }
  if (ctx.in_adj[1].data) {
    if (ctx.in_adj[0].data)
      MapM(ctx.in_adj[1].data, ca, cb) += A.transpose() * dO;
    else
      MapM(ctx.in_adj[1].data, ca, cb) += A.transpose() * scalar_adjoint;
  }
}
template <int CB>
void gemm_fwd_2x2(KernelCtx& ctx) {
  const int64_t cb = ctx.idata[2];
  FixCMap<2, 2> A(ctx.in[0].data, 2, 2);
  FixCMap<2, CB> B(ctx.in[1].data, 2, cb);
  FixMap<2, CB>(ctx.out.data, 2, cb) = (A * B).eval() + FixM<2, CB>::Zero();
}
template <int CB>
void gemm_bwd_2x2(KernelCtx& ctx) {
  const int64_t cb = ctx.idata[2];
  FixCMap<2, 2> A(ctx.in[0].data, 2, 2);
  FixCMap<2, CB> B(ctx.in[1].data, 2, cb);
  FixCMap<2, CB> dO(ctx.out_adj_vec.data, 2, cb);
  const auto scalar_adjoint = dO.unaryExpr([](double value) { return value; });
  if (ctx.in_adj[0].data) {
    FixMap<2, 2> dA(ctx.in_adj[0].data, 2, 2);
    if (ctx.in_adj[1].data)
      dA += dO * B.transpose();
    else
      dA += scalar_adjoint * B.transpose();
  }
  if (ctx.in_adj[1].data) {
    FixMap<2, CB> dB(ctx.in_adj[1].data, 2, cb);
    if (ctx.in_adj[0].data)
      dB += A.transpose() * dO;
    else
      dB += A.transpose() * scalar_adjoint;
  }
}
bool gemm_is_2x2(const KernelCtx& ctx) {
  return fixed_small_matrices() && !ctx.dyn_lengths && ctx.idata[0] == 2 &&
         ctx.idata[1] == 2 && (ctx.idata[2] == 1 || ctx.idata[2] == 2);
}
void gemm_fwd(KernelCtx& ctx) {
  // A data X that pass_sparse_data_products compressed.
  if (ctx.udata != nullptr && sparse_gemm_forward(ctx)) return;
  if (!gemm_is_2x2(ctx)) return gemm_fwd_dynamic(ctx);
  ctx.idata[2] == 1 ? gemm_fwd_2x2<1>(ctx) : gemm_fwd_2x2<2>(ctx);
}
void gemm_bwd(KernelCtx& ctx) {
  if (ctx.udata != nullptr && sparse_gemm_backward(ctx)) return;
  if (!gemm_is_2x2(ctx)) return gemm_bwd_dynamic(ctx);
  ctx.idata[2] == 1 ? gemm_bwd_2x2<1>(ctx) : gemm_bwd_2x2<2>(ctx);
}

// ---- crossprod(A): out = A' * A ------------------------------------------
// idata = {rows, cols}; variant bit 0 records an autodiff result. Stan Math's
// double overload uses a symmetric rank update, while its reverse-mode
// overload computes the value as a general matrix product. Both groupings are
// observable, so forward-only evaluation takes the former and a gradient
// evaluation takes the latter, matching the overload CmdStan instantiates.
void crossprod_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const CMapM a(ctx.in[0].data, rows, cols);
  if ((ctx.variant & 1u) && !values_only(ctx))
    MapM(ctx.out.data, cols, cols) = a.transpose() * a;
  else
    MapM(ctx.out.data, cols, cols) = stan::math::crossprod(a);
}
void crossprod_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  nary_bwd(ctx, [rows, cols](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), rows, cols);
    return stan::math::crossprod(a);
  });
}

// ---- multiply_lower_tri_self_transpose(L): out = tril(L) * tril(L)' -------
// idata = {rows, cols}; variant bit 0 records an autodiff result. The upper
// triangle is dropped, not read: a plain L * L' agrees only when L already
// has zeros above the diagonal, which a cholesky_factor_* parameter does and
// an ordinary matrix does not. As with crossprod the two stan-math overloads
// group the arithmetic differently -- the double one accumulates each entry
// as a dot product over the shared head of two columns, the reverse-mode one
// masks first and forms a triangular-times-dense product -- so a forward-only
// evaluation takes the former and a gradient evaluation the latter.
void mlt_self_transpose_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const CMapM a(ctx.in[0].data, rows, cols);
  if ((ctx.variant & 1u) && !values_only(ctx)) {
    const MatD masked = a.triangularView<Eigen::Lower>();
    MapM(ctx.out.data, rows, rows) =
        masked.triangularView<Eigen::Lower>() * masked.transpose();
  } else {
    MapM(ctx.out.data, rows, rows) =
        stan::math::multiply_lower_tri_self_transpose(a);
  }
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
