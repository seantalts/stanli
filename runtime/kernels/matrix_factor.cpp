// cholesky_decompose, inverse, inverse_spd, log_determinant and ldlt_d, split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <cstddef>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__) || defined(__x86_64__) || \
    defined(_M_X64)
#include <immintrin.h>
#endif
#include <stanli/jit_small_linalg.hpp>
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>

namespace stanli {
namespace {

// ---- cholesky_decompose(A) ------------------------------------------------
// The blocked reverse pass of Stan Math's cholesky_lambda (Iain Murray,
// "Differentiation of the Cholesky decomposition", 2016), step for step,
// with each block operation a dense BLAS call. Blocks are views into the
// n x n factor L and the working adjoint W, both column-major with leading
// dimension n; W starts as the lower triangle of the output adjoint.
void chol_dense_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const double* L = ctx.out.data;
  ScratchMark mark(ctx_scratch(ctx));
  double* W = mark.arena()->alloc<double>(static_cast<size_t>(n * n));
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = 0; r < n; ++r)
      W[r + c * n] = r >= c ? ctx.out_adj_vec.data[r + c * n] : 0.0;
  const auto at = [n](auto* base, int64_t r, int64_t c) {
    return base + r + c * n;
  };
  int64_t block = std::max<int64_t>(n / 8, 8);
  block = std::min<int64_t>(block, 128);
  for (int64_t k = n; k > 0; k -= block) {
    const int64_t j = std::max<int64_t>(0, k - block);
    const int64_t nb = k - j, mb = n - k;
    const double* R = at(L, j, 0);  // nb x j
    const double* D = at(L, j, j);  // nb x nb, lower
    const double* B = at(L, k, 0);  // mb x j
    const double* C = at(L, k, j);  // mb x nb
    double* R_adj = at(W, j, 0);
    double* D_adj = at(W, j, j);
    double* B_adj = at(W, k, 0);
    double* C_adj = at(W, k, j);
    if (mb > 0) {
      dense_blas::trsm_lower(false, false, mb, nb, 1.0, D, n, C_adj, n);
      dense_blas::gemm(false, false, mb, j, nb, -1.0, C_adj, n, R, n, 1.0,
                       B_adj, n);
      dense_blas::gemm(true, false, nb, nb, mb, -1.0, C_adj, n, C, n, 1.0,
                       D_adj, n);
    }
    // D_adj = D' * tril(D_adj), then copy its lower triangle to the upper.
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = 0.0;
    dense_blas::trmm_lower_left(true, nb, nb, 1.0, D, n, D_adj, n);
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = D_adj[c + r * n];
    dense_blas::trsm_lower(true, true, nb, nb, 1.0, D, n, D_adj, n);
    dense_blas::trsm_lower(false, false, nb, nb, 1.0, D, n, D_adj, n);
    dense_blas::gemm(true, false, nb, j, mb, -1.0, C_adj, n, B, n, 1.0, R_adj,
                     n);
    dense_blas::symm_lower_left(nb, j, -1.0, D_adj, n, R, n, 1.0, R_adj, n);
    for (int64_t d = 0; d < nb; ++d) D_adj[d + d * n] *= 0.5;
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = c; r < n; ++r) adj[r + c * n] += W[r + c * n];
}

// For a matrix statically proven symmetric (e.g. from OP_GP_COV), finite
// entries already satisfy a(i,j) == a(j,i) bit-identically. A single
// contiguous isfinite scan avoids the strided check_symmetric loop; any
// non-finite entry falls back to Stan Math's exact checks and error text.
void check_cholesky_input(const KernelCtx& ctx, const char* function,
                          const CMapM& a, int64_t n) {
  if (ctx.variant & kCholKnownSymmetric) {
    uint32_t nonfinite = 0;
    const double* p = a.data();
    const int64_t total = n * n;
    for (int64_t i = 0; i < total; ++i) nonfinite |= !std::isfinite(p[i]);
    if (!nonfinite) return;
  }
  stanli::checks::check_symmetric(function, "m", a);
  stanli::checks::check_not_nan(function, "m", a);
}

void chol_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (dense_blas::use_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    check_cholesky_input(ctx, function, a, n);
    double* l = ctx.out.data;
    if (l != a.data()) std::copy(a.data(), a.data() + n * n, l);
    const int info = dense_blas::potrf_lower(n, l, n);
    if (info >= 0) {
      bool positive = info == 0;
      for (int64_t j = 0; j < n; ++j) {
        positive = positive && l[j + j * n] > 0.0;
        for (int64_t i = 0; i < j; ++i) l[i + j * n] = 0.0;
      }
      if (!positive)
        stanli::checks::throw_domain_error(function, "Matrix",
                                           " is not positive definite", "m");
      return;
    }
  }
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  // Register-resident unrolled veclift Cholesky covers n <= 4; n = 5..16 uses
  // a generic scalar loop that is slower than Eigen LLT on x86-64 (measured
  // +11-13% on 8x8 brms GP/cosy models).
  if (n >= 1 && n <= 4) {
    double* l = ctx.out.data;
    if (jit_small_linalg::potrf_lower(n, ctx.in[0].data, n, l, n,
                                      stanli::checks::kConstraintTolerance) ==
        0)
      return;
  }
#endif
  // Stan Math's cholesky_decompose: the same checks and Eigen's LLT, which
  // here factors the output in place instead of in a new matrix.
  static constexpr const char* function = "cholesky_decompose";
  CMapM a(ctx.in[0].data, n, n);
  check_cholesky_input(ctx, function, a, n);
  MapM l(ctx.out.data, n, n);
  if (l.data() != a.data()) l = a;
  // For n < 32, Eigen::LLT itself dispatches to llt_inplace::unblocked; calling
  // it directly preserves bitwise parity with Stan Math while skipping wrapper
  // overhead. For n >= 32, Eigen::LLT uses blocked factorization.
  const bool ok =
      (n < 32)
          ? (Eigen::internal::llt_inplace<double, Eigen::Lower>::unblocked(l) ==
                 -1 &&
             (l.diagonal().array() > 0.0).all())
          : (Eigen::LLT<Eigen::Ref<MatD>>(l).info() == Eigen::Success &&
             (l.diagonal().array() > 0.0).all());
  if (!ok)
    stanli::checks::throw_domain_error(function, "Matrix",
                                       " is not positive definite", "m");
  l.triangularView<Eigen::StrictlyUpper>().setZero();
}
// Fast scalar reverse pass for Cholesky (L = chol(A)) when n <= 2.
void chol_bwd_small(KernelCtx& ctx, int64_t n) {
  const double* L_A = ctx.out.data;
  const double* L_adj = ctx.out_adj_vec.data;
  double* adj = ctx.in_adj[0].data;
  if (n == 0) return;
  if (n == 1) {
    adj[0] += 0.5 * L_adj[0] / L_A[0];
    return;
  }
  const double l00 = L_A[0], l10 = L_A[1], l11 = L_A[3];
  double g00 = L_adj[0], g10 = L_adj[1], g11 = L_adj[3];
  const double a11 = 0.5 * g11 / l11;
  g10 -= a11 * l10;
  g10 -= a11 * l10;
  const double a10 = g10 / l00;
  g00 -= g10 * l10 / l00;
  const double a00 = 0.5 * g00 / l00;
  adj[0] += a00;
  adj[1] += a10;
  adj[2] += 0.0;
  adj[3] += a11;
}
// Stan Math's blocked cholesky_lambda (Iain Murray, "Differentiation of
// the Cholesky decomposition", 2016) expression for expression, on the
// saved factor and adjoint seed, backed by the scratch arena.
void chol_bwd_blocked_core(const double* L_data, const double* G_data,
                           int64_t n, double* dst_adj, ScratchArena* arena) {
  using Eigen::Lower;
  using Eigen::StrictlyUpper;
  using Eigen::Upper;
  const CMapM L_A(L_data, n, n);
  const int M_ = static_cast<int>(n);
  int block_size_ = std::max(M_ / 8, 8);
  block_size_ = std::min(block_size_, 128);
  ScratchMark mark(arena);
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t bb =
      static_cast<size_t>(block_size_) * static_cast<size_t>(block_size_);
  double* tmp_d_ptr = mark.alloc<double>(bb);
  MapM L_adj(mark.alloc_zero<double>(nn), n, n);
  L_adj.triangularView<Lower>() = CMapM(G_data, n, n);
  for (int k = M_; k > 0; k -= block_size_) {
    const int j = std::max(0, k - block_size_);
    const int nb = k - j;
    const int mb = M_ - k;
    auto R = L_A.block(j, 0, nb, j);
    const double* L_jj = L_A.data() + j + static_cast<ptrdiff_t>(j) * n;
    auto B = L_A.block(k, 0, mb, j);
    auto C = L_A.block(k, j, mb, nb);
    auto R_adj = L_adj.block(j, 0, nb, j);
    auto D_adj = L_adj.block(j, j, nb, nb);
    auto B_adj = L_adj.block(k, 0, mb, j);
    auto C_adj = L_adj.block(k, j, mb, nb);
    if (mb > 0) {
      dense_blas::portable::trsm(false, true, false, false, mb, nb, 1.0, L_jj,
                                 n, C_adj.data(), n);
      if (j > 0) {
        ScratchMark inner(arena);
        MapM b_tmp(inner.alloc<double>(static_cast<size_t>(mb) *
                                       static_cast<size_t>(j)),
                   mb, j);
        eigen_dgemm_into(b_tmp.data(), mb, j, nb, C_adj.data(), n, false,
                         R.data(), n, false, 1.0, 0.0);
        B_adj.noalias() -= b_tmp;
      }
      MapM d_tmp(tmp_d_ptr, nb, nb);
      eigen_dgemm_into(d_tmp.data(), nb, nb, mb, C_adj.data(), n, true,
                       C.data(), n, false, 1.0, 0.0);
      D_adj.noalias() -= d_tmp;
    }
    for (int col = 1; col < nb; ++col) {
      double* p = D_adj.data() + static_cast<ptrdiff_t>(col) * n;
      for (int row = 0; row < col; ++row) p[row] = 0.0;
    }
    MapM tmp_d(tmp_d_ptr, nb, nb);
    eigen_dgemm_into(tmp_d.data(), nb, nb, nb, L_jj, n, true, D_adj.data(), n,
                     false, 1.0, 0.0);
    D_adj = tmp_d;
    D_adj.template triangularView<StrictlyUpper>() =
        D_adj.adjoint().template triangularView<StrictlyUpper>();
    dense_blas::portable::trsm(true, true, true, false, nb, nb, 1.0, L_jj, n,
                               D_adj.data(), n);
    dense_blas::portable::trsm(false, true, false, false, nb, nb, 1.0, L_jj, n,
                               D_adj.data(), n);
    if (j > 0 && mb > 0) {
      ScratchMark inner(arena);
      MapM r_tmp(
          inner.alloc<double>(static_cast<size_t>(nb) * static_cast<size_t>(j)),
          nb, j);
      eigen_dgemm_into(r_tmp.data(), nb, j, mb, C_adj.data(), n, true, B.data(),
                       n, false, 1.0, 0.0);
      R_adj.noalias() -= r_tmp;
    }
    R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
    D_adj.diagonal() *= 0.5;
  }
  MapM(dst_adj, n, n).triangularView<Lower>() += L_adj;
}
// Vectorized Murray inner-loop kernel (4 columns + 1-column tail) using
// explicit SIMD FMA where hardware supports it (ARM64 NEON, x86-64 FMA) and
// non-FMA add/sub/mul otherwise.
#if defined(__clang__)
#define STANLI_MURRAY_NO_VEC _Pragma("clang loop vectorize(disable)")
#elif defined(__GNUC__)
#define STANLI_MURRAY_NO_VEC _Pragma("GCC novector")
#else
#define STANLI_MURRAY_NO_VEC
#endif

[[gnu::cold,
  gnu::noinline]] double murray_dot_in_order(const double* __restrict a,
                                             const double* __restrict b,
                                             int64_t mb) noexcept {
  double acc = 0.0;
  for (int64_t i = 0; i < mb; ++i) acc += a[i] * b[i];
  return acc;
}

template <int kW, typename Vec, typename Load, typename Store, typename Splat,
          typename Fmadd, typename Mul, typename Zero, typename HSum>
[[gnu::always_inline]] inline void murray_dot_scale_vec(
    const double* __restrict C, double* __restrict C_adj, int64_t mb,
    double inv, double& dot_cc, Load load, Store store, Splat splat,
    Fmadd fmadd, Mul mul, Zero zero, HSum hsum) noexcept {
  const Vec vinv = splat(inv);
  Vec vdot = zero();
  int64_t i = 0;
  for (; i + kW <= mb; i += kW) {
    const Vec ci = mul(load(C_adj + i), vinv);
    store(C_adj + i, ci);
    vdot = fmadd(ci, load(C + i), vdot);
  }
  double acc = hsum(vdot);
  STANLI_MURRAY_NO_VEC
  for (; i < mb; ++i) {
    const double ci = C_adj[i] * inv;
    C_adj[i] = ci;
    acc += ci * C[i];
  }
  if (!std::isfinite(acc)) [[unlikely]]
    acc = murray_dot_in_order(C_adj, C, mb);
  dot_cc = acc;
}

template <int kW, typename Vec, typename Load, typename Store, typename Splat,
          typename Fmadd, typename Fnma, typename Zero, typename HSum>
[[gnu::always_inline]] inline void murray_col4_vec(
    const double* __restrict C_adj, const double* __restrict B0,
    const double* __restrict B1, const double* __restrict B2,
    const double* __restrict B3, double* __restrict Ba0, double* __restrict Ba1,
    double* __restrict Ba2, double* __restrict Ba3, int64_t mb, double r0,
    double r1, double r2, double r3, double& d0, double& d1, double& d2,
    double& d3, Load load, Store store, Splat splat, Fmadd fmadd, Fnma fnma,
    Zero zero, HSum hsum) noexcept {
  const Vec vr0 = splat(r0), vr1 = splat(r1);
  const Vec vr2 = splat(r2), vr3 = splat(r3);
  Vec vd0 = zero(), vd1 = zero(), vd2 = zero(), vd3 = zero();
  int64_t i = 0;
  for (; i + kW <= mb; i += kW) {
    const Vec ci = load(C_adj + i);
    store(Ba0 + i, fnma(ci, vr0, load(Ba0 + i)));
    vd0 = fmadd(ci, load(B0 + i), vd0);
    store(Ba1 + i, fnma(ci, vr1, load(Ba1 + i)));
    vd1 = fmadd(ci, load(B1 + i), vd1);
    store(Ba2 + i, fnma(ci, vr2, load(Ba2 + i)));
    vd2 = fmadd(ci, load(B2 + i), vd2);
    store(Ba3 + i, fnma(ci, vr3, load(Ba3 + i)));
    vd3 = fmadd(ci, load(B3 + i), vd3);
  }
  double a0 = hsum(vd0), a1 = hsum(vd1), a2 = hsum(vd2), a3 = hsum(vd3);
  STANLI_MURRAY_NO_VEC
  for (; i < mb; ++i) {
    const double ci = C_adj[i];
    Ba0[i] -= ci * r0;
    a0 += ci * B0[i];
    Ba1[i] -= ci * r1;
    a1 += ci * B1[i];
    Ba2[i] -= ci * r2;
    a2 += ci * B2[i];
    Ba3[i] -= ci * r3;
    a3 += ci * B3[i];
  }
  if (!std::isfinite(a0)) [[unlikely]]
    a0 = murray_dot_in_order(C_adj, B0, mb);
  if (!std::isfinite(a1)) [[unlikely]]
    a1 = murray_dot_in_order(C_adj, B1, mb);
  if (!std::isfinite(a2)) [[unlikely]]
    a2 = murray_dot_in_order(C_adj, B2, mb);
  if (!std::isfinite(a3)) [[unlikely]]
    a3 = murray_dot_in_order(C_adj, B3, mb);
  d0 = a0;
  d1 = a1;
  d2 = a2;
  d3 = a3;
}

template <int kW, typename Vec, typename Load, typename Store, typename Splat,
          typename Fmadd, typename Fnma, typename Zero, typename HSum>
[[gnu::always_inline]] inline void murray_col1_vec(
    const double* __restrict C_adj, const double* __restrict Bj,
    double* __restrict Baj, int64_t mb, double rj, double& dj, Load load,
    Store store, Splat splat, Fmadd fmadd, Fnma fnma, Zero zero,
    HSum hsum) noexcept {
  const Vec vrj = splat(rj);
  Vec vdj = zero();
  int64_t i = 0;
  for (; i + kW <= mb; i += kW) {
    const Vec ci = load(C_adj + i);
    store(Baj + i, fnma(ci, vrj, load(Baj + i)));
    vdj = fmadd(ci, load(Bj + i), vdj);
  }
  double aj = hsum(vdj);
  STANLI_MURRAY_NO_VEC
  for (; i < mb; ++i) {
    const double ci = C_adj[i];
    Baj[i] -= ci * rj;
    aj += ci * Bj[i];
  }
  if (!std::isfinite(aj)) [[unlikely]]
    aj = murray_dot_in_order(C_adj, Bj, mb);
  dj = aj;
}
#undef STANLI_MURRAY_NO_VEC

// Pure C++ column-major rank-1 Murray (2016) reverse pass for Cholesky
// (L = chol(A)). All inner loops over rows i > k are unit-stride with 4-column
// j blocking so C_adj is loaded once per 4 columns. Zero Eigen, zero heap,
// uses only n*n + n scratch doubles. Falls back to chol_bwd_blocked_core if any
// diagonal entry is non-normal/zero/non-finite.
void chol_bwd_murray_col(const double* __restrict L, const double* __restrict G,
                         int64_t n, double* __restrict adj,
                         ScratchArena* arena) {
  ScratchMark mark(arena);
  double* __restrict W = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict inv_d = mark.alloc<double>(static_cast<size_t>(n));
  uint32_t nonfinite = 0;
  for (int64_t c = 0; c < n; ++c) {
    const double d = L[c + c * n];
    const double inv = 1.0 / d;
    // Allow d == +inf (where 1/d == 0 cleanly zeroes that pivot's adjoints
    // without triggering chol_bwd_blocked_core's NaN in solveInPlace).
    if (!(d > 0.0) ||
        (std::isfinite(d) && (!std::isfinite(inv) || inv == 0.0))) {
      chol_bwd_blocked_core(L, G, n, adj, arena);
      return;
    }
    inv_d[c] = inv;
    const double* __restrict gc = G + c * n;
    const double* __restrict lc = L + c * n;
    double* __restrict wc = W + c * n;
    const double gc_diag = gc[c];
    nonfinite |= !std::isfinite(gc_diag);
    wc[c] = gc_diag;
    for (int64_t r = c + 1; r < n; ++r) {
      const double gr = gc[r];
      nonfinite |= !std::isfinite(gr) | !std::isfinite(lc[r]);
      wc[r] = gr;
    }
  }
  if (nonfinite) {
    chol_bwd_blocked_core(L, G, n, adj, arena);
    return;
  }
#if defined(__aarch64__) || defined(_M_ARM64)
  constexpr int kW = 2;
  using Vec = float64x2_t;
  const auto load = [](const double* p) { return vld1q_f64(p); };
  const auto store = [](double* p, Vec v) { vst1q_f64(p, v); };
  const auto splat = [](double x) { return vdupq_n_f64(x); };
  const auto fmadd = [](Vec a, Vec b, Vec c) { return vfmaq_f64(c, a, b); };
  const auto fnma = [](Vec a, Vec b, Vec c) { return vfmsq_f64(c, a, b); };
  const auto mul = [](Vec a, Vec b) { return vmulq_f64(a, b); };
  const auto zero = []() { return vdupq_n_f64(0.0); };
  const auto hsum = [](Vec v) {
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
  };
#elif defined(__AVX2__)
  constexpr int kW = 4;
  using Vec = __m256d;
  const auto load = [](const double* p) { return _mm256_loadu_pd(p); };
  const auto store = [](double* p, Vec v) { _mm256_storeu_pd(p, v); };
  const auto splat = [](double x) { return _mm256_set1_pd(x); };
#if defined(__FMA__)
  const auto fmadd = [](Vec a, Vec b, Vec c) {
    return _mm256_fmadd_pd(a, b, c);
  };
  const auto fnma = [](Vec a, Vec b, Vec c) {
    return _mm256_fnmadd_pd(a, b, c);
  };
#else
  const auto fmadd = [](Vec a, Vec b, Vec c) {
    return _mm256_add_pd(c, _mm256_mul_pd(a, b));
  };
  const auto fnma = [](Vec a, Vec b, Vec c) {
    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
  };
#endif
  const auto mul = [](Vec a, Vec b) { return _mm256_mul_pd(a, b); };
  const auto zero = []() { return _mm256_setzero_pd(); };
  const auto hsum = [](Vec v) {
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, v);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  };
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
  constexpr int kW = 2;
  using Vec = __m128d;
  const auto load = [](const double* p) { return _mm_loadu_pd(p); };
  const auto store = [](double* p, Vec v) { _mm_storeu_pd(p, v); };
  const auto splat = [](double x) { return _mm_set1_pd(x); };
  const auto fmadd = [](Vec a, Vec b, Vec c) {
    return _mm_add_pd(c, _mm_mul_pd(a, b));
  };
  const auto fnma = [](Vec a, Vec b, Vec c) {
    return _mm_sub_pd(c, _mm_mul_pd(a, b));
  };
  const auto mul = [](Vec a, Vec b) { return _mm_mul_pd(a, b); };
  const auto zero = []() { return _mm_setzero_pd(); };
  const auto hsum = [](Vec v) {
    return _mm_cvtsd_f64(v) + _mm_cvtsd_f64(_mm_unpackhi_pd(v, v));
  };
#else
  constexpr int kW = 1;
  using Vec = double;
  const auto load = [](const double* p) { return *p; };
  const auto store = [](double* p, Vec v) { *p = v; };
  const auto splat = [](double x) { return x; };
  const auto fmadd = [](Vec a, Vec b, Vec c) { return c + a * b; };
  const auto fnma = [](Vec a, Vec b, Vec c) { return c - a * b; };
  const auto mul = [](Vec a, Vec b) { return a * b; };
  const auto zero = []() { return 0.0; };
  const auto hsum = [](Vec v) { return v; };
#endif
  for (int64_t k = n - 1; k >= 0; --k) {
    const double inv = inv_d[k];
    const int64_t k1 = k + 1;
    const double* __restrict C = L + k * n + k1;
    double* __restrict C_adj = W + k * n + k1;
    const int64_t mb = n - k1;
    double d_adj = W[k + k * n];
    double dot_cc = 0.0;
    murray_dot_scale_vec<kW, Vec>(C, C_adj, mb, inv, dot_cc, load, store, splat,
                                  fmadd, mul, zero, hsum);
    const double d_raw = d_adj - dot_cc;
    d_adj = d_raw * inv;
    const bool d_ok = std::isfinite(d_adj);
    const double half_d_adj = d_ok ? 0.5 * d_adj : d_raw * (0.5 * inv);
    auto sub_diag = [&](double& w, double dj, double rj) {
      if (d_ok) [[likely]] {
        w -= dj + d_adj * rj;
      } else {
        w -= dj + half_d_adj * rj;
        w -= half_d_adj * rj;
      }
    };
    int64_t j = 0;
    for (; j + 3 < k; j += 4) {
      const double r0 = L[k + (j + 0) * n], r1 = L[k + (j + 1) * n];
      const double r2 = L[k + (j + 2) * n], r3 = L[k + (j + 3) * n];
      double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
      murray_col4_vec<kW, Vec>(
          C_adj, L + (j + 0) * n + k1, L + (j + 1) * n + k1,
          L + (j + 2) * n + k1, L + (j + 3) * n + k1, W + (j + 0) * n + k1,
          W + (j + 1) * n + k1, W + (j + 2) * n + k1, W + (j + 3) * n + k1, mb,
          r0, r1, r2, r3, d0, d1, d2, d3, load, store, splat, fmadd, fnma, zero,
          hsum);
      sub_diag(W[k + (j + 0) * n], d0, r0);
      sub_diag(W[k + (j + 1) * n], d1, r1);
      sub_diag(W[k + (j + 2) * n], d2, r2);
      sub_diag(W[k + (j + 3) * n], d3, r3);
    }
    for (; j < k; ++j) {
      const double rj = L[k + j * n];
      double dj = 0.0;
      murray_col1_vec<kW, Vec>(C_adj, L + j * n + k1, W + j * n + k1, mb, rj,
                               dj, load, store, splat, fmadd, fnma, zero, hsum);
      sub_diag(W[k + j * n], dj, rj);
    }
    W[k + k * n] = half_d_adj;
  }
  for (int64_t c = 0; c < n; ++c) {
    const double* __restrict wc = W + c * n;
    double* __restrict ac = adj + c * n;
    for (int64_t r = c; r < n; ++r) ac[r] += wc[r];
  }
}
void chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (dense_blas::use_cholesky(n)) {
    chol_dense_bwd(ctx);
    return;
  }
  if (n <= 2) return chol_bwd_small(ctx, n);
  chol_bwd_murray_col(ctx.out.data, ctx.out_adj_vec.data, n, ctx.in_adj[0].data,
                      ctx_scratch(ctx));
}

// ---- inverse / inverse_spd / log_determinant -----------------------------
// The forwards are Stan Math's double overloads. The backwards are Stan
// Math's closed-form adjoints in double, with no nested var tape: the
// inverse's backward reads its saved output, and log_determinant's
// recomputes the column-pivoted QR that its rev overload keeps.
void inverse_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) = stan::math::inverse(CMapM(ctx.in[0].data, n, n));
}
// For Y = A^-1: adj(A) -= Y' adj(Y) Y', as stan/math/rev/fun/inverse.hpp.
void inverse_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM y(ctx.out.data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM t1(mark.alloc<double>(nn), n, n);
  MapM t2(mark.alloc<double>(nn), n, n);
  eigen_dgemm_into(t1.data(), n, n, n, y.data(), n, true, g.data(), n, false,
                   1.0, 0.0);
  eigen_dgemm_into(t2.data(), n, n, n, t1.data(), n, false, y.data(), n, true,
                   1.0, 0.0);
  MapM(ctx.in_adj[0].data, n, n) -= t2;
}

void inverse_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) =
      stan::math::inverse_spd(CMapM(ctx.in[0].data, n, n));
}
// inverse_spd inverts M = (A + A') / 2, so with Y = M^-1 the adjoint of M is
// -Y' adj(Y) Y', and A takes its symmetric part. Stan Math's var overload
// differentiates the LDLT solve step by step; this is the same derivative
// without the tape, and it agrees to rounding.
void inverse_spd_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM y(ctx.out.data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  ScratchMark mark(ctx_scratch(ctx));
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  MapM t1(mark.alloc<double>(nn), n, n);
  MapM adj_m(mark.alloc<double>(nn), n, n);
  eigen_dgemm_into(t1.data(), n, n, n, y.data(), n, true, g.data(), n, false,
                   1.0, 0.0);
  eigen_dgemm_into(adj_m.data(), n, n, n, t1.data(), n, false, y.data(), n,
                   true, -1.0, 0.0);
  // Halve before adding: (x + x) / 2 overflows for a finite x near the
  // double maximum, while x / 2 + x / 2 is x exactly.
  MapM(ctx.in_adj[0].data, n, n) += 0.5 * adj_m + 0.5 * adj_m.transpose();
}

void log_det_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  ctx.out.data[0] = stan::math::log_determinant(CMapM(ctx.in[0].data, n, n));
}
// adj(A) += adj(out) A^-T, with A^-1 from the column-pivoted QR, as
// stan/math/rev/fun/log_determinant.hpp.
void log_det_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (!ctx.in_adj[0].data || n == 0) return;
  const MatD inv = CMapM(ctx.in[0].data, n, n).colPivHouseholderQr().inverse();
  MapM(ctx.in_adj[0].data, n, n) += ctx.out_adj * inv.transpose();
}

// ---- ldlt_d(matrix): the D of Eigen's pivoted LDLT (stdlib_ldlt_d) -----
// in = {a}, idata = {rows}. A runtime/stdlib check reads it: values only.
void ldlt_d_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  stdlib_ldlt_d(ctx.in[0].data, n, ctx.out.data);
}

}  // namespace

void chol_bwd_lower(const double* L, const double* G, int64_t n,
                    double* dst_adj, ScratchArena* arena) {
  if (n <= 0) return;
  chol_bwd_murray_col(L, G, n, dst_adj, arena);
}

void register_matrix_factor_kernels() {
  register_kernel(OP_LDLT_D, Kernel{ldlt_d_fwd, nullptr, nullptr});
  register_kernel(OP_CHOLESKY, Kernel{chol_fwd, chol_bwd, nullptr, nullptr,
                                      backward_reads_out0_only});
  register_kernel(OP_INVERSE, Kernel{inverse_fwd, inverse_bwd, nullptr, nullptr,
                                     backward_reads_out0_only});
  register_kernel(OP_INVERSE_SPD,
                  Kernel{inverse_spd_fwd, inverse_spd_bwd, nullptr, nullptr,
                         backward_reads_out0_only});
  register_kernel(OP_LOG_DETERMINANT, Kernel{log_det_fwd, log_det_bwd, nullptr,
                                             nullptr, backward_reads_in0_only});
}

}  // namespace stanli
