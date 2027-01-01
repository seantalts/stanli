// cholesky_decompose, inverse, inverse_spd, log_determinant and ldlt_d, split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <algorithm>
#include <cstddef>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__) || defined(__x86_64__) || \
    defined(_M_X64)
#include <immintrin.h>
#endif
#include <stanli/avx2_dispatch.hpp>
#include <stanli/jit_small_linalg.hpp>
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
#include <atomic>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#endif
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/fun/inverse.hpp>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>

namespace stanli {
namespace avx2 {
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
namespace {
bool detect_avx2_env() noexcept {
  const char* dis = std::getenv("STANLI_DISABLE_AVX2");
  if (dis && dis[0] != '\0' && std::strcmp(dis, "0") != 0) return false;
  const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7) return false;
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  __cpuid(1, eax, ebx, ecx, edx);
  const bool osxsave = ((ecx >> 27) & 1u) != 0;
  const bool avx_cpu = ((ecx >> 28) & 1u) != 0;
  if (!osxsave || !avx_cpu) return false;
  uint32_t lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 0x06u) != 0x06u) return false;
  __cpuid_count(7, 0, eax, ebx, ecx, edx);
  return ((ebx >> 5) & 1u) != 0;
}
}  // namespace

bool available() noexcept {
  // 0 = uninitialized, 1 = disabled/unsupported, 2 = enabled.
  static std::atomic<int> state{0};
  int s = state.load(std::memory_order_acquire);
  if (s == 0) {
    s = detect_avx2_env() ? 2 : 1;
    state.store(s, std::memory_order_release);
  }
  return s == 2;
}
#else
bool available() noexcept { return false; }
void exp_tab_vec(const double*, double*, size_t) noexcept {}
#endif
}  // namespace avx2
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
  const int64_t block = std::clamp<int64_t>(n / 8, 8, 128);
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

static constexpr const char* kCholFn = "cholesky_decompose";

[[noreturn]] void throw_not_pd() {
  stanli::checks::throw_domain_error(kCholFn, "Matrix",
                                     " is not positive definite", "m");
}

void chol_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  CMapM a(ctx.in[0].data, n, n);
  if (dense_blas::use_cholesky(n)) {
    check_cholesky_input(ctx, kCholFn, a, n);
    double* l = ctx.out.data;
    if (l != a.data()) std::copy(a.data(), a.data() + n * n, l);
    const int info = dense_blas::potrf_lower(n, l, n);
    if (info >= 0) {
      bool positive = info == 0;
      for (int64_t j = 0; j < n; ++j) {
        positive = positive && l[j + j * n] > 0.0;
        for (int64_t i = 0; i < j; ++i) l[i + j * n] = 0.0;
      }
      if (!positive) throw_not_pd();
      return;
    }
  }
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  // Register-resident unrolled veclift Cholesky covers n <= 4; n = 5..16 uses
  // a generic scalar loop that is slower than Eigen LLT on x86-64 (measured
  // +11-13% on 8x8 brms GP/cosy models).
  if (n >= 1 && n <= 4) {
    double* l = ctx.out.data;
    if (jit_small_linalg::potrf_lower(
            n, a.data(), n, l, n, stanli::checks::kConstraintTolerance) == 0)
      return;
  }
#endif
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
  if (n >= 16 && ctx.out.data != a.data() && avx2::available()) {
    check_cholesky_input(ctx, kCholFn, a, n);
    double* l = ctx.out.data;
    std::copy(a.data(), a.data() + n * n, l);
    if (avx2::cholesky_lower_inplace(l, n)) return;
    std::copy(a.data(), a.data() + n * n, l);
  }
#endif
  // Stan Math's cholesky_decompose: the same checks and Eigen's LLT, which
  // here factors the output in place instead of in a new matrix.
  check_cholesky_input(ctx, kCholFn, a, n);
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
  if (!ok) throw_not_pd();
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
  const int block_size_ = std::clamp<int>(M_ / 8, 8, 128);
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
    auto sub_gemm = [&](auto& dst, int m, int k_dim, const double* a, bool ta,
                        const double* b) {
      ScratchMark inner(arena);
      MapM tmp(
          inner.alloc<double>(static_cast<size_t>(m) * static_cast<size_t>(j)),
          m, j);
      eigen_dgemm_into(tmp.data(), m, j, k_dim, a, n, ta, b, n, false, 1.0,
                       0.0);
      dst.noalias() -= tmp;
    };
    if (mb > 0) {
      dense_blas::portable::trsm(false, true, false, false, mb, nb, 1.0, L_jj,
                                 n, C_adj.data(), n);
      if (j > 0) sub_gemm(B_adj, mb, nb, C_adj.data(), false, R.data());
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
    if (j > 0) {
      if (mb > 0) sub_gemm(R_adj, nb, mb, C_adj.data(), true, B.data());
      R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
    }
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

struct MurraySimd {
#if defined(__aarch64__) || defined(_M_ARM64)
  static constexpr int kW = 2;
  using Vec = float64x2_t;
  static Vec load(const double* p) { return vld1q_f64(p); }
  static void store(double* p, Vec v) { vst1q_f64(p, v); }
  static Vec splat(double x) { return vdupq_n_f64(x); }
  static Vec fmadd(Vec a, Vec b, Vec c) { return vfmaq_f64(c, a, b); }
  static Vec fnma(Vec a, Vec b, Vec c) { return vfmsq_f64(c, a, b); }
  static Vec mul(Vec a, Vec b) { return vmulq_f64(a, b); }
  static Vec zero() { return vdupq_n_f64(0.0); }
  static double hsum(Vec v) {
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
  }
#elif defined(__AVX2__)
  static constexpr int kW = 4;
  using Vec = __m256d;
  static Vec load(const double* p) { return _mm256_loadu_pd(p); }
  static void store(double* p, Vec v) { _mm256_storeu_pd(p, v); }
  static Vec splat(double x) { return _mm256_set1_pd(x); }
#if defined(__FMA__)
  static Vec fmadd(Vec a, Vec b, Vec c) { return _mm256_fmadd_pd(a, b, c); }
  static Vec fnma(Vec a, Vec b, Vec c) { return _mm256_fnmadd_pd(a, b, c); }
#else
  static Vec fmadd(Vec a, Vec b, Vec c) {
    return _mm256_add_pd(c, _mm256_mul_pd(a, b));
  }
  static Vec fnma(Vec a, Vec b, Vec c) {
    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
  }
#endif
  static Vec mul(Vec a, Vec b) { return _mm256_mul_pd(a, b); }
  static Vec zero() { return _mm256_setzero_pd(); }
  static double hsum(Vec v) {
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, v);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  }
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
  static constexpr int kW = 2;
  using Vec = __m128d;
  static Vec load(const double* p) { return _mm_loadu_pd(p); }
  static void store(double* p, Vec v) { _mm_storeu_pd(p, v); }
  static Vec splat(double x) { return _mm_set1_pd(x); }
  static Vec fmadd(Vec a, Vec b, Vec c) {
    return _mm_add_pd(c, _mm_mul_pd(a, b));
  }
  static Vec fnma(Vec a, Vec b, Vec c) {
    return _mm_sub_pd(c, _mm_mul_pd(a, b));
  }
  static Vec mul(Vec a, Vec b) { return _mm_mul_pd(a, b); }
  static Vec zero() { return _mm_setzero_pd(); }
  static double hsum(Vec v) {
    return _mm_cvtsd_f64(v) + _mm_cvtsd_f64(_mm_unpackhi_pd(v, v));
  }
#else
  static constexpr int kW = 1;
  using Vec = double;
  static Vec load(const double* p) { return *p; }
  static void store(double* p, Vec v) { *p = v; }
  static Vec splat(double x) { return x; }
  static Vec fmadd(Vec a, Vec b, Vec c) { return c + a * b; }
  static Vec fnma(Vec a, Vec b, Vec c) { return c - a * b; }
  static Vec mul(Vec a, Vec b) { return a * b; }
  static Vec zero() { return 0.0; }
  static double hsum(Vec v) { return v; }
#endif
};

[[gnu::cold, gnu::noinline]] double murray_fix_pivot_in_order(
    const double* __restrict W, const double* __restrict Lt, int64_t n,
    int64_t pk) noexcept {
  const int64_t pk1 = pk + 1;
  return murray_dot_in_order(W + pk * n + pk1, Lt + pk1, n - pk1);
}

[[gnu::always_inline]] inline void murray_dot_scale_vec(
    const double* __restrict C, double* __restrict C_adj, int64_t mb,
    double inv, double& dot_cc) noexcept {
  using S = MurraySimd;
  const S::Vec vinv = S::splat(inv);
  S::Vec vdot = S::zero();
  int64_t i = 0;
  for (; i + S::kW <= mb; i += S::kW) {
    const S::Vec ci = S::mul(S::load(C_adj + i), vinv);
    S::store(C_adj + i, ci);
    vdot = S::fmadd(ci, S::load(C + i), vdot);
  }
  double acc = S::hsum(vdot);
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

[[gnu::always_inline]] inline void murray_col1_vec(
    const double* __restrict C_adj, const double* __restrict Bj,
    double* __restrict Baj, int64_t mb, double rj, double& dj) noexcept {
  using S = MurraySimd;
  const S::Vec vrj = S::splat(rj);
  S::Vec vdj = S::zero();
  int64_t i = 0;
  for (; i + S::kW <= mb; i += S::kW) {
    const S::Vec ci = S::load(C_adj + i);
    S::store(Baj + i, S::fnma(ci, vrj, S::load(Baj + i)));
    vdj = S::fmadd(ci, S::load(Bj + i), vdj);
  }
  double aj = S::hsum(vdj);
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

// Updates J consecutive columns j..j+J-1 (< k_lo) for 4 consecutive Murray
// pivots p[m]=k_hi-1-m (m=0..3) in a single load/store pass over W[k_hi:n, :]
// and L[k_hi:n, :], sharing c0..c3 loads across J columns.
template <int J>
[[gnu::always_inline]] inline void murray_k4_cols_vec(
    const double* __restrict c3, const double* __restrict Bj0,
    double* __restrict Baj0, int64_t n, int64_t mb, const double r[4][J],
    double a[4][J]) noexcept {
  using S = MurraySimd;
  const double* cs[4] = {c3 + 3 * n, c3 + 2 * n, c3 + n, c3};
  S::Vec vr[4][J], vd[4][J];
  for (int m = 0; m < 4; ++m)
    for (int t = 0; t < J; ++t) {
      vr[m][t] = S::splat(r[m][t]);
      vd[m][t] = S::zero();
    }
  int64_t i = 0;
  for (; i + S::kW <= mb; i += S::kW) {
    S::Vec w[J], l[J];
    for (int t = 0; t < J; ++t) {
      w[t] = S::load(Baj0 + t * n + i);
      l[t] = S::load(Bj0 + t * n + i);
    }
    for (int m = 0; m < 4; ++m) {
      const S::Vec v = S::load(cs[m] + i);
      for (int t = 0; t < J; ++t) {
        w[t] = S::fnma(v, vr[m][t], w[t]);
        vd[m][t] = S::fmadd(v, l[t], vd[m][t]);
      }
    }
    for (int t = 0; t < J; ++t) S::store(Baj0 + t * n + i, w[t]);
  }
  for (int m = 0; m < 4; ++m)
    for (int t = 0; t < J; ++t) a[m][t] = S::hsum(vd[m][t]);
  auto tail_step = [&](int64_t idx) {
    double w[J], l[J];
    for (int t = 0; t < J; ++t) {
      w[t] = Baj0[t * n + idx];
      l[t] = Bj0[t * n + idx];
    }
    for (int m = 0; m < 4; ++m) {
      const double v = cs[m][idx];
      for (int t = 0; t < J; ++t) {
        w[t] -= v * r[m][t];
        a[m][t] += v * l[t];
      }
    }
    for (int t = 0; t < J; ++t) Baj0[t * n + idx] = w[t];
  };
  if constexpr (S::kW == 2) {
    if (i < mb) tail_step(i);
  } else {
    STANLI_MURRAY_NO_VEC
    for (; i < mb; ++i) tail_step(i);
  }
}
#undef STANLI_MURRAY_NO_VEC

// Pure C++ column-major Murray (2016) reverse pass for Cholesky (L = chol(A)).
// Panels 4 consecutive pivots k at a time (2 columns at a time on ARM64).
// Falls back to chol_bwd_blocked_core on non-normal/zero/non-finite entries.
void chol_bwd_murray_col(const double* __restrict L, const double* __restrict G,
                         int64_t n, double* __restrict adj,
                         ScratchArena* arena) {
  ScratchMark mark(arena);
  double* __restrict buf = mark.alloc<double>(static_cast<size_t>(n * n + n));
  double* __restrict W = buf;
  double* __restrict inv_d = buf + n * n;
  uint32_t nonfinite = 0;
  const double *gc = G, *lc = L;
  double* wc = W;
  for (int64_t c = 0; c < n; ++c, gc += n, lc += n, wc += n) {
    const double d = lc[c], inv = 1.0 / d;
    // Allow d == +inf (where 1/d == 0 cleanly zeroes that pivot's adjoints
    // without triggering chol_bwd_blocked_core's NaN in solveInPlace).
    if (!(d > 0.0) ||
        (std::isfinite(d) && (!std::isfinite(inv) || inv == 0.0))) {
      chol_bwd_blocked_core(L, G, n, adj, arena);
      return;
    }
    inv_d[c] = inv;
    const double gc_diag = gc[c];
    nonfinite |= !std::isfinite(gc_diag);
    wc[c] = gc_diag;
    for (int64_t r = c + 1; r < n; ++r) {
      const double gr = gc[r];
      nonfinite |= static_cast<uint32_t>(!std::isfinite(gr)) |
                   static_cast<uint32_t>(!std::isfinite(lc[r]));
      wc[r] = gr;
    }
  }
  if (nonfinite) {
    chol_bwd_blocked_core(L, G, n, adj, arena);
    return;
  }
  auto sub_diag = [](double& w, double dj, double rj, double d_adj,
                     double half_d_adj, bool d_ok) {
    if (d_ok) [[likely]]
      w -= dj + d_adj * rj;
    else {
      w -= dj + half_d_adj * rj;
      w -= half_d_adj * rj;
    }
  };
  auto finish_pivot = [&](int64_t k, int64_t j_lo, double* d_out, double* h_out,
                          bool* ok_out) {
    const double inv = inv_d[k];
    const int64_t k1 = k + 1, mb = n - k1;
    double* __restrict C_adj = W + k * n + k1;
    double dot_cc = 0.0;
    murray_dot_scale_vec(L + k * n + k1, C_adj, mb, inv, dot_cc);
    const double d_raw = W[k + k * n] - dot_cc, d_adj = d_raw * inv;
    const bool d_ok = std::isfinite(d_adj);
    const double half_d_adj = d_ok ? 0.5 * d_adj : d_raw * (0.5 * inv);
    for (int64_t j = j_lo; j < k; ++j) {
      const double rj = L[k + j * n];
      double dj = 0.0;
      murray_col1_vec(C_adj, L + j * n + k1, W + j * n + k1, mb, rj, dj);
      sub_diag(W[k + j * n], dj, rj, d_adj, half_d_adj, d_ok);
    }
    W[k + k * n] = half_d_adj;
    if (d_out) {
      *d_out = d_adj;
      *h_out = half_d_adj;
      *ok_out = d_ok;
    }
  };
  int64_t k_hi = n;
  for (; k_hi >= 4; k_hi -= 4) {
    const int64_t k_lo = k_hi - 4, mb = n - k_hi;
    double d_adj[4], half_d[4];
    bool d_ok[4];
    for (int m = 0; m < 4; ++m)
      finish_pivot(k_hi - 1 - m, k_lo, &d_adj[m], &half_d[m], &d_ok[m]);
    const double* Wc[4] = {W + (k_hi - 1) * n, W + (k_hi - 2) * n,
                           W + (k_hi - 3) * n, W + k_lo * n};
    const bool all_d_ok = d_ok[0] && d_ok[1] && d_ok[2] && d_ok[3];
    auto finish_k4 = [&](auto jtag, const double* __restrict Lj0,
                         double* __restrict Wj0) {
      constexpr int J = decltype(jtag)::value;
      double r[4][J], a[4][J];
      for (int t = 0; t < J; ++t)
        for (int m = 0; m < 4; ++m) r[m][t] = Lj0[t * n + k_hi - 1 - m];
      murray_k4_cols_vec<J>(Wc[3] + k_hi, Lj0 + k_hi, Wj0 + k_hi, n, mb, r, a);
      for (int t = 0; t < J; ++t) {
        const double* Lt = Lj0 + t * n;
        double* Wt = Wj0 + t * n;
        for (int m = 0; m < 4; ++m) {
          for (int s = m - 1; s >= 0; --s) {
            const int64_t row = k_hi - 1 - s;
            const double ca = Wc[m][row];
#if defined(__aarch64__) || defined(_M_ARM64) || \
    (defined(__AVX2__) && defined(__FMA__))
            Wt[row] = std::fma(-ca, r[m][t], Wt[row]);
            a[m][t] = std::fma(ca, Lt[row], a[m][t]);
#else
            Wt[row] -= ca * r[m][t];
            a[m][t] += ca * Lt[row];
#endif
          }
          const int64_t pk = k_hi - 1 - m;
          double col_am = a[m][t];
          if (!std::isfinite(col_am)) [[unlikely]]
            col_am = murray_fix_pivot_in_order(W, Lt, n, pk);
          if (all_d_ok) [[likely]]
            Wt[pk] -= col_am + d_adj[m] * r[m][t];
          else
            sub_diag(Wt[pk], col_am, r[m][t], d_adj[m], half_d[m], d_ok[m]);
        }
      }
    };
    const double* __restrict Lj = L;
    double* __restrict Wj = W;
    int64_t j = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (; j + 1 < k_lo; j += 2, Lj += 2 * n, Wj += 2 * n)
      finish_k4(std::integral_constant<int, 2>{}, Lj, Wj);
#endif
    for (; j < k_lo; ++j, Lj += n, Wj += n)
      finish_k4(std::integral_constant<int, 1>{}, Lj, Wj);
  }
  for (int64_t k = k_hi - 1; k >= 0; --k)
    finish_pivot(k, 0, nullptr, nullptr, nullptr);
  const double* wc_out = W;
  double* ac_out = adj;
  for (int64_t c = 0; c < n; ++c, wc_out += n, ac_out += n)
    for (int64_t r = c; r < n; ++r) ac_out[r] += wc_out[r];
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
// inverse_spd inverts M = (A + A') / 2, so A takes its symmetric part.
void inverse_bwd_core(KernelCtx& ctx, bool sym) {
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
                   sym ? -1.0 : 1.0, 0.0);
  // Halve before adding: (x + x) / 2 overflows for a finite x near the
  // double maximum, while x / 2 + x / 2 is x exactly.
  if (sym)
    MapM(ctx.in_adj[0].data, n, n) += 0.5 * t2 + 0.5 * t2.transpose();
  else
    MapM(ctx.in_adj[0].data, n, n) -= t2;
}
void inverse_bwd(KernelCtx& ctx) { inverse_bwd_core(ctx, false); }

void inverse_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) =
      stan::math::inverse_spd(CMapM(ctx.in[0].data, n, n));
}
void inverse_spd_bwd(KernelCtx& ctx) { inverse_bwd_core(ctx, true); }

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
