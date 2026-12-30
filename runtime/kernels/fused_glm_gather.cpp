// OP_FUSED_GLM_GATHER: one of bernoulli_logit_glm, normal_id_glm,
// poisson_log_glm and neg_binomial_2_log_glm with its intercept built in
// the same op:
//   alpha[n] = ((base[n] + a) + r1[J1[n]] * Z1[n]) + r2[J2[n]] * Z2[n]
// or, with kFusedGlmGroupedTerms, (base[n] + a) + (t1 + t2). base and each
// Z are a vector or a scalar, a and the gathers optional, and a missing Z
// is 1. A gather may be the identity (J1[n] = n), for an effect per row
// that earlier passes left as a plain vector. fuse_glm_gather
// (runtime/src/stanlir_fuse_glm.cpp) emits it in place of the GLM op and the
// ADD, MUL and GATHER ops that built alpha; the layout of its operands is in
// stanli/stanlir_fuse_glm.hpp.
//
// The forward pass works in blocks of kBlock rows that stay in L1. For each
// block it forms eta = X * beta column by column, adds alpha in the order of
// the replaced ops, evaluates the family's terms, and adds up, while the
// block is still in cache, the log density, d = d lp / d eta, sum(d), X^T d
// and the scale's partial. The reverse pass then needs O(N + K) work and
// never reads X: beta gets X^T d, a scalar intercept term sum(d), a vector
// one d, and the gathers get d * Z scattered by group, as the backward
// passes of the replaced ADD, MUL and GATHER ops route them.
//
// The terms follow Stan Math's prim implementations step for step (their
// cutoffs, propto rules and partials), and eta and every sum are formed in
// the order that Stan Math's Eigen expressions use (see "sums in Stan
// Math's order" below). normal_id_glm then gives the unfused op's values bit
// for bit, apart from the adjoint of a scalar inside a vector alpha
// (fused_glm_bwd). bernoulli_logit_glm, poisson_log_glm, and
// neg_binomial_2_log_glm's log1p_exp keep a table-driven exp and log1p
// (fused_glm_math.hpp), each within about one ULP, and differ from Stan Math
// by a few ULP for that reason. When a domain check
// fails or a sum is not finite, the kernel rebuilds alpha and calls Stan
// Math's own double-typed function, so the error message and the order of
// the checks are Stan Math's.
#include <stanli/eigen_instances.hpp>  // first: see the header

#include <stanli/density_layout.hpp>
#include <stanli/jit_fused_kernels.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_fuse_glm.hpp>

#include "fused_glm_math.hpp"

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/prob/bernoulli_logit_glm_lpmf.hpp>
#include <stan/math/prim/prob/bernoulli_logit_lpmf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_log_glm_lpmf.hpp>
#include <stan/math/prim/prob/normal_id_glm_lpdf.hpp>
#include <stan/math/prim/prob/poisson_log_glm_lpmf.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif
#endif

namespace stanli {

namespace {

#if defined(__SSE2__)
[[gnu::always_inline]] inline __m128d sse2_madd(__m128d a, __m128d b,
                                                __m128d c) {
#ifdef __FMA__
  return _mm_fmadd_pd(a, b, c);
#else
  return _mm_add_pd(_mm_mul_pd(a, b), c);
#endif
}
#endif

// Rows per block: the block arrays below take 10 KiB.
constexpr int64_t kBlock = 256;

// exp on the tables where the target has them (fused_glm_math.hpp).
[[gnu::always_inline]] inline double fast_exp(double x) {
#ifdef STANLI_FGLM_TABLES
  return fglm::exp_tab(x);
#else
  return std::exp(x);
#endif
}

// The bits of the original GLM op's DensityMode, by family.
struct ArgBits {
  int y = -1, x = 0, alpha = 1, beta = 2, aux = 3;
};

ArgBits arg_bits(GlmFamily f) {
  ArgBits b;
  if (f == GlmFamily::NormalId) {
    b.y = 0;
    b.x = 1;
    b.alpha = 2;
    b.beta = 3;
    b.aux = 4;
  } else if (f != GlmFamily::NegBinomial2Log) {
    b.aux = -1;
  }
  return b;
}

struct Site {
  int flags = 0;
  const int* J1 = nullptr;
  const int* J2 = nullptr;
  const FusedGlmRoleRef* roles = nullptr;
  GlmFamily family;
  int64_t N = 0, K = 0;
  DensityMode mode;
  ArgBits bits;
  const double* X = nullptr;
  const double* beta = nullptr;
  const double* base = nullptr;
  bool base_vec = false;
  bool has_a = false;
  double a = 0.0;
  int n_gathers = 0;
  bool grouped = false;
  const double* r1 = nullptr;
  const double* r2 = nullptr;
  int64_t G1 = 0, G2 = 0;
  const double* Z1 = nullptr;  // null: scale 1
  const double* Z2 = nullptr;
  bool z1_vec = false, z2_vec = false;
  const double* aux = nullptr;
  bool aux_vec = false;
  const double* y_real = nullptr;
  const int* y_int = nullptr;
  const FusedGlmOutcomeData* outcome = nullptr;  // count families

  bool active(int bit) const { return bit >= 0 && mode.is_active(bit); }
  // The intercept as the original op saw it: a scalar exactly when it was
  // one slot of length one.
  bool scalar_alpha() const {
    return N == 1 || (n_gathers == 0 && !has_a && !base_vec);
  }
};

const double* role_data(const KernelCtx& ctx, const FusedGlmRoleRef& r) {
  return r.present() ? ctx.in[r.input].data + r.offset : nullptr;
}

double* role_adj(const KernelCtx& ctx, const FusedGlmRoleRef& r) {
  if (!r.present() || ctx.in_adj[r.input].data == nullptr) return nullptr;
  return ctx.in_adj[r.input].data + r.offset;
}

[[gnu::noinline, gnu::cold]] void site_of_fallback(const KernelCtx& ctx,
                                                   FusedGlmLayout& fallback,
                                                   Site& s,
                                                   const FusedGlmRoleRef*& R) {
  fallback = fused_glm_layout(ctx.idata, ctx.n_idata);
  s.family = fallback.family;
  s.n_gathers = fallback.n_gathers;
  s.flags = fallback.flags;
  const GlmLayout glm = glm_layout(fallback.glm_idata, fallback.n_glm_idata);
  s.N = glm.rows;
  s.K = glm.cols;
  s.mode = DensityMode::of(fallback.glm_variant);
  s.J1 = fallback.J1;
  s.J2 = fallback.J2;
  s.roles = fallback.role;
  R = fallback.role;
  if (s.family != GlmFamily::NormalId) s.y_int = glm.outcomes;
}

[[gnu::always_inline]] inline Site site_of(const KernelCtx& ctx,
                                           FusedGlmLayout& fallback) {
  Site s;
  s.outcome = static_cast<const FusedGlmOutcomeData*>(ctx.udata);
  const FusedGlmRoleRef* R = nullptr;
  if (s.outcome != nullptr && s.outcome->decoded.valid &&
      ctx.idata != nullptr &&
      s.outcome->decoded.expected_n_idata == ctx.n_idata) [[likely]] {
    const FusedGlmDecodedLayout& d = s.outcome->decoded;
    s.family = d.family;
    s.n_gathers = d.n_gathers;
    s.flags = d.flags;
    s.N = d.rows;
    s.K = d.cols;
    s.mode = DensityMode::of(d.glm_variant);
    s.J1 = d.n_gathers >= 1 ? ctx.idata : nullptr;
    s.J2 = d.n_gathers >= 2 ? ctx.idata + d.rows : nullptr;
    s.roles = d.role;
    R = d.role;
    if (s.family != GlmFamily::NormalId)
      s.y_int = ctx.idata + d.outcomes_offset;
  } else {
    site_of_fallback(ctx, fallback, s, R);
  }
  s.bits = arg_bits(s.family);
  s.X = ctx.in[0].data;
  s.beta = ctx.in[1].data;
  s.base = ctx.in[2].data;
  s.base_vec = ctx.in[2].len != 1;
  if (R[kRoleA].present()) {
    s.has_a = true;
    s.a = role_data(ctx, R[kRoleA])[0];
  }
  s.grouped = (s.flags & kFusedGlmGroupedTerms) != 0;
  if (s.n_gathers >= 1) {
    s.r1 = role_data(ctx, R[kRoleR1]);
    s.G1 = R[kRoleR1].len;
    s.Z1 = role_data(ctx, R[kRoleZ1]);
    s.z1_vec = R[kRoleZ1].present() && R[kRoleZ1].len != 1;
  }
  if (s.n_gathers >= 2) {
    s.r2 = role_data(ctx, R[kRoleR2]);
    s.G2 = R[kRoleR2].len;
    s.Z2 = role_data(ctx, R[kRoleZ2]);
    s.z2_vec = R[kRoleZ2].present() && R[kRoleZ2].len != 1;
  }
  if (R[kRoleAux].present()) {
    s.aux = role_data(ctx, R[kRoleAux]);
    s.aux_vec = R[kRoleAux].len != 1;
  }
  if (s.family == GlmFamily::NormalId) s.y_real = role_data(ctx, R[kRoleY]);
  return s;
}

// alpha[n], added in the order of the replaced ops. A missing Z is 1, and
// x * 1 is x exactly.
[[gnu::always_inline]] inline double alpha_at(const Site& s, int64_t n) {
  double v = s.base_vec ? s.base[n] : s.base[0];
  if (s.has_a) v = v + s.a;
  if (s.n_gathers == 0) return v;
  const double z1 = s.Z1 ? s.Z1[s.z1_vec ? n : 0] : 1.0;
  const double t1 = s.r1[s.J1[n]] * z1;
  if (s.n_gathers == 1) return v + t1;
  const double z2 = s.Z2 ? s.Z2[s.z2_vec ? n : 0] : 1.0;
  const double t2 = s.r2[s.J2[n]] * z2;
  return s.grouped ? v + (t1 + t2) : (v + t1) + t2;
}

// eta for rows [b, b + m) into eta: columns in order, x0 * b0 first and the
// others by fused multiply-adds.
[[gnu::always_inline]] inline void block_eta(const Site& s, int64_t b,
                                             int64_t m, double* eta) {
  const int64_t N = s.N, K = s.K;
// Keep the 4x-K-unrolled, stride-1-i AOT loop on ARM64 (jit_fused's 1x k-inner
// loop regresses wide-K logistic_regression_rhs by ~7.8%).
#if !defined(STANLI_FGLM_NEON)
  if (!jit_fused::glm_block_eta(s.X + b, N, K, m, s.beta, eta))
#endif
  {
#if defined(__SSE2__)
    // Tile columns in panels of 32 so 8-row strips (4 independent __m128d
    // accumulators = 64 B per column) saturate SSE2 FP pipelines and avoid
    // reloading/storing eta every 4 columns while keeping active column streams
    // inside L1d and L1 dTLB even for wide K (e.g. K = 1536).
    constexpr int64_t kColPanel = 32;
    for (int64_t k0 = 0; k0 < K; k0 += kColPanel) {
      const int64_t k1 = std::min(K, k0 + kColPanel);
      int64_t i = 0;
      for (; i + 8 <= m; i += 8) {
        __m128d e0, e1, e2, e3;
        int64_t k = k0;
        if (k0 == 0) {
          const double* x0 = s.X + b + i;
          const __m128d b0 = _mm_set1_pd(s.beta[0]);
          e0 = _mm_mul_pd(_mm_loadu_pd(x0), b0);
          e1 = _mm_mul_pd(_mm_loadu_pd(x0 + 2), b0);
          e2 = _mm_mul_pd(_mm_loadu_pd(x0 + 4), b0);
          e3 = _mm_mul_pd(_mm_loadu_pd(x0 + 6), b0);
          k = 1;
        } else {
          e0 = _mm_loadu_pd(eta + i);
          e1 = _mm_loadu_pd(eta + i + 2);
          e2 = _mm_loadu_pd(eta + i + 4);
          e3 = _mm_loadu_pd(eta + i + 6);
        }
        for (; k < k1; ++k) {
          const double* xk = s.X + k * N + b + i;
          const __m128d bk = _mm_set1_pd(s.beta[k]);
          e0 = sse2_madd(_mm_loadu_pd(xk), bk, e0);
          e1 = sse2_madd(_mm_loadu_pd(xk + 2), bk, e1);
          e2 = sse2_madd(_mm_loadu_pd(xk + 4), bk, e2);
          e3 = sse2_madd(_mm_loadu_pd(xk + 6), bk, e3);
        }
        _mm_storeu_pd(eta + i, e0);
        _mm_storeu_pd(eta + i + 2, e1);
        _mm_storeu_pd(eta + i + 4, e2);
        _mm_storeu_pd(eta + i + 6, e3);
      }
      for (; i + 2 <= m; i += 2) {
        __m128d e0;
        int64_t k = k0;
        if (k0 == 0) {
          e0 = _mm_mul_pd(_mm_loadu_pd(s.X + b + i), _mm_set1_pd(s.beta[0]));
          k = 1;
        } else {
          e0 = _mm_loadu_pd(eta + i);
        }
        for (; k < k1; ++k) {
          const double* xk = s.X + k * N + b + i;
          e0 = sse2_madd(_mm_loadu_pd(xk), _mm_set1_pd(s.beta[k]), e0);
        }
        _mm_storeu_pd(eta + i, e0);
      }
      if (i < m) {
        int64_t k = k0;
        double e = (k0 == 0) ? (s.X[b + i] * s.beta[0]) : eta[i];
        if (k0 == 0) k = 1;
        for (; k < k1; ++k) e = fglm::madd(s.X[k * N + b + i], s.beta[k], e);
        eta[i] = e;
      }
    }
#else
    int64_t k = 0;
    {
      const double* x0 = s.X + b;
      const double b0 = s.beta[0];
      if (K >= 4) {
        const double *x1 = x0 + N, *x2 = x1 + N, *x3 = x2 + N;
        const double b1 = s.beta[1], b2 = s.beta[2], b3 = s.beta[3];
        for (int64_t i = 0; i < m; ++i)
          eta[i] = fglm::madd(
              x3[i], b3,
              fglm::madd(x2[i], b2, fglm::madd(x1[i], b1, x0[i] * b0)));
        k = 4;
      } else {
        for (int64_t i = 0; i < m; ++i) eta[i] = x0[i] * b0;
        k = 1;
      }
    }
    for (; k + 4 <= K; k += 4) {
      const double* x0 = s.X + k * N + b;
      const double *x1 = x0 + N, *x2 = x1 + N, *x3 = x2 + N;
      const double b0 = s.beta[k], b1 = s.beta[k + 1], b2 = s.beta[k + 2],
                   b3 = s.beta[k + 3];
      for (int64_t i = 0; i < m; ++i)
        eta[i] = fglm::madd(
            x3[i], b3,
            fglm::madd(x2[i], b2,
                       fglm::madd(x1[i], b1, fglm::madd(x0[i], b0, eta[i]))));
    }
    for (; k < K; ++k) {
      const double* xk = s.X + k * N + b;
      const double bk = s.beta[k];
      for (int64_t i = 0; i < m; ++i) eta[i] = fglm::madd(xk[i], bk, eta[i]);
    }
#endif
  }
  // Eigen's GEMV takes the rows in pairs; an odd last row is its scalar
  // tail, which adds the rounded products without fused multiply-adds.
  if ((N & 1) && b + m == N) {
    const double* x = s.X + (N - 1);
    double e = x[0] * s.beta[0];
    for (int64_t c = 1; c < K; ++c) {
      const double p = x[c * N] * s.beta[c];
      e = e + p;
    }
    eta[m - 1] = e;
  }
}

// alpha for rows [b, b + m). One loop per common form, so that each is
// free of branches.
[[gnu::always_inline]] inline void block_alpha(const Site& s, int64_t b,
                                               int64_t m, double* al) {
  const double* base = s.base + (s.base_vec ? b : 0);
  const int64_t bs = s.base_vec ? 1 : 0;
  if (s.n_gathers == 0) {
    if (s.has_a && !(s.flags & kFusedGlmEtaPlusAFirst)) {
      const double a = s.a;
      if (s.base_vec) {
        for (int64_t i = 0; i < m; ++i) al[i] = base[i] + a;
      } else {
        const double v = base[0] + a;
        for (int64_t i = 0; i < m; ++i) al[i] = v;
      }
    } else if (s.base_vec) {
      for (int64_t i = 0; i < m; ++i) al[i] = base[i];
    } else {
      const double v = base[0];
      for (int64_t i = 0; i < m; ++i) al[i] = v;
    }
    return;
  }
  if (s.n_gathers == 1 || s.n_gathers == 2) {
    // A missing Z is a scale of 1, and r * 1.0 is r exactly.
    static const double kOne = 1.0;
    const int *J1 = s.J1 + b, *J2 = s.n_gathers == 2 ? (s.J2 + b) : nullptr;
    const double* Z1 = s.Z1 ? s.Z1 + (s.z1_vec ? b : 0) : &kOne;
    const double* Z2 =
        (s.n_gathers == 2 && s.Z2) ? s.Z2 + (s.z2_vec ? b : 0) : &kOne;
    const int64_t z1s = s.Z1 && s.z1_vec ? 1 : 0;
    const int64_t z2s = s.n_gathers == 2 && s.Z2 && s.z2_vec ? 1 : 0;
    const auto loop = [&](auto has_g2, auto with_a, auto with_z1,
                          auto grouped) {
      for (int64_t i = 0; i < m; ++i) {
        double v = base[i * bs];
        if constexpr (decltype(with_a)::value) v = v + s.a;
        const double t1 =
            decltype(with_z1)::value ? s.r1[J1[i]] * Z1[i * z1s] : s.r1[J1[i]];
        if constexpr (!decltype(has_g2)::value) {
          al[i] = v + t1;
        } else {
          const double t2 = s.r2[J2[i]] * Z2[i * z2s];
          al[i] = decltype(grouped)::value ? (v + (t1 + t2)) : ((v + t1) + t2);
        }
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (s.n_gathers == 1) {
      if (s.has_a)
        s.Z1 ? loop(F{}, T{}, T{}, F{}) : loop(F{}, T{}, F{}, F{});
      else
        s.Z1 ? loop(F{}, F{}, T{}, F{}) : loop(F{}, F{}, F{}, F{});
    } else if (s.has_a) {
      s.grouped ? loop(T{}, T{}, T{}, T{}) : loop(T{}, T{}, T{}, F{});
    } else {
      s.grouped ? loop(T{}, F{}, T{}, T{}) : loop(T{}, F{}, T{}, F{});
    }
    return;
  }
  for (int64_t i = 0; i < m; ++i) al[i] = alpha_at(s, b + i);
}

// ---- sums in Stan Math's order ------------------------------------------
// Stan Math forms these sums with Eigen, and the accumulators below keep
// Eigen's order (Eigen 5 with two-lane packets: NEON, and the SSE2 baseline
// that this file is built for on x86-64; Eigen's own multiply-add is fused
// exactly where fglm::madd is) across the
// blocks, so that the fused op adds what the unfused GLM adds, in the same
// order:
//   - sum(v) of a plain array (redux, LinearVectorizedTraversal): lanes
//     A0..A3 take rows 4t + l; then (A0 + A2) and (A1 + A3), a last pair of
//     rows added to those, the two added, and a last odd row added last.
//     Below four rows, the rows in order.
//   - X^T d with K >= 2 (the transposed GEMV): per column, two lanes take
//     the even and the odd rows of each pair by fused multiply-adds from
//     x0 * d0 and x1 * d1; then the lanes added, and a last odd row's
//     product added unfused.
//   - X^T d with K = 1 (an inner product, InnerProduct.h): eight lanes,
//     lane j taking rows 8t + j by fused multiply-adds, as four packets
//     P0..P3 of two lanes; leftover pairs go into P0, P1, P2 in turn; then
//     P2 + P3, P1 + that, P0 + that, the two lanes added, and a last odd
//     row's product added unfused.
// Blocks have a multiple of eight rows except the last, so the lanes line
// up with the global rows. The tails (rows past the last full group) are
// read from d and X, which stay available, when the sums are finished.
// Eigen starts each lane from its first term and these from 0.0, which
// gives the same sums except that a lane whose every term is -0.0 ends at
// +0.0.

struct Redux4 {
  double a[4] = {0.0, 0.0, 0.0, 0.0};

  // Rows [b, b + m) of a sum, m a multiple of four.
  [[gnu::always_inline]] inline void add(const double* v, int64_t b,
                                         int64_t m) {
    (void)b;
    int64_t i = 0;
#ifdef STANLI_FGLM_NEON
    float64x2_t a01 = vld1q_f64(a), a23 = vld1q_f64(a + 2);
    for (; i < m; i += 4) {
      a01 = vaddq_f64(a01, vld1q_f64(v + i));
      a23 = vaddq_f64(a23, vld1q_f64(v + i + 2));
    }
    vst1q_f64(a, a01);
    vst1q_f64(a + 2, a23);
#elif defined(__SSE2__)
    __m128d a01 = _mm_loadu_pd(a), a23 = _mm_loadu_pd(a + 2);
    for (; i < m; i += 4) {
      a01 = _mm_add_pd(a01, _mm_loadu_pd(v + i));
      a23 = _mm_add_pd(a23, _mm_loadu_pd(v + i + 2));
    }
    _mm_storeu_pd(a, a01);
    _mm_storeu_pd(a + 2, a23);
#else
    for (; i < m; i += 4)
      for (int l = 0; l < 4; ++l) a[l] += v[i + l];
#endif
  }

  // The sum of N rows, given the rows past N / 4 * 4 in tail.
  double finish(int64_t N, const double* tail) const {
    const int64_t quads = N / 4 * 4, nt = N - quads;
    if (quads == 0) {
      double r = N >= 1 ? tail[0] : 0.0;
      for (int64_t i = 1; i < nt; ++i) r += tail[i];
      return r;
    }
    double l0 = a[0] + a[2], l1 = a[1] + a[3];
    if (nt >= 2) {
      l0 += tail[0];
      l1 += tail[1];
    }
    double r = l0 + l1;
    if (nt & 1) r += tail[nt - 1];
    return r;
  }
};

// X^T d for one column with K >= 2.
struct Pair2 {
  double a[2] = {0.0, 0.0};

  double finish(int64_t N, const double* x, const double* d) const {
    if (N == 1) return x[0] * d[0];
    double r = a[0] + a[1];
    if (N & 1) {
      const double p = x[N - 1] * d[N - 1];
      r = r + p;
    }
    return r;
  }
};

// Rows [b, b + m) of X^T d for Cols columns with K >= 2, in Pair2's order,
// up to the block's last full pair. The columns share one pass, so their
// chains of fused multiply-adds, which Eigen's order makes two lanes deep,
// overlap with each other.
template <int Cols>
[[gnu::always_inline]] inline void pair_columns(const double* const* x,
                                                const double* d, int64_t b,
                                                int64_t m, Pair2* acc) {
  (void)b;
  int64_t i = 0;
#ifdef STANLI_FGLM_NEON
  float64x2_t v[Cols];
  for (int c = 0; c < Cols; ++c) v[c] = vld1q_f64(acc[c].a);
  for (; i + 4 <= m; i += 4) {
    const float64x2_t d0 = vld1q_f64(d + i), d1 = vld1q_f64(d + i + 2);
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), d0);
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i + 2), d1);
  }
  if (i + 2 <= m) {
    const float64x2_t dv = vld1q_f64(d + i);
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), dv);
  }
  for (int c = 0; c < Cols; ++c) vst1q_f64(acc[c].a, v[c]);
#elif defined(__SSE2__)
  __m128d v[Cols];
  for (int c = 0; c < Cols; ++c) v[c] = _mm_loadu_pd(acc[c].a);
  for (; i + 4 <= m; i += 4) {
    const __m128d d0 = _mm_loadu_pd(d + i), d1 = _mm_loadu_pd(d + i + 2);
    for (int c = 0; c < Cols; ++c)
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i), d0, v[c]);
    for (int c = 0; c < Cols; ++c)
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i + 2), d1, v[c]);
  }
  if (i + 2 <= m) {
    const __m128d dv = _mm_loadu_pd(d + i);
    for (int c = 0; c < Cols; ++c)
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i), dv, v[c]);
  }
  for (int c = 0; c < Cols; ++c) _mm_storeu_pd(acc[c].a, v[c]);
#else
  double v[Cols][2];
  for (int c = 0; c < Cols; ++c) {
    v[c][0] = acc[c].a[0];
    v[c][1] = acc[c].a[1];
  }
  for (; i + 2 <= m; i += 2)
    for (int c = 0; c < Cols; ++c) {
      v[c][0] = fglm::madd(x[c][i], d[i], v[c][0]);
      v[c][1] = fglm::madd(x[c][i + 1], d[i + 1], v[c][1]);
    }
  for (int c = 0; c < Cols; ++c) {
    acc[c].a[0] = v[c][0];
    acc[c].a[1] = v[c][1];
  }
#endif
}

// One pass for a block's sums: Redux4 for lp and d up to the last full
// group of four rows, and Pair2 for Cols columns (K >= 2) up to the last
// full pair, so that the chains of additions overlap.
template <int Cols>
[[gnu::always_inline]] inline void block_sums(const double* lp, const double* d,
                                              const double* const* x, int64_t m,
                                              Redux4& lps, Redux4& ds,
                                              Pair2* cols) {
#ifdef STANLI_FGLM_NEON
  float64x2_t la01 = vld1q_f64(lps.a), la23 = vld1q_f64(lps.a + 2);
  float64x2_t da01 = vld1q_f64(ds.a), da23 = vld1q_f64(ds.a + 2);
  float64x2_t v[Cols > 0 ? Cols : 1];
  for (int c = 0; c < Cols; ++c) v[c] = vld1q_f64(cols[c].a);
  int64_t i = 0;
  for (; i + 4 <= m; i += 4) {
    const float64x2_t d0 = vld1q_f64(d + i), d1 = vld1q_f64(d + i + 2);
    la01 = vaddq_f64(la01, vld1q_f64(lp + i));
    la23 = vaddq_f64(la23, vld1q_f64(lp + i + 2));
    da01 = vaddq_f64(da01, d0);
    da23 = vaddq_f64(da23, d1);
    for (int c = 0; c < Cols; ++c) {
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), d0);
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i + 2), d1);
    }
  }
  if (i + 2 <= m)
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), vld1q_f64(d + i));
  vst1q_f64(lps.a, la01);
  vst1q_f64(lps.a + 2, la23);
  vst1q_f64(ds.a, da01);
  vst1q_f64(ds.a + 2, da23);
  for (int c = 0; c < Cols; ++c) vst1q_f64(cols[c].a, v[c]);
#elif defined(__SSE2__)
  __m128d la01 = _mm_loadu_pd(lps.a), la23 = _mm_loadu_pd(lps.a + 2);
  __m128d da01 = _mm_loadu_pd(ds.a), da23 = _mm_loadu_pd(ds.a + 2);
  __m128d v[Cols > 0 ? Cols : 1];
  for (int c = 0; c < Cols; ++c) v[c] = _mm_loadu_pd(cols[c].a);
  int64_t i = 0;
  for (; i + 4 <= m; i += 4) {
    const __m128d d0 = _mm_loadu_pd(d + i), d1 = _mm_loadu_pd(d + i + 2);
    la01 = _mm_add_pd(la01, _mm_loadu_pd(lp + i));
    la23 = _mm_add_pd(la23, _mm_loadu_pd(lp + i + 2));
    da01 = _mm_add_pd(da01, d0);
    da23 = _mm_add_pd(da23, d1);
    for (int c = 0; c < Cols; ++c) {
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i), d0, v[c]);
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i + 2), d1, v[c]);
    }
  }
  if (i + 2 <= m) {
    const __m128d d0 = _mm_loadu_pd(d + i);
    for (int c = 0; c < Cols; ++c)
      v[c] = sse2_madd(_mm_loadu_pd(x[c] + i), d0, v[c]);
  }
  _mm_storeu_pd(lps.a, la01);
  _mm_storeu_pd(lps.a + 2, la23);
  _mm_storeu_pd(ds.a, da01);
  _mm_storeu_pd(ds.a + 2, da23);
  for (int c = 0; c < Cols; ++c) _mm_storeu_pd(cols[c].a, v[c]);
#else
  const int64_t mq = m / 4 * 4;
  lps.add(lp, 0, mq);
  ds.add(d, 0, mq);
  if constexpr (Cols > 0) pair_columns<Cols>(x, d, 0, m, cols);
#endif
}

using BlockSumsFn = void (*)(const double*, const double*, const double* const*,
                             int64_t, Redux4&, Redux4&, Pair2*);

BlockSumsFn block_sums_for(int64_t cols) {
  switch (cols) {
    case 0:
      return block_sums<0>;
    case 1:
      return block_sums<1>;
    case 2:
      return block_sums<2>;
    case 3:
      return block_sums<3>;
    default:
      return block_sums<4>;
  }
}

// pair_columns for columns [k0, k0 + cols) of X, eight at a time.
void pair_columns_block(const double* X, int64_t N, int64_t k0, int64_t cols,
                        const double* d, int64_t b, int64_t m, Pair2* acc) {
  using PairColsFn =
      void (*)(const double* const*, const double*, int64_t, int64_t, Pair2*);
  static constexpr PairColsFn kPairFns[8] = {
      pair_columns<1>, pair_columns<2>, pair_columns<3>, pair_columns<4>,
      pair_columns<5>, pair_columns<6>, pair_columns<7>, pair_columns<8>};
  const int64_t end = k0 + cols;
  const double* col = X + k0 * N;
  for (int64_t k = k0; k < end; k += 8) {
    const double* x[8];
    const int64_t n = std::min<int64_t>(end - k, 8);
    for (int64_t c = 0; c < n; ++c) {
      x[c] = col + b;
      col += N;
    }
    kPairFns[n - 1](x, d, b, m, acc + k);
  }
}

// X^T d for a single column (K = 1).
struct Inner8 {
  double p[4][2] = {};

  // Rows [b, b + m) up to the last full group of eight.
  [[gnu::always_inline]] inline void add(const double* x, const double* d,
                                         int64_t b, int64_t m, int64_t N) {
    if (N < 8) return;
    const int64_t end = std::min(m, N / 8 * 8 - b);
#if defined(__SSE2__)
    __m128d p0 = _mm_loadu_pd(p[0]), p1 = _mm_loadu_pd(p[1]),
            p2 = _mm_loadu_pd(p[2]), p3 = _mm_loadu_pd(p[3]);
    for (int64_t i = 0; i + 8 <= end; i += 8) {
      p0 = sse2_madd(_mm_loadu_pd(x + i), _mm_loadu_pd(d + i), p0);
      p1 = sse2_madd(_mm_loadu_pd(x + i + 2), _mm_loadu_pd(d + i + 2), p1);
      p2 = sse2_madd(_mm_loadu_pd(x + i + 4), _mm_loadu_pd(d + i + 4), p2);
      p3 = sse2_madd(_mm_loadu_pd(x + i + 6), _mm_loadu_pd(d + i + 6), p3);
    }
    _mm_storeu_pd(p[0], p0);
    _mm_storeu_pd(p[1], p1);
    _mm_storeu_pd(p[2], p2);
    _mm_storeu_pd(p[3], p3);
#else
    for (int64_t i = 0; i + 8 <= end; i += 8)
      for (int q = 0; q < 4; ++q)
        for (int l = 0; l < 2; ++l)
          p[q][l] = fglm::madd(x[i + 2 * q + l], d[i + 2 * q + l], p[q][l]);
#endif
  }

  // x and d are the whole column and d.
  double finish(int64_t N, const double* x, const double* d) {
    const int64_t packets = N / 2, quad_end = N / 8 * 8, pend = N / 2 * 2;
    if (packets == 0) return x[0] * d[0];
    if (packets < 4) {
      for (int64_t q = 0; q < packets; ++q)
        for (int l = 0; l < 2; ++l) p[q][l] = x[2 * q + l] * d[2 * q + l];
    } else {
      for (int64_t q = 0; quad_end + 2 * q < pend; ++q)
        for (int l = 0; l < 2; ++l) {
          const int64_t i = quad_end + 2 * q + l;
          p[q][l] = fglm::madd(x[i], d[i], p[q][l]);
        }
      for (int l = 0; l < 2; ++l) p[2][l] = p[2][l] + p[3][l];
    }
    if (packets >= 3)
      for (int l = 0; l < 2; ++l) p[1][l] = p[1][l] + p[2][l];
    if (packets >= 2)
      for (int l = 0; l < 2; ++l) p[0][l] = p[0][l] + p[1][l];
    double r = p[0][0] + p[0][1];
    if (N & 1) {
      const double q = x[N - 1] * d[N - 1];
      r = r + q;
    }
    return r;
  }
};

#ifdef STANLI_FGLM_NEON
// Shared per-row Bernoulli-logit exp phase helpers (zero overhead when inlined
// into fused K == 1 and K <= 6 loops or out-of-line phase helpers).
[[gnu::always_inline]] inline void bernoulli_exp_pair(
    const int* y, float64x2_t eta, const double* base, bool vec_base,
    float64x2_t al_s, float64x2_t two, float64x2_t one, float64x2_t cut,
    uint64x2_t& all_in, double* sg_out, double* yt_out, double* u_out) {
  const float64x2_t alv = vec_base ? vld1q_f64(base) : al_s;
  const float64x2_t sg =
      vsubq_f64(vmulq_f64(two, vcvtq_f64_s64(vmovl_s32(vld1_s32(y)))), one);
  const float64x2_t yt = vmulq_f64(sg, vaddq_f64(eta, alv));
  const float64x2_t av = vabsq_f64(yt);
  const uint64x2_t in = vcleq_f64(av, cut);
  all_in = vandq_u64(all_in, in);
  vst1q_f64(sg_out, sg);
  vst1q_f64(yt_out, yt);
  vst1q_f64(u_out, fglm::exp_neg_upto_20_neon(vbslq_f64(in, av, cut)));
}

[[gnu::always_inline]] inline bool bernoulli_exp_scalar(int yi, double eta,
                                                        double alv,
                                                        double& sg_out,
                                                        double& yt_out,
                                                        double& u_out) {
  const double sg = 2.0 * yi - 1.0;
  const double yt = sg * (eta + alv);
  if (!(std::fabs(yt) <= fglm::kCutoff)) return false;
  sg_out = sg;
  yt_out = yt;
  u_out = fglm::exp_neg_upto_20_tab(std::fabs(yt));
  return true;
}

template <typename PairHook>
[[gnu::always_inline]] inline void bernoulli_lpd_reduce(
    const double* yt_buf, const double* sg_buf, double* u_d_buf, bool write_out,
    bool store_d, double* lp, double* d, int64_t m, Redux4& lps, Redux4& ds,
    PairHook&& on_pair) {
  float64x2_t la01 = vld1q_f64(lps.a), la23 = vld1q_f64(lps.a + 2);
  float64x2_t da01 = vld1q_f64(ds.a), da23 = vld1q_f64(ds.a + 2);
  auto step = [&](int64_t j, float64x2_t& lv,
                  float64x2_t& dv) __attribute__((always_inline)) {
    fglm::lp_d_neon(vld1q_f64(yt_buf + j), vld1q_f64(u_d_buf + j),
                    vld1q_f64(sg_buf + j), lv, dv);
    if (write_out) {
      vst1q_f64(lp + j, lv);
      vst1q_f64(d + j, dv);
    }
    if (store_d) vst1q_f64(u_d_buf + j, dv);
    on_pair(j, dv);
  };
  int64_t i = 0;
  for (; i + 4 <= m; i += 4) {
    float64x2_t l0, d0, l1, d1;
    step(i, l0, d0);
    step(i + 2, l1, d1);
    la01 = vaddq_f64(la01, l0);
    la23 = vaddq_f64(la23, l1);
    da01 = vaddq_f64(da01, d0);
    da23 = vaddq_f64(da23, d1);
  }
  if (i + 2 <= m) {
    float64x2_t l0, d0;
    step(i, l0, d0);
    i += 2;
  }
  for (; i < m; ++i)
    if (write_out)
      fglm::lp_d_scalar<true>(yt_buf[i], u_d_buf[i], sg_buf[i], lp[i], d[i]);
  vst1q_f64(lps.a, la01);
  vst1q_f64(lps.a + 2, la23);
  vst1q_f64(ds.a, da01);
  vst1q_f64(ds.a + 2, da23);
}

// Single-pass fused NEON Bernoulli-logit block for K == 1 (no gathers or a):
// computes sign, eta = x0 * beta0, yt = sign * (eta + base), exp(-|yt|), lp,
// d, Redux4 and Inner8 in one streaming loop. Skips storing lp/d when
// write_out is false. Restores sums and returns false if any |yt| > 20 or NaN.
template <bool BetaSums>
[[gnu::noinline]] bool bernoulli_block_k1_fused(
    const int* y, const double* x0, double beta0, const double* base,
    bool vec_base, bool write_out, double* lp, double* d, int64_t m,
    int64_t inner8_end, Redux4& lps, Redux4& ds, Inner8& col1) {
  const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
  const float64x2_t cut = vdupq_n_f64(fglm::kCutoff);
  const float64x2_t b0 = vdupq_n_f64(beta0);
  const float64x2_t al_s = vdupq_n_f64(base[0]);
  uint64x2_t all_in = vdupq_n_u64(~uint64_t{0});
  alignas(64) double yt_buf[kBlock], u_buf[kBlock], sg_buf[kBlock];
  int64_t i = 0;
  for (; i + 2 <= m; i += 2)
    bernoulli_exp_pair(y + i, vmulq_f64(vld1q_f64(x0 + i), b0),
                       base + (vec_base ? i : 0), vec_base, al_s, two, one, cut,
                       all_in, sg_buf + i, yt_buf + i, u_buf + i);
  for (; i < m; ++i)
    if (!bernoulli_exp_scalar(y[i], x0[i] * beta0, base[vec_base ? i : 0],
                              sg_buf[i], yt_buf[i], u_buf[i]))
      return false;
  if ((vgetq_lane_u64(all_in, 0) & vgetq_lane_u64(all_in, 1)) == 0)
    return false;
  float64x2_t p[4];
  if constexpr (BetaSums)
    for (int q = 0; q < 4; ++q) p[q] = vld1q_f64(col1.p[q]);
  bernoulli_lpd_reduce(yt_buf, sg_buf, u_buf, write_out, false, lp, d, m, lps,
                       ds, [&](int64_t j, float64x2_t dv) {
                         if constexpr (BetaSums) {
                           if (j < inner8_end) {
                             float64x2_t xv = vld1q_f64(x0 + j);
                             const int64_t q = (j >> 1) & 3;
                             if (q == 0)
                               p[0] = vfmaq_f64(p[0], xv, dv);
                             else if (q == 1)
                               p[1] = vfmaq_f64(p[1], xv, dv);
                             else if (q == 2)
                               p[2] = vfmaq_f64(p[2], xv, dv);
                             else
                               p[3] = vfmaq_f64(p[3], xv, dv);
                           }
                         }
                       });
  if constexpr (BetaSums)
    for (int q = 0; q < 4; ++q) vst1q_f64(col1.p[q], p[q]);
  return true;
}

// Shared out-of-line transcendental phases for fused NEON Bernoulli-logit
// blocks (K in [7, 8] or !BetaSums).
[[gnu::noinline]] bool bernoulli_exp_phase_inplace(
    const int* y, const double* base, bool vec_base, int64_t m, double* yt_buf,
    double* sg_buf, double* u_buf) {
  const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
  const float64x2_t cut = vdupq_n_f64(fglm::kCutoff);
  const float64x2_t al_s = vdupq_n_f64(base[0]);
  uint64x2_t all_in = vdupq_n_u64(~uint64_t{0});
  int64_t i = 0;
  for (; i + 2 <= m; i += 2)
    bernoulli_exp_pair(y + i, vld1q_f64(yt_buf + i), base + (vec_base ? i : 0),
                       vec_base, al_s, two, one, cut, all_in, sg_buf + i,
                       yt_buf + i, u_buf + i);
  for (; i < m; ++i)
    if (!bernoulli_exp_scalar(y[i], yt_buf[i], base[vec_base ? i : 0],
                              sg_buf[i], yt_buf[i], u_buf[i]))
      return false;
  return (vgetq_lane_u64(all_in, 0) & vgetq_lane_u64(all_in, 1)) != 0;
}

[[gnu::noinline]] void bernoulli_lpd_phase_inplace(const double* yt_buf,
                                                   const double* sg_buf,
                                                   bool write_out, bool store_d,
                                                   double* lp, double* d,
                                                   int64_t m, double* u_d_buf,
                                                   Redux4& lps, Redux4& ds) {
  bernoulli_lpd_reduce(yt_buf, sg_buf, u_d_buf, write_out, store_d, lp, d, m,
                       lps, ds, [](int64_t, float64x2_t) {});
}

// Single-pass fused NEON Bernoulli-logit block for K in [2, 8] (no gathers or
// scalar offset a). Keeps hot K <= 6 BetaSums=true fully fused single-pass;
// routes K >= 7 and !BetaSums through the shared out-of-line phases.
template <int Cols, bool BetaSums>
[[gnu::noinline]] bool bernoulli_block_fused(
    const int* y, const double* const* x, const double* beta,
    const double* base, bool vec_base, bool write_out, double* lp, double* d,
    int64_t m, Redux4& lps, Redux4& ds, Pair2* cols) {
  float64x2_t bv[Cols];
  for (int c = 0; c < Cols; ++c) bv[c] = vdupq_n_f64(beta[c]);
  alignas(64) double yt_buf[kBlock], u_buf[kBlock], sg_buf[kBlock];
  auto eta_pair = [&](int64_t i) {
    float64x2_t eta = vmulq_f64(vld1q_f64(x[0] + i), bv[0]);
    for (int c = 1; c < Cols; ++c)
      eta = vfmaq_f64(eta, vld1q_f64(x[c] + i), bv[c]);
    return eta;
  };
  auto eta_scalar = [&](int64_t i) {
    double eta = x[0][i] * beta[0];
    for (int c = 1; c < Cols; ++c) eta = fglm::madd(x[c][i], beta[c], eta);
    return eta;
  };
  if constexpr (Cols >= 7 || !BetaSums) {
    int64_t i = 0;
    for (; i + 2 <= m; i += 2) vst1q_f64(yt_buf + i, eta_pair(i));
    for (; i < m; ++i) yt_buf[i] = eta_scalar(i);
    if (!bernoulli_exp_phase_inplace(y, base, vec_base, m, yt_buf, sg_buf,
                                     u_buf))
      return false;
    bernoulli_lpd_phase_inplace(yt_buf, sg_buf, write_out, BetaSums, lp, d, m,
                                u_buf, lps, ds);
    if constexpr (BetaSums) {
      float64x2_t cv[Cols];
      for (int c = 0; c < Cols; ++c) cv[c] = vld1q_f64(cols[c].a);
      for (int64_t j = 0; j + 2 <= m; j += 2) {
        const float64x2_t dv = vld1q_f64(u_buf + j);
        for (int c = 0; c < Cols; ++c)
          cv[c] = vfmaq_f64(cv[c], vld1q_f64(x[c] + j), dv);
      }
      for (int c = 0; c < Cols; ++c) vst1q_f64(cols[c].a, cv[c]);
    }
    return true;
  } else {
    const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
    const float64x2_t cut = vdupq_n_f64(fglm::kCutoff);
    const float64x2_t al_s = vdupq_n_f64(base[0]);
    uint64x2_t all_in = vdupq_n_u64(~uint64_t{0});
    int64_t i = 0;
    for (; i + 2 <= m; i += 2)
      bernoulli_exp_pair(y + i, eta_pair(i), base + (vec_base ? i : 0),
                         vec_base, al_s, two, one, cut, all_in, sg_buf + i,
                         yt_buf + i, u_buf + i);
    for (; i < m; ++i)
      if (!bernoulli_exp_scalar(y[i], eta_scalar(i), base[vec_base ? i : 0],
                                sg_buf[i], yt_buf[i], u_buf[i]))
        return false;
    if ((vgetq_lane_u64(all_in, 0) & vgetq_lane_u64(all_in, 1)) == 0)
      return false;
    // Load accumulators only after Phase 1 succeeds to avoid register spills.
    float64x2_t cv[Cols];
    for (int c = 0; c < Cols; ++c) cv[c] = vld1q_f64(cols[c].a);
    bernoulli_lpd_reduce(yt_buf, sg_buf, u_buf, write_out, false, lp, d, m, lps,
                         ds, [&](int64_t j, float64x2_t dv) {
                           for (int c = 0; c < Cols; ++c)
                             cv[c] = vfmaq_f64(cv[c], vld1q_f64(x[c] + j), dv);
                         });
    for (int c = 0; c < Cols; ++c) vst1q_f64(cols[c].a, cv[c]);
    return true;
  }
}
#endif

// ---- Stan Math's own function, for its checks ------------------------------
// Calls the double-typed Stan Math density on the same arguments with
// propto = false, so every check runs; returns its value if none throws.
double stan_reference(const Site& s) {
  using Eigen::Map;
  const Map<const Eigen::MatrixXd> X(s.X, s.N, s.K);
  const Map<const Eigen::VectorXd> beta(s.beta, s.K);
  Eigen::VectorXd alpha(s.N);
  for (int64_t n = 0; n < s.N; ++n) alpha[n] = alpha_at(s, n);
  const auto with_alpha = [&](auto&& f) {
    if (s.scalar_alpha()) return f(alpha[0]);
    return f(alpha);
  };
  const auto with_aux = [&](auto&& f) {
    if (!s.aux_vec) return f(s.aux[0]);
    return f(Map<const Eigen::VectorXd>(s.aux, s.N));
  };
  if ((s.flags & kFusedGlmSourceSemantics) != 0) {
    const bool eta_a_first = (s.flags & kFusedGlmEtaPlusAFirst) != 0;
    Eigen::VectorXd eta = X * beta;
    if (eta_a_first) {
      eta.array() += s.a;
      if (s.base_vec)
        eta += Map<const Eigen::VectorXd>(s.base, s.N);
      else
        eta.array() += s.base[0];
    } else {
      eta += alpha;
    }
    if (s.family == GlmFamily::BernoulliLogit) {
      const Map<const Eigen::VectorXi> y(s.y_int, s.N);
      return stan::math::bernoulli_logit_lpmf<false>(y, eta);
    }
  }
  switch (s.family) {
    case GlmFamily::BernoulliLogit: {
      const Map<const Eigen::VectorXi> y(s.y_int, s.N);
      return with_alpha([&](const auto& al) {
        return stan::math::bernoulli_logit_glm_lpmf<false>(y, X, al, beta);
      });
    }
    case GlmFamily::PoissonLog: {
      const Map<const Eigen::VectorXi> y(s.y_int, s.N);
      return with_alpha([&](const auto& al) {
        return stan::math::poisson_log_glm_lpmf<false>(y, X, al, beta);
      });
    }
    case GlmFamily::NegBinomial2Log: {
      const Map<const Eigen::VectorXi> y(s.y_int, s.N);
      return with_alpha([&](const auto& al) {
        return with_aux([&](const auto& phi) {
          return stan::math::neg_binomial_2_log_glm_lpmf<false>(y, X, al, beta,
                                                                phi);
        });
      });
    }
    case GlmFamily::NormalId: {
      const Map<const Eigen::VectorXd> y(s.y_real, s.N);
      return with_alpha([&](const auto& al) {
        return with_aux([&](const auto& sigma) {
          return stan::math::normal_id_glm_lpdf<false>(y, X, al, beta, sigma);
        });
      });
    }
  }
  throw std::logic_error("fused GLM: unknown family");
}

[[noreturn]] void expect_throw(const Site& s) {
  stan_reference(s);
  throw std::logic_error(
      "fused GLM: Stan Math accepted what the kernel did not");
}

// ---- scratch ---------------------------------------------------------------
// [d (N)] [X^T d (K)] [sum d] [aux partial (1 or N, with an aux)] [valid]
// [sum(d * Z) per group of gather 1 (G1)] [of gather 2 (G2)]. valid is 0
// before a forward, then 1, plus 2 and 4 when the forward left the group
// sums of gather 1 and 2.
struct Scratch {
  double* d;
  double* xtd;
  double* dsum;
  double* auxp;
  double* valid;
  double* part1;
  double* part2;
};

int64_t aux_len(const FusedGlmLayout& L) {
  return L.role[kRoleAux].present() ? L.role[kRoleAux].len : 0;
}

int64_t group_len(const FusedGlmLayout& L, int role) {
  return L.n_gathers > (role == kRoleR1 ? 0 : 1) ? L.role[role].len : 0;
}

Scratch scratch_of(double* p, const FusedGlmRoleRef* roles, int n_gathers,
                   int64_t N, int64_t K) {
  const int64_t naux = roles[kRoleAux].present() ? roles[kRoleAux].len : 0;
  const int64_t g1 = n_gathers > 0 ? roles[kRoleR1].len : 0;
  double* valid = p + N + K + 1 + naux;
  return {p, p + N, p + N + K, p + N + K + 1, valid, valid + 1, valid + 1 + g1};
}

// The checks that Stan Math makes before any arithmetic, with the result
// when propto drops every term. Returns true when the op's value is 0.
bool early_checks(const Site& s) {
  const int64_t N = s.N;
  const bool propto = s.mode.propto;
  switch (s.family) {
    case GlmFamily::BernoulliLogit: {
      unsigned bad = 0;
      if (!(s.flags & kFusedGlmOutcomesValid))
        for (int64_t n = 0; n < N; ++n)
          bad |= static_cast<unsigned>(s.y_int[n]) > 1u;
      if (bad) expect_throw(s);
      if (propto && !s.active(s.bits.x) && !s.active(s.bits.alpha) &&
          !s.active(s.bits.beta)) {
        bool nf = false;
        for (int64_t k = 0; k < s.K; ++k) nf |= !std::isfinite(s.beta[k]);
        for (int64_t n = 0; n < N; ++n) nf |= !std::isfinite(alpha_at(s, n));
        for (int64_t i = 0; i < N * s.K; ++i) nf |= !std::isfinite(s.X[i]);
        if (nf) expect_throw(s);
        return true;
      }
      return false;
    }
    case GlmFamily::PoissonLog: {
      bool bad = false;
      if (!(s.flags & kFusedGlmOutcomesValid))
        for (int64_t n = 0; n < N; ++n) bad |= s.y_int[n] < 0;
      if (bad) expect_throw(s);
      if (propto && !s.active(s.bits.x) && !s.active(s.bits.alpha) &&
          !s.active(s.bits.beta)) {
        bool nf = false;
        for (int64_t k = 0; k < s.K; ++k) nf |= !std::isfinite(s.beta[k]);
        for (int64_t n = 0; n < N; ++n) nf |= !std::isfinite(alpha_at(s, n));
        for (int64_t i = 0; i < N * s.K; ++i) nf |= !std::isfinite(s.X[i]);
        if (nf) expect_throw(s);
        return true;
      }
      return false;
    }
    case GlmFamily::NormalId: {
      const int64_t ns = s.aux_vec ? N : 1;
      bool bad = false;
      for (int64_t n = 0; n < ns; ++n)
        bad |= !(s.aux[n] > 0.0 && std::isfinite(s.aux[n]));
      if (bad) expect_throw(s);
      if (propto && !s.active(s.bits.y) && !s.active(s.bits.x) &&
          !s.active(s.bits.alpha) && !s.active(s.bits.beta) &&
          !s.active(s.bits.aux)) {
        bool nf = false;
        for (int64_t k = 0; k < s.K; ++k) nf |= !std::isfinite(s.beta[k]);
        for (int64_t n = 0; n < N; ++n) nf |= !std::isfinite(alpha_at(s, n));
        for (int64_t n = 0; n < N; ++n) nf |= !std::isfinite(s.y_real[n]);
        for (int64_t i = 0; i < N * s.K; ++i) nf |= !std::isfinite(s.X[i]);
        if (nf) expect_throw(s);
        return true;
      }
      return false;
    }
    case GlmFamily::NegBinomial2Log: {
      // beta and alpha first, then y and phi, all before the propto return.
      bool bad = false;
      for (int64_t k = 0; k < s.K; ++k) bad |= !std::isfinite(s.beta[k]);
      if (!(s.flags & kFusedGlmOutcomesValid))
        for (int64_t n = 0; n < N; ++n) bad |= s.y_int[n] < 0;
      const int64_t np = s.aux_vec ? N : 1;
      for (int64_t n = 0; n < np; ++n)
        bad |= !(s.aux[n] > 0.0 && std::isfinite(s.aux[n]));
      const bool none = propto && !s.active(s.bits.x) &&
                        !s.active(s.bits.alpha) && !s.active(s.bits.beta) &&
                        !s.active(s.bits.aux);
      if (none && !bad)
        for (int64_t n = 0; n < N; ++n) bad |= !std::isfinite(alpha_at(s, n));
      if (bad) expect_throw(s);
      return none;
    }
  }
  return false;
}

// A sum that starts from its first term, as Stan Math's row-by-row sums
// (expressions without packet access) do.
struct Seq {
  double v = 0.0;
  bool any = false;
  void add(double x) {
    v = any ? v + x : x;
    any = true;
  }
};

// ---- row chunks -------------------------------------------------------------
// Above the work of row_plan's threshold, the forward cuts the rows into
// chunks of whole groups of eight rows (so that the lanes of Redux4, Pair2
// and Inner8 line up with the global rows). Each chunk keeps its own sums;
// they are added lane by lane in chunk order and finished as one. With a
// gather whose groups are sorted (kFusedGlmSortedJ1/J2), the chunk also adds
// d[n] * Z[n] per group while d is in cache, so that the backward needs one
// multiply per group instead of a pass over the rows.
constexpr int64_t kChunkAlign = 8;
// The fewest rows per group, on average, for which the forward sums d * Z
// per group (sorted groups only); with fewer, the backward scatters as
// before. The two forms round differently, so this shape threshold decides
// bits as well as speed.
constexpr int64_t kGroupRowsMin = 32;

// Kernel::row_cost: the rows, and the estimated forward plus backward cost
// of one row in nanoseconds, a constant per family and shape (row_plan's
// contract) near the Apple M3's.
RowCost glm_row_cost(GlmFamily family, int64_t rows, int64_t cols,
                     int n_gathers) {
  double base = 2.0;
  switch (family) {
    case GlmFamily::BernoulliLogit:
      base = 3.0;
      break;
    case GlmFamily::PoissonLog:
      base = 2.2;
      break;
    case GlmFamily::NormalId:
      base = 1.5;
      break;
    case GlmFamily::NegBinomial2Log:
      base = 13.0;
      break;
  }
  return {rows, base + 0.4 * double(cols) + 0.5 * double(n_gathers),
          kChunkAlign};
}
RowCost fused_glm_row_cost(const int* idata, int64_t n_idata, const int64_t*,
                           int) {
  const FusedGlmLayout L = fused_glm_layout(idata, n_idata);
  const GlmLayout glm = glm_layout(L.glm_idata, L.n_glm_idata);
  return glm_row_cost(L.family, glm.rows, glm.cols, L.n_gathers);
}

// One chunk unless the lowering found the call large enough to cut.
RowPlan plan_of(const Site& s) {
  if (!(s.flags & kFusedGlmRowPlan)) {
    RowPlan one;
    one.rows = s.N;
    return one;
  }
  return row_plan(glm_row_cost(s.family, s.N, s.K, s.n_gathers));
}

// One group's running sum of d * Z within a chunk: each block's run of the
// group is summed in four lanes, and the run sums go into a compensated sum.
struct GroupRun {
  int group = -1;
  double sum = 0.0, err = 0.0;
};

// x[0, n) * z (z_step 0: z[0] for every row; null z: 1) in eight lanes,
// lane l taking rows 8t + l (enough independent additions to keep the
// floating-point units busy), then the lanes added pairwise.
template <int ZKind>  // 0: no z, 1: z per row, 2: one z
[[gnu::always_inline]] inline double run_sum_k(const double* x, const double* z,
                                               int64_t n) {
  double l[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const double zz = ZKind == 2 ? z[0] : 1.0;
  const auto term = [&](int64_t i) {
    if constexpr (ZKind == 0) return x[i];
    if constexpr (ZKind == 1) return x[i] * z[i];
    return x[i] * zz;
  };
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) l[k] += term(i + k);
  for (; i < n; ++i) l[i & 7] += term(i);
  return ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
}

struct GroupEntry {
  int group;
  double sum, err;
};

// The sums of one chunk.
struct FwdSums {
  Redux4 total, dsum;
  Pair2* cols = nullptr;  // K of them, or none
  Inner8 col1;
  Seq nb_yt, nb_lg, nb_ap, nb_phi;
  bool theta_bad = false;
  double tail[4] = {0.0, 0.0, 0.0, 0.0};
  // Per sorted gather: the open run and the chunk's finished groups, which
  // start at the chunk's first row in the caller's entry buffer.
  GroupRun run[2];
  GroupEntry* entries[2] = {nullptr, nullptr};
  int64_t n_entries[2] = {0, 0};

  void close_run(int k) {
    GroupRun& r = run[k];
    if (r.group < 0) return;
    entries[k][n_entries[k]++] = {r.group, r.sum, r.err};
    r = GroupRun();
  }
  // Rows [0, m) of a block: J their groups (never decreasing), x their d,
  // z their Z.
  void add_groups(int k, const int* J, const double* x, const double* z,
                  int64_t z_step, int64_t m) {
    GroupRun& r = run[k];
    int64_t i = 0;
    while (i < m) {
      const int g = J[i];
      const int64_t j = std::upper_bound(J + i + 1, J + m, g) - J;
      const double v = !z       ? run_sum_k<0>(x + i, nullptr, j - i)
                       : z_step ? run_sum_k<1>(x + i, z + i, j - i)
                                : run_sum_k<2>(x + i, z, j - i);
      if (g != r.group) {
        close_run(k);
        r.group = g;
      }
      two_sum_into(r.sum, v, r.err);
      i = j;
    }
  }
};

void fused_glm_fwd(KernelCtx& ctx) {
  FusedGlmLayout fallback_L;
  const Site s = site_of(ctx, fallback_L);
  const int64_t N = s.N, K = s.K;
  const Scratch sc = scratch_of(ctx.scratch, s.roles, s.n_gathers, N, K);
  *sc.valid = 0.0;
  if (N == 0 || early_checks(s)) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const bool record = !values_only(ctx);
  const bool propto = s.mode.propto;
  const bool beta_sums = record && s.active(s.bits.beta);
  const bool aux_partial = record && s.active(s.bits.aux);
  ScratchMark scratch(ctx_scratch(ctx));
  // The sums, in Stan Math's order (see Redux4).
  // Chunk c's column sums are col_pool[c * ncols, (c + 1) * ncols); chunk 0's
  // end up holding the whole.
  const int64_t ncols = beta_sums && K >= 2 ? K : 0;
  Inner8 col1;
  double S = 0.0, dsum_v = 0.0;
  // Family constants.
  double inv_sigma = 0.0, log_phi = 0.0, inv_phi = 0.0, lg_phi = 0.0;
  bool inc_phi = false, inc_xab = false, exact_big_y = false;
  if (s.family == GlmFamily::NormalId && !s.aux_vec) inv_sigma = 1.0 / s.aux[0];
  // neg_binomial_2_log_glm adds three sums of its own besides sum(d):
  // sum((y + phi) * lse) in redux order (two plain arrays), and sum(y *
  // theta) and sum(lgamma(y + phi)) row by row (expressions without packet
  // access), as is the scalar phi's partial. Seq keeps that order.
  Seq nb_yt, nb_lg, nb_ap, nb_phi;
  double dg_phi = 0.0;
  // lgamma(y + phi) and digamma(y + phi) per distinct outcome, with a
  // scalar phi (FusedGlmOutcomeData).
  double* lg_memo = nullptr;
  double* dg_memo = nullptr;
  const int32_t* rank = nullptr;
  if (s.family == GlmFamily::NegBinomial2Log) {
    if (!s.aux_vec) {
      log_phi = std::log(s.aux[0]);
      inv_phi = 1.0 / s.aux[0];
    }
    inc_phi = !propto || s.active(s.bits.aux);
    inc_xab = !propto || s.active(s.bits.x) || s.active(s.bits.alpha) ||
              s.active(s.bits.beta);
    exact_big_y = record && s.outcome && s.outcome->max_y > 1000;
    if (!s.aux_vec) {
      const double phi = s.aux[0];
      if (inc_phi) lg_phi = stan::math::lgamma(phi);
      if (aux_partial) dg_phi = stan::math::digamma(phi);
      const std::vector<int>& D = s.outcome->distinct;
      if (!D.empty() && (inc_phi || aux_partial)) {
        rank = s.outcome->rank.data();
        if (inc_phi) lg_memo = scratch.alloc<double>(D.size());
        if (aux_partial) dg_memo = scratch.alloc<double>(D.size());
        int consec = 0;
        for (size_t j = 0; j < D.size(); ++j) {
          if (j == 0 && D[0] == 0) {
            if (inc_phi) lg_memo[0] = lg_phi;
            if (aux_partial) dg_memo[0] = dg_phi;
            consec = 0;
            continue;
          }
          // For consecutive integer outcomes D[j] == D[j-1] + 1 with
          // D[j-1] + phi >= 2 (avoiding sign cancellation near lgamma's zero
          // crossing), step via lgamma(x+1) = lgamma(x) + log(x) and
          // digamma(x+1) = digamma(x) + 1/x (re-anchored every 16 steps).
          if (j > 0 && D[j] == D[j - 1] + 1 && consec < 16) {
            const double prev = D[j - 1] + phi;
            if (prev >= 2.0 && std::isfinite(prev)) {
              const bool is_zero = D[j - 1] == 0;
              if (inc_phi)
                lg_memo[j] =
                    lg_memo[j - 1] + (is_zero ? log_phi : std::log(prev));
              if (aux_partial)
                dg_memo[j] =
                    dg_memo[j - 1] + (is_zero ? inv_phi : (1.0 / prev));
              ++consec;
              continue;
            }
          }
          const double yp = D[j] + phi;
          if (inc_phi) lg_memo[j] = stan::math::lgamma(yp);
          if (aux_partial) dg_memo[j] = stan::math::digamma(yp);
          consec = 0;
        }
      }
    }
    // A vector phi's sum(multiply_log(phi, phi) - lgamma(phi)) continues
    // from the log factorials, row by row.
    if (s.aux_vec && inc_phi && !propto) {
      nb_phi.v = -s.outcome->lgamma_y_sum;
      nb_phi.any = true;
    }
  }
  bool theta_bad = false;

  // The other families' sums, after their elements (block_sums): lp, d and
  // up to four columns of X^T d in one pass, the rest of the columns after.
  const int64_t sum_cols = beta_sums && K >= 2 ? std::min<int64_t>(K, 4) : 0;
  const BlockSumsFn sums_fn = block_sums_for(sum_cols);
  // Rows [r0, r1) into the sums A. Its locals shadow the caller's sums, so
  // that they stay in registers; all scratch buffers are allocated on the
  // calling thread's arena before row_for and never touched concurrently.
  const double* lg_memo_p = lg_memo;
  const double* dg_memo_p = dg_memo;
  bool part[2] = {false, false};
  // Whether the backward reads d row by row. When it does not, a block
  // keeps its d in L1; the blocks with the last eight rows still store
  // theirs, which the sums' tails read.
  bool keep_d = true;
  const auto rows = [&](int64_t r0, int64_t r1,
                        FwdSums& A) __attribute__((always_inline)) {
    // The caller's constants as locals of this call: read through the
    // closure, a double could alias the rows' stores and be loaded again
    // on every row.
    const bool record_in = record, propto_in = propto, beta_sums_in = beta_sums,
               aux_partial_in = aux_partial, inc_phi_in = inc_phi,
               inc_xab_in = inc_xab, exact_big_y_in = exact_big_y,
               keep_d_in = keep_d;
    const double inv_sigma_in = inv_sigma, log_phi_in = log_phi,
                 inv_phi_in = inv_phi, dg_phi_in = dg_phi;
    const int32_t* rank_in = rank;
    const int64_t N_in = N, K_in = K, sum_cols_in = sum_cols;
    const BlockSumsFn sums_fn_in = sums_fn;
    const bool record = record_in, propto = propto_in, beta_sums = beta_sums_in,
               aux_partial = aux_partial_in, inc_phi = inc_phi_in,
               inc_xab = inc_xab_in, exact_big_y = exact_big_y_in,
               keep_d = keep_d_in;
    const double inv_sigma = inv_sigma_in, log_phi = log_phi_in,
                 inv_phi = inv_phi_in, dg_phi = dg_phi_in;
    const int32_t* rank = rank_in;
    const int64_t N = N_in, K = K_in, sum_cols = sum_cols_in;
    const BlockSumsFn sums_fn = sums_fn_in;
    (void)record;
    (void)propto;
    (void)K;
    (void)inc_xab;
    Redux4 total = A.total, dsum = A.dsum;
    Inner8 col1 = A.col1;
    Seq nb_yt = A.nb_yt, nb_lg = A.nb_lg, nb_ap = A.nb_ap, nb_phi = A.nb_phi;
    bool theta_bad = false;
    Pair2* const cols = A.cols;
    const double* lg_memo = lg_memo_p;
    const double* dg_memo = dg_memo_p;
    alignas(64) double eta[kBlock];
    alignas(64) double al[kBlock];
    alignas(64) double lp[kBlock];
    alignas(64) double sign[kBlock];
    alignas(64) double d_block[kBlock];
    for (int64_t b = r0; b < r1; b += kBlock) {
      const int64_t m = std::min(kBlock, r1 - b);
      const bool write_out = keep_d || b + m > N - 8;
      double* d = write_out ? sc.d + b : d_block;
      bool summed = false;
#ifdef STANLI_FGLM_NEON
      if (s.family == GlmFamily::BernoulliLogit && s.n_gathers == 0 &&
          !s.has_a && !part[0] && !part[1] &&
          (K == 1 || (K <= 8 && !((N & 1) && b + m == N)))) {
        const int* y = s.y_int + b;
        const double* base_b = s.base + (s.base_vec ? b : 0);
        const int64_t inner8_end = N < 8 ? 0 : std::min(m, N / 8 * 8 - b);
        bool fused_ok = false;
        if (K == 1) {
          fused_ok =
              beta_sums
                  ? bernoulli_block_k1_fused<true>(
                        y, s.X + b, s.beta[0], base_b, s.base_vec, write_out,
                        lp, d, m, inner8_end, total, dsum, col1)
                  : bernoulli_block_k1_fused<false>(
                        y, s.X + b, s.beta[0], base_b, s.base_vec, write_out,
                        lp, d, m, inner8_end, total, dsum, col1);
        } else {
          const double* x[8];
          for (int64_t c = 0; c < K; ++c) x[c] = s.X + c * N + b;
          auto run_k = [&](auto col_tag) {
            constexpr int C = decltype(col_tag)::value;
            return beta_sums ? bernoulli_block_fused<C, true>(
                                   y, x, s.beta, base_b, s.base_vec, write_out,
                                   lp, d, m, total, dsum, cols)
                             : bernoulli_block_fused<C, false>(
                                   y, x, s.beta, base_b, s.base_vec, write_out,
                                   lp, d, m, total, dsum, cols);
          };
          switch (K) {
            case 2:
              fused_ok = run_k(std::integral_constant<int, 2>{});
              break;
            case 3:
              fused_ok = run_k(std::integral_constant<int, 3>{});
              break;
            case 4:
              fused_ok = run_k(std::integral_constant<int, 4>{});
              break;
            case 5:
              fused_ok = run_k(std::integral_constant<int, 5>{});
              break;
            case 6:
              fused_ok = run_k(std::integral_constant<int, 6>{});
              break;
            case 7:
              fused_ok = run_k(std::integral_constant<int, 7>{});
              break;
            default:
              fused_ok = run_k(std::integral_constant<int, 8>{});
              break;
          }
        }
        if (fused_ok) {
          if (b + m == N)
            for (int64_t i = 0; i < m - m / 4 * 4; ++i)
              A.tail[i] = lp[m / 4 * 4 + i];
          continue;
        }
      }
#endif
      block_eta(s, b, m, eta);
      block_alpha(s, b, m, al);
      switch (s.family) {
        case GlmFamily::BernoulliLogit: {
          const int* y = s.y_int + b;
          const bool eta_a_first = (s.flags & kFusedGlmEtaPlusAFirst) != 0;
          int64_t i = 0;
#ifdef STANLI_FGLM_NEON
          {
            const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
            const float64x2_t av = vdupq_n_f64(s.a);
            for (; i + 2 <= m; i += 2) {
              const float64x2_t sg = vsubq_f64(
                  vmulq_f64(two, vcvtq_f64_s64(vmovl_s32(vld1_s32(y + i)))),
                  one);
              vst1q_f64(sign + i, sg);
              float64x2_t ev = vld1q_f64(eta + i);
              if (eta_a_first) ev = vaddq_f64(ev, av);
              vst1q_f64(eta + i,
                        vmulq_f64(sg, vaddq_f64(ev, vld1q_f64(al + i))));
            }
          }
#endif
          for (; i < m; ++i) {
            sign[i] = 2.0 * y[i] - 1.0;
            const double ev = eta_a_first ? eta[i] + s.a : eta[i];
            eta[i] = sign[i] * (ev + al[i]);
          }
          {
            static_assert(sizeof(Pair2) == 2 * sizeof(double),
                          "Pair2 must be contiguous for JIT dispatch");
            int did_sums = 0;
            bool jit_ok = false;
            const int64_t bern_cols_j = beta_sums ? std::min<int64_t>(K, 8) : 0;
            if (beta_sums && K == 1) {
              jit_ok = jit_fused::bernoulli_logit_block_k1(
                  eta, sign, lp, d, m, s.X + b, std::min(m, N / 8 * 8 - b), 1,
                  total.a, dsum.a, &col1.p[0][0], &did_sums);
            } else {
              const double* x_j[8] = {nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr};
              for (int64_t c = 0; c < bern_cols_j; ++c)
                x_j[c] = s.X + c * N + b;
              jit_ok = jit_fused::bernoulli_logit_block(
                  eta, sign, lp, d, m, x_j, bern_cols_j, 1, total.a, dsum.a,
                  cols ? cols[0].a : nullptr, &did_sums);
            }
            if (jit_ok) {
              if (did_sums) {
                summed = true;
                if (beta_sums && K > bern_cols_j && K >= 2)
                  pair_columns_block(s.X, N, bern_cols_j, K - bern_cols_j, d, b,
                                     m, cols);
                break;
              }
              for (int64_t i = 0; i < m; ++i)
                if (!(std::fabs(eta[i]) <= fglm::kCutoff))
                  fglm::stan_element(eta[i], sign[i], lp[i], d[i]);
              break;
            }
          }

          {
#ifdef STANLI_FGLM_TABLES
            fglm::elements<true>(eta, sign, lp, d, m);
#else
            fglm::elements<false>(eta, sign, lp, d, m);
#endif
          }
          for (int64_t i = 0; i < m; ++i)
            if (!(std::fabs(eta[i]) <= fglm::kCutoff))
              fglm::stan_element(eta[i], sign[i], lp[i], d[i]);
          break;
        }
        case GlmFamily::PoissonLog: {
          const int* y = s.y_int + b;
#if !defined(STANLI_FGLM_NEON)
          if (jit_fused::poisson_log_block(eta, al, y, lp, d, m)) break;
#endif
          int64_t i0 = 0;
#if defined(STANLI_FGLM_NEON)
          for (; i0 + 2 <= m; i0 += 2) {
            const float64x2_t theta =
                vaddq_f64(vld1q_f64(eta + i0), vld1q_f64(al + i0));
            bool outside;
            float64x2_t e = fglm::exp_tab_neon(theta, &outside);
            if (outside) {
              double ev[2];
              for (int l = 0; l < 2; ++l)
                ev[l] = fglm::exp_tab(eta[i0 + l] + al[i0 + l]);
              e = vld1q_f64(ev);
            }
            const float64x2_t yd = vcvtq_f64_s64(vmovl_s32(vld1_s32(y + i0)));
            vst1q_f64(lp + i0, vsubq_f64(vmulq_f64(yd, theta), e));
            vst1q_f64(d + i0, vsubq_f64(yd, e));
          }
#endif
          for (int64_t i = i0; i < m; ++i) {
            const double theta = eta[i] + al[i];
            const double e = fast_exp(theta);
            const double yd = static_cast<double>(y[i]);
            lp[i] = yd * theta - e;
            d[i] = yd - e;
          }
          break;
        }
        case GlmFamily::NormalId: {
          const double* y = s.y_real + b;
          if (!s.aux_vec) {
            if (!jit_fused::normal_id_block(y, eta, al, inv_sigma, lp, d, m)) {
              for (int64_t i = 0; i < m; ++i) {
                const double ys = ((y[i] - eta[i]) - al[i]) * inv_sigma;
                lp[i] = ys * ys;
                d[i] = inv_sigma * ys;
              }
            }
          } else {
            const double* sg = s.aux + b;
            double* auxp = sc.auxp + b;
            for (int64_t i = 0; i < m; ++i) {
              const double is = 1.0 / sg[i];
              const double ys = ((y[i] - eta[i]) - al[i]) * is;
              lp[i] = ys * ys;
              d[i] = is * ys;
              if (aux_partial) auxp[i] = (ys * ys - 1.0) * is;
            }
          }
          break;
        }
        case GlmFamily::NegBinomial2Log: {
          const int* y = s.y_int + b;
          double* theta = eta;
          for (int64_t i = 0; i < m; ++i) {
            theta[i] = eta[i] + al[i];
            theta_bad |= !std::isfinite(theta[i]);
          }
          // A vector phi's log (Stan Math's log of an array).
          alignas(64) double lphv[kBlock];
          if (s.aux_vec)
            Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(lphv, m) =
                Eigen::Map<const Eigen::ArrayXd>(s.aux + b, m).log();
          // Compute log_sum_exp(theta, log(phi)) = max + log1p(u) and, when
          // recording gradients, derive p_mu = e/(e+phi) and p_phi =
          // phi/(e+phi) directly from u = exp(-|theta - lph|) with zero extra
          // exp(theta) pass. Lanes with |diff| > kCutoff or NaN fall back to
          // Stan Math.
          alignas(64) double lsev[kBlock];
          alignas(64) double lse_u[kBlock];
          alignas(64) double pmu[kBlock];
          alignas(64) double pph[kBlock];
          bool lse_outside = false;
          {
            int64_t i = 0;
#ifdef STANLI_FGLM_NEON
            const float64x2_t cut = vdupq_n_f64(fglm::kCutoff);
            const float64x2_t lph_s = vdupq_n_f64(log_phi);
            uint64x2_t all_in = vdupq_n_u64(~uint64_t{0});
            for (; i + 2 <= m; i += 2) {
              const float64x2_t th = vld1q_f64(theta + i);
              const float64x2_t lph = s.aux_vec ? vld1q_f64(lphv + i) : lph_s;
              const float64x2_t mx = vbslq_f64(vcgtq_f64(th, lph), th, lph);
              const float64x2_t ad = vabsq_f64(vsubq_f64(th, lph));
              const uint64x2_t in = vcleq_f64(ad, cut);
              all_in = vandq_u64(all_in, in);
              const float64x2_t ac = vbslq_f64(in, ad, cut);
              vst1q_f64(lsev + i, mx);
              vst1q_f64(lse_u + i, fglm::exp_neg_upto_20_neon(ac));
            }
            lse_outside =
                (vgetq_lane_u64(all_in, 0) & vgetq_lane_u64(all_in, 1)) == 0;
#elif defined(STANLI_FGLM_SSE2)
            const __m128d cut = _mm_set1_pd(fglm::kCutoff);
            const __m128d lph_s = _mm_set1_pd(log_phi);
            const __m128d abs_mask =
                _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffLL));
            for (; i + 2 <= m; i += 2) {
              const __m128d th = _mm_loadu_pd(theta + i);
              const __m128d lph = s.aux_vec ? _mm_loadu_pd(lphv + i) : lph_s;
              const __m128d gt = _mm_cmpgt_pd(th, lph);
              const __m128d mx =
                  _mm_or_pd(_mm_and_pd(gt, th), _mm_andnot_pd(gt, lph));
              const __m128d ad = _mm_and_pd(_mm_sub_pd(th, lph), abs_mask);
              const __m128d in = _mm_cmple_pd(ad, cut);
              lse_outside |= (_mm_movemask_pd(in) != 3);
              const __m128d ac =
                  _mm_or_pd(_mm_and_pd(in, ad), _mm_andnot_pd(in, cut));
              _mm_storeu_pd(lsev + i, mx);
              _mm_storeu_pd(lse_u + i, fglm::exp_neg_upto_20_sse2(ac));
            }
#endif
            for (; i < m; ++i) {
              const double th = theta[i];
              const double lph = s.aux_vec ? lphv[i] : log_phi;
              const double ad = std::fabs(th - lph);
              lse_outside |= !(ad <= fglm::kCutoff);
              const double ac = ad <= fglm::kCutoff ? ad : fglm::kCutoff;
              lsev[i] = th > lph ? th : lph;
#ifdef STANLI_FGLM_TABLES
              lse_u[i] = fglm::exp_neg_upto_20_tab(ac);
#else
              lse_u[i] = fglm::exp_neg_upto_20(ac);
#endif
            }
            i = 0;
#ifdef STANLI_FGLM_NEON
            const float64x2_t one = vdupq_n_f64(1.0);
            const float64x2_t lph_s2 = vdupq_n_f64(log_phi);
            for (; i + 2 <= m; i += 2) {
              const float64x2_t u = vld1q_f64(lse_u + i);
              const float64x2_t u1 = vaddq_f64(one, u);
              if (record) {
                const float64x2_t inv_u1 = vdivq_f64(one, u1);
                const float64x2_t th = vld1q_f64(theta + i);
                const float64x2_t lph =
                    s.aux_vec ? vld1q_f64(lphv + i) : lph_s2;
                const uint64x2_t lt = vcltq_f64(th, lph);
                vst1q_f64(pmu + i, vmulq_f64(vbslq_f64(lt, u, one), inv_u1));
                if (aux_partial)
                  vst1q_f64(pph + i, vmulq_f64(vbslq_f64(lt, one, u), inv_u1));
              }
              const float64x2_t mx = vld1q_f64(lsev + i);
              vst1q_f64(lsev + i,
                        vaddq_f64(mx, fglm::log1p_unit_u1_neon(u, u1)));
            }
#elif defined(STANLI_FGLM_SSE2)
            const __m128d one = _mm_set1_pd(1.0);
            const __m128d lph_s2 = _mm_set1_pd(log_phi);
            for (; i + 2 <= m; i += 2) {
              const __m128d u = _mm_loadu_pd(lse_u + i);
              const __m128d u1 = _mm_add_pd(one, u);
              if (record) {
                const __m128d inv_u1 = _mm_div_pd(one, u1);
                const __m128d th = _mm_loadu_pd(theta + i);
                const __m128d lph = s.aux_vec ? _mm_loadu_pd(lphv + i) : lph_s2;
                const __m128d lt = _mm_cmplt_pd(th, lph);
                _mm_storeu_pd(pmu + i,
                              _mm_mul_pd(_mm_or_pd(_mm_and_pd(lt, u),
                                                   _mm_andnot_pd(lt, one)),
                                         inv_u1));
                if (aux_partial)
                  _mm_storeu_pd(pph + i,
                                _mm_mul_pd(_mm_or_pd(_mm_and_pd(lt, one),
                                                     _mm_andnot_pd(lt, u)),
                                           inv_u1));
              }
              const __m128d mx = _mm_loadu_pd(lsev + i);
              _mm_storeu_pd(lsev + i,
                            _mm_add_pd(mx, fglm::log1p_unit_u1_sse2(u, u1)));
            }
#endif
            for (; i < m; ++i) {
              const double u = lse_u[i];
              if (record) {
                const double lph = s.aux_vec ? lphv[i] : log_phi;
                const double inv_u1 = 1.0 / (1.0 + u);
                const bool lt = theta[i] < lph;
                pmu[i] = (lt ? u : 1.0) * inv_u1;
                if (aux_partial) pph[i] = (lt ? 1.0 : u) * inv_u1;
              }
#ifdef STANLI_FGLM_TABLES
              lsev[i] += fglm::log1p_unit_tab(u);
#else
              lsev[i] += fglm::log1p_unit(u);
#endif
            }
            if (lse_outside) [[unlikely]] {
              for (int64_t j = 0; j < m; ++j) {
                const double th = theta[j];
                const double lph = s.aux_vec ? lphv[j] : log_phi;
                if (!(std::fabs(th - lph) <= fglm::kCutoff)) {
                  lsev[j] = th > lph ? th + stan::math::log1p_exp(lph - th)
                                     : lph + stan::math::log1p_exp(th - lph);
                  if (record) {
                    const double phi = s.aux_vec ? s.aux[b + j] : s.aux[0];
                    const double e = std::exp(th);
                    const double ep = e + phi;
                    pmu[j] = e / ep;
                    if (aux_partial) pph[j] = phi / ep;
                  }
                }
              }
            }
          }
          for (int64_t i = 0; i < m; ++i) {
            const double phi = s.aux_vec ? s.aux[b + i] : s.aux[0];
            const double lph = s.aux_vec ? lphv[i] : log_phi;
            const double th = theta[i];
            const double lse = lsev[i];
            const int yi = y[i];
            const double yd = static_cast<double>(yi);
            const double yp = yi + phi;
            lp[i] = yp * lse;
            if (inc_xab) nb_yt.add(yi * th);
            if (inc_phi) {
              if (s.aux_vec)
                nb_phi.add(stan::math::multiply_log(phi, phi) -
                           stan::math::lgamma(phi));
              nb_lg.add(rank ? lg_memo[(size_t)rank[b + i]]
                             : stan::math::lgamma(yp));
            }
            if (!record) continue;
            if (exact_big_y) [[unlikely]] {
              const double e = std::exp(th);
              const double eyp = e * yp;
              const double ep = e + phi;
              d[i] = (std::isfinite(eyp) && std::isfinite(ep))
                         ? (yd - eyp / ep)
                         : (yd - yp * pmu[i]);
            } else {
              d[i] = yd - yp * pmu[i];
            }
            if (aux_partial) {
              const double dg_yp =
                  rank ? dg_memo[(size_t)rank[b + i]] : stan::math::digamma(yp);
              const double iphi = s.aux_vec ? (1.0 / phi) : inv_phi;
              const double yp_over_ep =
                  (std::fabs(th - lph) <= fglm::kCutoff && std::isfinite(iphi))
                      ? (yp * pph[i] * iphi)
                      : (yp / (std::exp(th) + phi));
              if (s.aux_vec) {
                sc.auxp[b + i] = 1 - yp_over_ep + lph - lse + dg_yp -
                                 stan::math::digamma(phi);
              } else {
                nb_ap.add(-yp_over_ep + lph - lse + dg_yp - dg_phi);
              }
            }
          }
          break;
        }
      }
      // The sums of the block's full groups; the last block also finishes
      // them with its tail rows.
      const int64_t mq = m / 4 * 4;
      if (!summed) {
        const double* x[4];
        for (int64_t c = 0; c < sum_cols; ++c) x[c] = s.X + c * N + b;
        sums_fn(lp, d, x, m, total, dsum, cols);
        if (beta_sums && K == 1) col1.add(s.X + b, d, b, m, N);
        if (beta_sums && K > sum_cols && K >= 2)
          pair_columns_block(s.X, N, sum_cols, K - sum_cols, d, b, m, cols);
      }
      if (part[0] || part[1]) {
        const double* dz = d;
        for (int k = 0; k < 2; ++k) {
          if (!part[k]) continue;
          const int* J = (k ? s.J2 : s.J1) + b;
          const double* Z = k ? s.Z2 : s.Z1;
          const bool z_vec = k ? s.z2_vec : s.z1_vec;
          A.add_groups(k, J, dz, Z ? Z + (z_vec ? b : 0) : nullptr,
                       z_vec ? 1 : 0, m);
        }
      }
      if (b + m == N)
        for (int64_t i = 0; i < m - mq; ++i) A.tail[i] = lp[mq + i];
    }
    for (int k = 0; k < 2; ++k)
      if (part[k]) A.close_run(k);
    A.total = total;
    A.dsum = dsum;
    A.col1 = col1;
    A.nb_yt = nb_yt;
    A.nb_lg = nb_lg;
    A.nb_ap = nb_ap;
    A.nb_phi = nb_phi;
    A.theta_bad = theta_bad;
  };
  const RowPlan plan = plan_of(s);
  // Serial bits: one chunk runs the loop exactly as before the partition,
  // with its sums on the stack.
  const int64_t P = plan.chunks;
  Pair2* col_pool = nullptr;
  if (ncols > 0) {
    const auto n_col_pairs = static_cast<size_t>(P * ncols);
    col_pool = scratch.alloc<Pair2>(n_col_pairs);
    std::fill_n(col_pool, n_col_pairs, Pair2());
  }
  // `one` holds the sums of the whole call; with more than one chunk, the
  // chunks' sums are combined into it. Its address is never taken, so
  // with one chunk the compiler keeps it in registers.
  FwdSums one;
  one.cols = col_pool;
  one.nb_phi = nb_phi;
  FwdSums* all = nullptr;
  if (P > 1) {
    all = scratch.alloc<FwdSums>(static_cast<size_t>(P));
    for (int64_t c = 0; c < P; ++c) {
      all[c] = FwdSums();
      all[c].cols = col_pool + c * ncols;
    }
    all[0].nb_phi = nb_phi;
  }
  if (P > 1 && record && s.active(s.bits.alpha)) {
    for (int k = 0; k < s.n_gathers && k < 2; ++k) {
      const bool sorted =
          (s.flags & (k ? kFusedGlmSortedJ2 : kFusedGlmSortedJ1)) != 0;
      // Per-group sums pay only when a group has rows enough: each group
      // costs a binary search and a compensated addition.
      const int64_t G = k ? s.G2 : s.G1;
      if (!sorted || N < kGroupRowsMin * G) continue;
      part[k] = true;
      GroupEntry* entry_buf = scratch.alloc<GroupEntry>(static_cast<size_t>(N));
      for (int64_t c = 0; c < P; ++c)
        all[c].entries[k] = entry_buf + plan.begin(c);
    }
  }
  if (record) {
    const bool alpha = s.active(s.bits.alpha);
    const int f = s.flags;
    keep_d = s.active(s.bits.x) || s.active(s.bits.y) ||
             (alpha && s.base_vec && !(f & kFusedGlmBaseData)) ||
             (alpha && s.n_gathers >= 1 &&
              ((s.Z1 && !(f & kFusedGlmZ1Data)) || !part[0])) ||
             (alpha && s.n_gathers >= 2 &&
              ((s.Z2 && !(f & kFusedGlmZ2Data)) || !part[1]));
  } else {
    keep_d = false;
  }
  if (P == 1) {
    rows(0, N, one);
  } else {
    auto chunk = [&](int64_t c) { rows(plan.begin(c), plan.end(c), all[c]); };
    row_for(ctx, plan, chunk);
  }
  // Chunk sums, lane by lane in chunk order, then finished as one.
  for (int64_t c = 1; c < P; ++c) {
    FwdSums& A = all[0];
    const FwdSums& o = all[c];
    for (int l = 0; l < 4; ++l) {
      A.total.a[l] += o.total.a[l];
      A.dsum.a[l] += o.dsum.a[l];
    }
    for (int64_t k = 0; k < ncols; ++k)
      for (int l = 0; l < 2; ++l) A.cols[k].a[l] += o.cols[k].a[l];
    for (int q = 0; q < 4; ++q)
      for (int l = 0; l < 2; ++l) A.col1.p[q][l] += o.col1.p[q][l];
    if (o.nb_yt.any) A.nb_yt.add(o.nb_yt.v);
    if (o.nb_lg.any) A.nb_lg.add(o.nb_lg.v);
    if (o.nb_ap.any) A.nb_ap.add(o.nb_ap.v);
    if (o.nb_phi.any) A.nb_phi.add(o.nb_phi.v);
    A.theta_bad = A.theta_bad || o.theta_bad;
  }
  if (P > 1) {
    one = all[0];
    std::copy(all[P - 1].tail, all[P - 1].tail + 4, one.tail);
  }
  const FwdSums& A = one;
  S = A.total.finish(N, A.tail);
  dsum_v = A.dsum.finish(N, sc.d + N / 4 * 4);
  col1 = A.col1;
  nb_yt = A.nb_yt;
  nb_lg = A.nb_lg;
  nb_ap = A.nb_ap;
  nb_phi = A.nb_phi;
  theta_bad = A.theta_bad;
  // Per sorted gather, sum(d * Z) per group: the chunks' groups in chunk
  // order, each a compensated sum.
  double part_valid = 0.0;
  for (int k = 0; k < 2; ++k) {
    if (!part[k]) continue;
    const int64_t G = k ? s.G2 : s.G1;
    double* out = k ? sc.part2 : sc.part1;
    double* err = scratch.alloc_zero<double>(static_cast<size_t>(G));
    std::fill(out, out + G, 0.0);
    for (int64_t c = 0; c < P; ++c) {
      const FwdSums& o = all[c];
      for (int64_t e = 0; e < o.n_entries[k]; ++e) {
        const GroupEntry& g = o.entries[k][e];
        two_sum_into(out[g.group], g.sum, err[g.group]);
        err[g.group] += g.err;
      }
    }
    for (int64_t j = 0; j < G; ++j)
      if (std::isfinite(out[j])) out[j] += err[j];
    part_valid += k ? 4.0 : 2.0;
  }
  double logp = 0.0;
  bool fallback = false;
  switch (s.family) {
    case GlmFamily::BernoulliLogit:
      fallback = !std::isfinite(S);
      logp = S;
      break;
    case GlmFamily::PoissonLog:
      fallback = !std::isfinite(dsum_v);
      if (!propto) logp -= s.outcome->lgamma_y_sum;
      logp += S;
      break;
    case GlmFamily::NormalId: {
      fallback = !std::isfinite(S);
      if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
      if (!propto || s.active(s.bits.aux)) {
        if (!s.aux_vec) {
          logp -= N * std::log(s.aux[0]);
        } else {
          double ls = 0.0;
          add_sum(ls, N, [&](int64_t n) { return std::log(s.aux[n]); });
          logp -= ls;
        }
      }
      logp -= 0.5 * S;
      if (aux_partial && !s.aux_vec) sc.auxp[0] = (S - N) * inv_sigma;
      break;
    }
    case GlmFamily::NegBinomial2Log:
      // Stan Math's order: the log factorials, the phi terms, then the
      // three sums.
      fallback = theta_bad;
      if (!propto) logp -= s.outcome->lgamma_y_sum;
      if (inc_phi) {
        if (s.aux_vec)
          logp = nb_phi.v;
        else
          logp += N * (stan::math::multiply_log(s.aux[0], s.aux[0]) - lg_phi);
      }
      logp -= S;
      if (inc_xab) logp += nb_yt.v;
      if (inc_phi) logp += nb_lg.v;
      if (aux_partial && !s.aux_vec) sc.auxp[0] = N + nb_ap.v;
      break;
  }
  if (fallback) logp = stan_reference(s);
  if (record) {
    for (int64_t k = 0; k < K; ++k) {
      double v = 0.0;
      if (beta_sums)
        v = K == 1 ? col1.finish(N, s.X, sc.d)
                   : col_pool[k].finish(N, s.X + k * N, sc.d);
      sc.xtd[k] = v;
    }
    *sc.dsum = dsum_v;
    *sc.valid = 1.0 + part_valid + (keep_d ? 8.0 : 0.0);
  }
  ctx.out.data[0] = logp;
}

void fused_glm_bwd(KernelCtx& ctx) {
  FusedGlmLayout fallback_L;
  const Site s = site_of(ctx, fallback_L);
  const int64_t N = s.N, K = s.K;
  const Scratch sc = scratch_of(ctx.scratch, s.roles, s.n_gathers, N, K);
  if (*sc.valid == 0.0) return;
  const double w = ctx.out_adj;
  const double* d = sc.d;
  const FusedGlmRoleRef* R = s.roles;
  // beta: w * (X^T d), as density_bwd applies a recorded partial.
  if (ctx.in_adj[1].data && s.active(s.bits.beta))
    for (int64_t k = 0; k < K; ++k) ctx.in_adj[1].data[k] += w * sc.xtd[k];
  // The adjoint of alpha is v[n] = w * d[n]; the rest is the backward of
  // the ADD, MUL and GATHER ops that built it.
  const auto v = [&](int64_t n) { return w * d[n]; };
  const bool alpha = s.active(s.bits.alpha);
  double* const x_adj =
      ctx.in_adj[0].data && s.active(s.bits.x) ? ctx.in_adj[0].data : nullptr;
  double* const aux_adj =
      s.active(s.bits.aux) && s.aux_vec ? role_adj(ctx, R[kRoleAux]) : nullptr;
  double* const y_adj = s.active(s.bits.y) ? role_adj(ctx, R[kRoleY]) : nullptr;
  // A role that the lowering marks as data gets no adjoint, even when it
  // shares a packed input with a parameter.
  const int flags = s.flags;
  const bool base_data = (flags & kFusedGlmBaseData) != 0;
  const bool z_data[2] = {(flags & kFusedGlmZ1Data) != 0,
                          (flags & kFusedGlmZ2Data) != 0};
  double* const base_adj =
      alpha && s.base_vec && !base_data ? ctx.in_adj[2].data : nullptr;
  double* const z_adj[2] = {alpha && s.n_gathers >= 1 && s.z1_vec && !z_data[0]
                                ? role_adj(ctx, R[kRoleZ1])
                                : nullptr,
                            alpha && s.n_gathers >= 2 && s.z2_vec && !z_data[1]
                                ? role_adj(ctx, R[kRoleZ2])
                                : nullptr};
  // The adjoints that are one per row, for rows [lo, hi). Rows are
  // disjoint, so chunks of them give the same bits in any order.
  const auto rows = [&](int64_t lo, int64_t hi) {
    // X: the outer product of d and beta.
    if (x_adj)
      for (int64_t k = 0; k < K; ++k) {
        double* col = x_adj + k * N;
        const double bk = s.beta[k];
        for (int64_t n = lo; n < hi; ++n) col[n] += w * (bk * d[n]);
      }
    if (aux_adj)
      for (int64_t n = lo; n < hi; ++n) aux_adj[n] += w * sc.auxp[n];
    if (y_adj)
      for (int64_t n = lo; n < hi; ++n) y_adj[n] += w * -d[n];
    if (base_adj)
      for (int64_t n = lo; n < hi; ++n) base_adj[n] += v(n);
    for (int k = 0; k < 2; ++k) {
      if (!z_adj[k]) continue;
      const double* r = k ? s.r2 : s.r1;
      const int* J = k ? s.J2 : s.J1;
      for (int64_t n = lo; n < hi; ++n) z_adj[k][n] += v(n) * r[J[n]];
    }
  };
  const int valid_bits = static_cast<int>(*sc.valid);
  // The forward keeps d only when an adjoint of a row needs it
  // (kFusedGlm*Data).
  const bool have_d = (valid_bits & 8) != 0;
  const auto need_d = [&](bool needed) {
    if (needed && !have_d)
      throw std::logic_error("fused GLM: an adjoint of a data role");
  };
  need_d(x_adj || y_adj || base_adj || z_adj[0] || z_adj[1]);
  if (x_adj || aux_adj || y_adj || base_adj || z_adj[0] || z_adj[1]) {
    const RowPlan plan = plan_of(s);
    if (plan.chunks == 1) {
      rows(0, N);
    } else {
      auto chunk = [&](int64_t c) { rows(plan.begin(c), plan.end(c)); };
      row_for(ctx, plan, chunk);
    }
  }
  if (double* adj = role_adj(ctx, R[kRoleAux]))
    if (s.active(s.bits.aux) && !s.aux_vec) adj[0] += w * sc.auxp[0];
  if (!alpha) return;
  // A scalar alpha gets Stan Math's w * sum(d). So does a scalar inside a
  // vector alpha (base or a): the broadcasting ADD's backward that it
  // replaces would add the w * d[n] by add_sum, which differs by a few ULP
  // and costs a pass over N per gradient (3 us of 57 at N = 10^4).
  const auto scalar_bwd = [&](double* adj) { adj[0] += w * *sc.dsum; };
  if (double* adj = ctx.in_adj[2].data)
    if (!s.base_vec && !base_data) scalar_bwd(adj);
  if (double* adj = role_adj(ctx, R[kRoleA])) scalar_bwd(adj);
  const auto gather_bwd = [&](int gather_idx, const FusedGlmRoleRef& rr,
                              const FusedGlmRoleRef& zr, const double* r,
                              const double* Z, bool z_vec, const int* J,
                              int64_t G, const double* part, bool zdata) {
    if (double* adj = role_adj(ctx, rr); adj && part) {
      // The forward's sum(d * Z) per group.
      for (int64_t j = 0; j < G; ++j) adj[j] += w * part[j];
    } else if (double* adj = role_adj(ctx, rr)) {
      need_d(true);
      // MUL's backward, then GATHER's (elementwise.cpp gather_bwd).
      const auto g = [&](int64_t n) {
        return Z ? v(n) * Z[z_vec ? n : 0] : v(n);
      };
      if (N > kPlainSumMax * G) {
        const FusedGlmGroupIndex* gi =
            (s.outcome && !Z && std::isfinite(w) &&
             s.outcome->groups[gather_idx].offsets.size() ==
                 static_cast<size_t>(G) + 1 &&
             s.outcome->groups[gather_idx].rows.size() ==
                 static_cast<size_t>(N))
                ? &s.outcome->groups[gather_idx]
                : nullptr;
        if (gi != nullptr) {
          // Pre-grouped CSR compensated reduction: keeps 4 independent Knuth
          // TwoSum accumulators in registers with zero random stores, while
          // preserving full compensated accuracy under cancellation (for
          // example, +0.5/-0.5 around 2^-55).
          const int32_t* offsets = gi->offsets.data();
          const int32_t* row_idx = gi->rows.data();
          for (int64_t j = 0; j < G; ++j) {
            const int32_t lo = offsets[j], hi = offsets[j + 1];
            double s_lane[4] = {}, e_lane[4] = {};
            int32_t p = lo;
            while (p + 4 <= hi) {
              const double x0 = d[row_idx[p]];
              const double x1 = d[row_idx[p + 1]];
              const double x2 = d[row_idx[p + 2]];
              const double x3 = d[row_idx[p + 3]];
              two_sum_into(s_lane[0], x0, e_lane[0]);
              two_sum_into(s_lane[1], x1, e_lane[1]);
              two_sum_into(s_lane[2], x2, e_lane[2]);
              two_sum_into(s_lane[3], x3, e_lane[3]);
              p += 4;
            }
            for (int l = 0; p < hi; ++p, ++l)
              two_sum_into(s_lane[l], d[row_idx[p]], e_lane[l]);
            double total = adj[j], err = 0.0;
            bool ok = true;
            for (int l = 0; l < 4; ++l) {
              const double ws = w * s_lane[l];
              const double wp_err = std::fma(w, s_lane[l], -ws);
              const double we = w * e_lane[l] + wp_err;
              if (!std::isfinite(s_lane[l]) || !std::isfinite(e_lane[l]) ||
                  !std::isfinite(ws) || !std::isfinite(we)) {
                ok = false;
                break;
              }
              two_sum_finite_into(total, ws, err);
              err += we;
              if (!std::isfinite(total) || !std::isfinite(err)) {
                ok = false;
                break;
              }
            }
            if (ok) [[likely]] {
              const double r = total + err;
              if (std::isfinite(r)) [[likely]] {
                adj[j] = r;
                continue;
              }
            }
            // Cold replay of scaled w * d[n] seeded with existing adj[j] in
            // original ascending row order. Handles cancelling adj[j], lane
            // overflow, and small-w scaling of large d[n].
            double sv = adj[j], er = 0.0;
            for (int32_t q = lo; q < hi; ++q)
              two_sum_finite_into(sv, w * d[row_idx[q]], er);
            adj[j] = std::isfinite(sv) ? sv + er : sv;
          }
        } else {
          scatter_add(
              adj, G, N, [J](int64_t n) { return J[n]; }, g, ctx_scratch(ctx));
        }
      } else {
        int64_t n = 0;
        while (n < N) {
          const int group = J[n];
          double sum = g(n);
          int64_t j = n + 1;
          while (j < N && J[j] == group) sum += g(j++);
          adj[group] += sum;
          n = j;
        }
      }
    }
    // A vector Z's adjoint is one per row (above).
    if (double* adj = role_adj(ctx, zr); adj && !z_vec && !zdata) {
      need_d(true);
      add_sum(adj[0], N, [&](int64_t n) { return v(n) * r[J[n]]; });
    }
  };
  if (s.n_gathers >= 1)
    gather_bwd(0, R[kRoleR1], R[kRoleZ1], s.r1, s.Z1, s.z1_vec, s.J1, s.G1,
               valid_bits & 2 ? sc.part1 : nullptr, z_data[0]);
  if (s.n_gathers >= 2)
    gather_bwd(1, R[kRoleR2], R[kRoleZ2], s.r2, s.Z2, s.z2_vec, s.J2, s.G2,
               valid_bits & 4 ? sc.part2 : nullptr, z_data[1]);
}

int64_t fused_glm_scratch(const KernelShape& shape) {
  const FusedGlmLayout L = fused_glm_layout(shape.idata, shape.n_idata);
  const GlmLayout glm = glm_layout(L.glm_idata, L.n_glm_idata);
  return glm.rows + glm.cols + 1 + aux_len(L) + 1 + group_len(L, kRoleR1) +
         group_len(L, kRoleR2);
}

}  // namespace

void register_fused_glm_gather_kernel() {
  Kernel k{fused_glm_fwd, fused_glm_bwd, fused_glm_scratch};
  k.row_cost = fused_glm_row_cost;
  k.derivative_mechanism = "recorded_partials";
  register_kernel(OP_FUSED_GLM_GATHER, k);
}

}  // namespace stanli
