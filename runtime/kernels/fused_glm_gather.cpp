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
// Math's order" below). normal_id_glm and neg_binomial_2_log_glm then give
// the unfused op's values bit for bit, apart from the adjoint of a scalar
// inside a vector alpha (fused_glm_bwd). bernoulli_logit_glm and
// poisson_log_glm keep a table-driven exp and log1p (fused_glm_math.hpp),
// each within about one ULP, and differ from Stan Math by a few ULP for
// that reason. STANLI_STRICT=1 keeps the unfused ops. When a domain check
// fails or a sum is not finite, the kernel rebuilds alpha and calls Stan
// Math's own double-typed function, so the error message and the order of
// the checks are Stan Math's.
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_fuse_glm.hpp>

#include "fused_glm_math.hpp"

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/prob/bernoulli_logit_glm_lpmf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_log_glm_lpmf.hpp>
#include <stan/math/prim/prob/normal_id_glm_lpdf.hpp>
#include <stan/math/prim/prob/poisson_log_glm_lpmf.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {

namespace {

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
  FusedGlmLayout L;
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

Site site_of(const KernelCtx& ctx) {
  Site s;
  s.L = fused_glm_layout(ctx.idata, ctx.n_idata);
  s.family = s.L.family;
  const GlmLayout glm = glm_layout(s.L.glm_idata, s.L.n_glm_idata);
  s.N = glm.rows;
  s.K = glm.cols;
  s.mode = DensityMode::of(s.L.glm_variant);
  s.bits = arg_bits(s.family);
  s.X = ctx.in[0].data;
  s.beta = ctx.in[1].data;
  s.base = ctx.in[2].data;
  s.base_vec = ctx.in[2].len != 1;
  const FusedGlmRoleRef* R = s.L.role;
  if (R[kRoleA].present()) {
    s.has_a = true;
    s.a = role_data(ctx, R[kRoleA])[0];
  }
  s.n_gathers = s.L.n_gathers;
  s.grouped = (s.L.flags & kFusedGlmGroupedTerms) != 0;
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
  if (s.family == GlmFamily::NormalId)
    s.y_real = role_data(ctx, R[kRoleY]);
  else
    s.y_int = glm.outcomes;
  s.outcome = static_cast<const FusedGlmOutcomeData*>(ctx.udata);
  return s;
}

// alpha[n], added in the order of the replaced ops. A missing Z is 1, and
// x * 1 is x exactly.
[[gnu::always_inline]] inline double alpha_at(const Site& s, int64_t n) {
  double v = s.base_vec ? s.base[n] : s.base[0];
  if (s.has_a) v = v + s.a;
  if (s.n_gathers == 0) return v;
  const double z1 = s.Z1 ? s.Z1[s.z1_vec ? n : 0] : 1.0;
  const double t1 = s.r1[s.L.J1[n]] * z1;
  if (s.n_gathers == 1) return v + t1;
  const double z2 = s.Z2 ? s.Z2[s.z2_vec ? n : 0] : 1.0;
  const double t2 = s.r2[s.L.J2[n]] * z2;
  return s.grouped ? v + (t1 + t2) : (v + t1) + t2;
}

// eta for rows [b, b + m) into eta: columns in order, x0 * b0 first and the
// others by fused multiply-adds, four columns per pass over the block.
[[gnu::always_inline]] inline void block_eta(const Site& s, int64_t b,
                                             int64_t m, double* eta) {
  const int64_t N = s.N, K = s.K;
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
  if (s.n_gathers == 1 && !s.Z1) {
    const int* J = s.L.J1 + b;
    if (s.has_a) {
      for (int64_t i = 0; i < m; ++i) al[i] = (base[i * bs] + s.a) + s.r1[J[i]];
    } else {
      for (int64_t i = 0; i < m; ++i) al[i] = base[i * bs] + s.r1[J[i]];
    }
    return;
  }
  if (s.n_gathers == 1) {
    const int* J = s.L.J1 + b;
    const double* Z = s.Z1 + (s.z1_vec ? b : 0);
    const int64_t zs = s.z1_vec ? 1 : 0;
    if (s.has_a) {
      for (int64_t i = 0; i < m; ++i)
        al[i] = (base[i * bs] + s.a) + s.r1[J[i]] * Z[i * zs];
    } else {
      for (int64_t i = 0; i < m; ++i)
        al[i] = base[i * bs] + s.r1[J[i]] * Z[i * zs];
    }
    return;
  }
  if (s.n_gathers == 2) {
    // A missing Z is a scale of 1, and r * 1.0 is r exactly.
    static const double kOne = 1.0;
    const int *J1 = s.L.J1 + b, *J2 = s.L.J2 + b;
    const double* Z1 = s.Z1 ? s.Z1 + (s.z1_vec ? b : 0) : &kOne;
    const double* Z2 = s.Z2 ? s.Z2 + (s.z2_vec ? b : 0) : &kOne;
    const int64_t z1s = s.Z1 && s.z1_vec ? 1 : 0;
    const int64_t z2s = s.Z2 && s.z2_vec ? 1 : 0;
    const auto loop = [&](auto with_a, auto grouped) {
      for (int64_t i = 0; i < m; ++i) {
        double v = base[i * bs];
        if constexpr (decltype(with_a)::value) v = v + s.a;
        const double t1 = s.r1[J1[i]] * Z1[i * z1s];
        const double t2 = s.r2[J2[i]] * Z2[i * z2s];
        if constexpr (decltype(grouped)::value)
          al[i] = v + (t1 + t2);
        else
          al[i] = (v + t1) + t2;
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (s.has_a)
      s.grouped ? loop(T{}, T{}) : loop(T{}, F{});
    else
      s.grouped ? loop(F{}, T{}) : loop(F{}, F{});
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
  for (; i + 2 <= m; i += 2) {
    const float64x2_t dv = vld1q_f64(d + i);
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), dv);
  }
  for (int c = 0; c < Cols; ++c) vst1q_f64(acc[c].a, v[c]);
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
  for (int64_t k = k0; k < k0 + cols; k += 8) {
    const double* x[8];
    const int64_t n = std::min<int64_t>(k0 + cols - k, 8);
    for (int64_t c = 0; c < n; ++c) x[c] = X + (k + c) * N + b;
    Pair2* a = acc + k;
    switch (n) {
      case 1:
        pair_columns<1>(x, d, b, m, a);
        break;
      case 2:
        pair_columns<2>(x, d, b, m, a);
        break;
      case 3:
        pair_columns<3>(x, d, b, m, a);
        break;
      case 4:
        pair_columns<4>(x, d, b, m, a);
        break;
      case 5:
        pair_columns<5>(x, d, b, m, a);
        break;
      case 6:
        pair_columns<6>(x, d, b, m, a);
        break;
      case 7:
        pair_columns<7>(x, d, b, m, a);
        break;
      default:
        pair_columns<8>(x, d, b, m, a);
        break;
    }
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
    for (int64_t i = 0; i + 8 <= end; i += 8)
      for (int q = 0; q < 4; ++q)
        for (int l = 0; l < 2; ++l)
          p[q][l] = fglm::madd(x[i + 2 * q + l], d[i + 2 * q + l], p[q][l]);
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
// bernoulli_logit_glm's elements for one block, as fglm::elements<true>,
// with the block's sums (Redux4 for lp and d, Pair2 for Cols columns of
// X^T d) added in the same loop as log1p. The chains of additions that
// Eigen's order prescribes then overlap with log1p's work instead of
// running in a pass of their own. Returns false, with no sums added, when
// an element is outside [-20, 20]: the caller then fixes those elements and
// adds the sums in separate passes.
template <int Cols>
bool bernoulli_block(const double* yt, const double* sign, double* lp,
                     double* d, int64_t m, const double* const* x, Redux4& lps,
                     Redux4& ds, Pair2* cols) {
  if (fglm::exp_pass<true>(yt, d, m) != 0) {
    int64_t i = 0;
    for (; i + 2 <= m; i += 2) {
      float64x2_t l, dv;
      fglm::lp_d_neon(vld1q_f64(yt + i), vld1q_f64(d + i), vld1q_f64(sign + i),
                      l, dv);
      vst1q_f64(lp + i, l);
      vst1q_f64(d + i, dv);
    }
    for (; i < m; ++i)
      fglm::lp_d_scalar<true>(yt[i], d[i], sign[i], lp[i], d[i]);
    return false;
  }
  float64x2_t la01 = vld1q_f64(lps.a), la23 = vld1q_f64(lps.a + 2);
  float64x2_t da01 = vld1q_f64(ds.a), da23 = vld1q_f64(ds.a + 2);
  float64x2_t v[Cols > 0 ? Cols : 1];
  for (int c = 0; c < Cols; ++c) v[c] = vld1q_f64(cols[c].a);
  const auto pair = [&](int64_t i, float64x2_t& l, float64x2_t& dv) {
    fglm::lp_d_neon(vld1q_f64(yt + i), vld1q_f64(d + i), vld1q_f64(sign + i), l,
                    dv);
    vst1q_f64(lp + i, l);
    vst1q_f64(d + i, dv);
    for (int c = 0; c < Cols; ++c)
      v[c] = vfmaq_f64(v[c], vld1q_f64(x[c] + i), dv);
  };
  int64_t i = 0;
  for (; i + 4 <= m; i += 4) {
    float64x2_t l0, d0, l1, d1;
    pair(i, l0, d0);
    pair(i + 2, l1, d1);
    la01 = vaddq_f64(la01, l0);
    la23 = vaddq_f64(la23, l1);
    da01 = vaddq_f64(da01, d0);
    da23 = vaddq_f64(da23, d1);
  }
  // A last pair goes to the columns only: Redux4 takes it from lp and d
  // when it finishes. So does a last odd row, for both.
  if (i + 2 <= m) {
    float64x2_t l, dv;
    pair(i, l, dv);
    i += 2;
  }
  for (; i < m; ++i) fglm::lp_d_scalar<true>(yt[i], d[i], sign[i], lp[i], d[i]);
  vst1q_f64(lps.a, la01);
  vst1q_f64(lps.a + 2, la23);
  vst1q_f64(ds.a, da01);
  vst1q_f64(ds.a + 2, da23);
  for (int c = 0; c < Cols; ++c) vst1q_f64(cols[c].a, v[c]);
  return true;
}

using BernoulliBlockFn = bool (*)(const double*, const double*, double*,
                                  double*, int64_t, const double* const*,
                                  Redux4&, Redux4&, Pair2*);

// The instance for Cols columns, at most four.
BernoulliBlockFn bernoulli_block_for(int64_t cols) {
  switch (cols) {
    case 0:
      return bernoulli_block<0>;
    case 1:
      return bernoulli_block<1>;
    case 2:
      return bernoulli_block<2>;
    case 3:
      return bernoulli_block<3>;
    default:
      return bernoulli_block<4>;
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
struct Scratch {
  double* d;
  double* xtd;
  double* dsum;
  double* auxp;
  double* valid;
};

int64_t aux_len(const FusedGlmLayout& L) {
  return L.role[kRoleAux].present() ? L.role[kRoleAux].len : 0;
}

Scratch scratch_of(double* p, int64_t N, int64_t K, int64_t naux) {
  return {p, p + N, p + N + K, p + N + K + 1, p + N + K + 1 + naux};
}

// The checks that Stan Math makes before any arithmetic, with the result
// when propto drops every term. Returns true when the op's value is 0.
bool early_checks(const Site& s) {
  const int64_t N = s.N;
  const bool propto = s.mode.propto;
  switch (s.family) {
    case GlmFamily::BernoulliLogit: {
      unsigned bad = 0;
      for (int64_t n = 0; n < N; ++n)
        bad |= static_cast<unsigned>(s.y_int[n]) > 1u;
      if (bad) expect_throw(s);
      return propto && !s.active(s.bits.x) && !s.active(s.bits.alpha) &&
             !s.active(s.bits.beta);
    }
    case GlmFamily::PoissonLog: {
      bool bad = false;
      for (int64_t n = 0; n < N; ++n) bad |= s.y_int[n] < 0;
      if (bad) expect_throw(s);
      return propto && !s.active(s.bits.x) && !s.active(s.bits.alpha) &&
             !s.active(s.bits.beta);
    }
    case GlmFamily::NormalId: {
      const int64_t ns = s.aux_vec ? N : 1;
      bool bad = false;
      for (int64_t n = 0; n < ns; ++n)
        bad |= !(s.aux[n] > 0.0 && std::isfinite(s.aux[n]));
      if (bad) expect_throw(s);
      return propto && !s.active(s.bits.y) && !s.active(s.bits.x) &&
             !s.active(s.bits.alpha) && !s.active(s.bits.beta) &&
             !s.active(s.bits.aux);
    }
    case GlmFamily::NegBinomial2Log: {
      // beta and alpha first, then y and phi, all before the propto return.
      bool bad = false;
      for (int64_t k = 0; k < s.K; ++k) bad |= !std::isfinite(s.beta[k]);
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

void fused_glm_fwd(KernelCtx& ctx) {
  const Site s = site_of(ctx);
  const int64_t N = s.N, K = s.K;
  const int64_t naux = aux_len(s.L);
  const Scratch sc = scratch_of(ctx.scratch, N, K, naux);
  *sc.valid = 0.0;
  if (N == 0 || early_checks(s)) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const bool record = !values_only(ctx);
  const bool propto = s.mode.propto;
  const bool beta_sums = record && s.active(s.bits.beta);
  const bool aux_partial = record && s.active(s.bits.aux);
  // The sums, in Stan Math's order (see Redux4).
  thread_local std::vector<Pair2> cols;
  Inner8 col1;
  if (beta_sums && K >= 2) cols.assign(static_cast<size_t>(K), Pair2());
  Redux4 total, dsum;
  double S = 0.0, dsum_v = 0.0;
  alignas(64) double eta[kBlock];
  alignas(64) double al[kBlock];
  alignas(64) double lp[kBlock];
  alignas(64) double sign[kBlock];

  // Family constants.
  double inv_sigma = 0.0, log_phi = 0.0;
  bool inc_phi = false, inc_xab = false;
  if (s.family == GlmFamily::NormalId && !s.aux_vec) inv_sigma = 1.0 / s.aux[0];
  // neg_binomial_2_log_glm adds three sums of its own besides sum(d):
  // sum((y + phi) * lse) in redux order (two plain arrays), and sum(y *
  // theta) and sum(lgamma(y + phi)) row by row (expressions without packet
  // access), as is the scalar phi's partial. Seq keeps that order.
  struct Seq {
    double v = 0.0;
    bool any = false;
    void add(double x) {
      v = any ? v + x : x;
      any = true;
    }
  };
  Seq nb_yt, nb_lg, nb_ap, nb_phi;
  double dg_phi = 0.0;
  // lgamma(y + phi) and digamma(y + phi) per distinct outcome, with a
  // scalar phi (FusedGlmOutcomeData).
  thread_local std::vector<double> lg_memo, dg_memo;
  const int32_t* rank = nullptr;
  if (s.family == GlmFamily::NegBinomial2Log) {
    if (!s.aux_vec) log_phi = std::log(s.aux[0]);
    inc_phi = !propto || s.active(s.bits.aux);
    inc_xab = !propto || s.active(s.bits.x) || s.active(s.bits.alpha) ||
              s.active(s.bits.beta);
    if (!s.aux_vec) {
      const double phi = s.aux[0];
      if (aux_partial) dg_phi = stan::math::digamma(phi);
      const std::vector<int>& D = s.outcome->distinct;
      if (!D.empty() && (inc_phi || aux_partial)) {
        rank = s.outcome->rank.data();
        if (inc_phi) lg_memo.resize(D.size());
        if (aux_partial) dg_memo.resize(D.size());
        for (size_t j = 0; j < D.size(); ++j) {
          const double yp = D[j] + phi;
          if (inc_phi) lg_memo[j] = stan::math::lgamma(yp);
          if (aux_partial) dg_memo[j] = stan::math::digamma(yp);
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

#ifdef STANLI_FGLM_NEON
  // bernoulli_logit_glm with K >= 2 adds its sums in the elements' loop
  // (bernoulli_block); K = 1 takes Inner8's order, which that loop lacks.
  const int64_t bern_cols = beta_sums ? std::min<int64_t>(K, 4) : 0;
  const BernoulliBlockFn bern_block =
      s.family == GlmFamily::BernoulliLogit && (!beta_sums || K >= 2)
          ? bernoulli_block_for(bern_cols)
          : nullptr;
#endif
  // The other families' sums, after their elements (block_sums): lp, d and
  // up to four columns of X^T d in one pass, the rest of the columns after.
  const int64_t sum_cols = beta_sums && K >= 2 ? std::min<int64_t>(K, 4) : 0;
  const BlockSumsFn sums_fn = block_sums_for(sum_cols);
  for (int64_t b = 0; b < N; b += kBlock) {
    const int64_t m = std::min(kBlock, N - b);
    double* d = sc.d + b;
    bool summed = false;
    block_eta(s, b, m, eta);
    block_alpha(s, b, m, al);
    switch (s.family) {
      case GlmFamily::BernoulliLogit: {
        const int* y = s.y_int + b;
        int64_t i = 0;
#ifdef STANLI_FGLM_NEON
        {
          const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
          for (; i + 2 <= m; i += 2) {
            const float64x2_t sg = vsubq_f64(
                vmulq_f64(two, vcvtq_f64_s64(vmovl_s32(vld1_s32(y + i)))), one);
            vst1q_f64(sign + i, sg);
            vst1q_f64(eta + i, vmulq_f64(sg, vaddq_f64(vld1q_f64(eta + i),
                                                       vld1q_f64(al + i))));
          }
        }
#endif
        for (; i < m; ++i) {
          sign[i] = 2.0 * y[i] - 1.0;
          eta[i] = sign[i] * (eta[i] + al[i]);
        }
#ifdef STANLI_FGLM_NEON
        if (bern_block) {
          const double* x[4];
          for (int64_t c = 0; c < bern_cols; ++c) x[c] = s.X + c * N + b;
          if (bern_block(eta, sign, lp, d, m, x, total, dsum, cols.data())) {
            summed = true;
            if (bern_cols < K && beta_sums)
              pair_columns_block(s.X, N, bern_cols, K - bern_cols, d, b, m,
                                 cols.data());
            break;
          }
        } else
#endif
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
          for (int64_t i = 0; i < m; ++i) {
            const double ys = ((y[i] - eta[i]) - al[i]) * inv_sigma;
            lp[i] = ys * ys;
            d[i] = inv_sigma * ys;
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
        // exp(theta) as Stan Math forms it: Eigen's vectorized exp of a
        // plain array. Blocks start at even rows and the arrays are
        // aligned, so the packets are the same.
        alignas(64) double te[kBlock];
        if (record)
          Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(te, m) =
              Eigen::Map<const Eigen::ArrayXd, Eigen::Aligned16>(theta, m)
                  .exp();
        // A vector phi's log, the same way (Stan Math's log of an array).
        alignas(64) double lphv[kBlock];
        if (s.aux_vec)
          Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(lphv, m) =
              Eigen::Map<const Eigen::ArrayXd>(s.aux + b, m).log();
        for (int64_t i = 0; i < m; ++i) {
          const double phi = s.aux_vec ? s.aux[b + i] : s.aux[0];
          const double lph = s.aux_vec ? lphv[i] : log_phi;
          const double th = theta[i];
          const double lse = th > lph ? th + stan::math::log1p_exp(lph - th)
                                      : lph + stan::math::log1p_exp(th - lph);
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
          const double e = te[i];
          d[i] = yd - e * yp / (e + phi);
          if (aux_partial) {
            const double dg_yp =
                rank ? dg_memo[(size_t)rank[b + i]] : stan::math::digamma(yp);
            if (s.aux_vec) {
              sc.auxp[b + i] = 1 - yp / (e + phi) + lph - lse + dg_yp -
                               stan::math::digamma(phi);
            } else {
              nb_ap.add(-yp / (e + phi) + lph - lse + dg_yp - dg_phi);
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
      sums_fn(lp, d, x, m, total, dsum, cols.data());
      if (beta_sums && K == 1) col1.add(s.X + b, d, b, m, N);
      if (beta_sums && K > sum_cols && K >= 2)
        pair_columns_block(s.X, N, sum_cols, K - sum_cols, d, b, m,
                           cols.data());
    }
    if (b + m == N) {
      S = total.finish(N, lp + mq);
      dsum_v = dsum.finish(N, d + mq);
    }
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
          logp += N * (stan::math::multiply_log(s.aux[0], s.aux[0]) -
                       stan::math::lgamma(s.aux[0]));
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
                   : cols[(size_t)k].finish(N, s.X + k * N, sc.d);
      sc.xtd[k] = v;
    }
    *sc.dsum = dsum_v;
    *sc.valid = 1.0;
  }
  ctx.out.data[0] = logp;
}

void fused_glm_bwd(KernelCtx& ctx) {
  const Site s = site_of(ctx);
  const int64_t N = s.N, K = s.K;
  const Scratch sc = scratch_of(ctx.scratch, N, K, aux_len(s.L));
  if (*sc.valid == 0.0) return;
  const double w = ctx.out_adj;
  const double* d = sc.d;
  const FusedGlmRoleRef* R = s.L.role;
  // beta: w * (X^T d), as density_bwd applies a recorded partial.
  if (ctx.in_adj[1].data && s.active(s.bits.beta))
    for (int64_t k = 0; k < K; ++k) ctx.in_adj[1].data[k] += w * sc.xtd[k];
  // X: the outer product of d and beta.
  if (ctx.in_adj[0].data && s.active(s.bits.x))
    for (int64_t k = 0; k < K; ++k) {
      double* col = ctx.in_adj[0].data + k * N;
      const double bk = s.beta[k];
      for (int64_t n = 0; n < N; ++n) col[n] += w * (bk * d[n]);
    }
  if (double* adj = role_adj(ctx, R[kRoleAux])) {
    if (s.active(s.bits.aux)) {
      if (s.aux_vec)
        for (int64_t n = 0; n < N; ++n) adj[n] += w * sc.auxp[n];
      else
        adj[0] += w * sc.auxp[0];
    }
  }
  if (double* adj = role_adj(ctx, R[kRoleY]))
    if (s.active(s.bits.y))
      for (int64_t n = 0; n < N; ++n) adj[n] += w * -d[n];
  if (!s.active(s.bits.alpha)) return;
  // The adjoint of alpha is v[n] = w * d[n]; the rest is the backward of
  // the ADD, MUL and GATHER ops that built it.
  const auto v = [&](int64_t n) { return w * d[n]; };
  // A scalar alpha gets Stan Math's w * sum(d). So does a scalar inside a
  // vector alpha (base or a): the broadcasting ADD's backward that it
  // replaces would add the w * d[n] by add_sum, which differs by a few ULP
  // and costs a pass over N per gradient (3 us of 57 at N = 10^4).
  const auto scalar_bwd = [&](double* adj) { adj[0] += w * *sc.dsum; };
  if (double* adj = ctx.in_adj[2].data) {
    if (s.base_vec) {
      for (int64_t n = 0; n < N; ++n) adj[n] += v(n);
    } else {
      scalar_bwd(adj);
    }
  }
  if (double* adj = role_adj(ctx, R[kRoleA])) scalar_bwd(adj);
  const auto gather_bwd =
      [&](const FusedGlmRoleRef& rr, const FusedGlmRoleRef& zr, const double* r,
          const double* Z, bool z_vec, const int* J, int64_t G) {
        if (double* adj = role_adj(ctx, rr)) {
          // MUL's backward, then GATHER's (elementwise.cpp gather_bwd).
          const auto g = [&](int64_t n) {
            return Z ? v(n) * Z[z_vec ? n : 0] : v(n);
          };
          if (N > kPlainSumMax * G) {
            scatter_add(adj, G, N, [J](int64_t n) { return J[n]; }, g);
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
        if (double* adj = role_adj(ctx, zr)) {
          if (z_vec) {
            for (int64_t n = 0; n < N; ++n) adj[n] += v(n) * r[J[n]];
          } else {
            add_sum(adj[0], N, [&](int64_t n) { return v(n) * r[J[n]]; });
          }
        }
      };
  if (s.n_gathers >= 1)
    gather_bwd(R[kRoleR1], R[kRoleZ1], s.r1, s.Z1, s.z1_vec, s.L.J1, s.G1);
  if (s.n_gathers >= 2)
    gather_bwd(R[kRoleR2], R[kRoleZ2], s.r2, s.Z2, s.z2_vec, s.L.J2, s.G2);
}

int64_t fused_glm_scratch(const Op& op, const Slot*) {
  const FusedGlmLayout L = fused_glm_layout(op.idata, op.n_idata);
  const GlmLayout glm = glm_layout(L.glm_idata, L.n_glm_idata);
  return glm.rows + glm.cols + 1 + aux_len(L) + 1;
}

}  // namespace

void register_fused_glm_gather_kernel() {
  Kernel k{fused_glm_fwd, fused_glm_bwd, fused_glm_scratch};
  k.derivative_mechanism = "recorded_partials";
  register_kernel(OP_FUSED_GLM_GATHER, k);
}

}  // namespace stanli
