// OP_BERNOULLI_LOGIT_GLM_FUSED: bernoulli_logit_glm_lpmf(y | X, alpha, beta)
// with data X, and with alpha optionally built in the same op as
//   alpha[n] = (base[n] + a) + r[J[n]] * Z[n]
// (base and Z a vector or a scalar, a a scalar, r a vector indexed by the
// 0-based group J). fuse_bernoulli_glm (bernoulli_glm_fusion.cpp) emits it
// in place of an OP_BERNOULLI_LOGIT_GLM_LPMF and the ADD, MUL and GATHER ops
// that built its alpha, after proving that nothing else reads their outputs.
//
// The op computes what those ops and Stan Math's bernoulli_logit_glm_lpmf
// compute, in one pass over the rows in blocks that stay in L1:
//   eta = X * beta, ytheta = sign * (eta + alpha), lp = sum of the terms of
//   bernoulli_glm_math.hpp,
// keeping d lp / d eta in scratch for the reverse pass, with X^T d and
// sum(d), which the forward adds up block by block while d is in L1. The
// reverse pass scales those by the output's adjoint for beta and for a
// broadcast scalar, and routes d to a vector base, r and Z as the ADD, MUL
// and GATHER backwards it replaces do (the same scatter for r).
//
// Inputs: X, base, beta, then a when kBernGlmHasIntercept, then r and,
// unless kBernGlmUnitScale, Z when kBernGlmHasGather. idata: J (rows entries
// when kBernGlmHasGather, else none), then the GLM layout of the original op,
// then {n_gather, flags}.
#include <stanli/bernoulli_glm_fusion.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include "bernoulli_glm_math.hpp"

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace stanli {

namespace {

constexpr const char* kFunction = "bernoulli_logit_glm_lpmf";
// Rows per block: the block's eta, sign and lp arrays take 6 KiB.
constexpr int64_t kBlock = 256;

struct FusedLayout {
  GlmLayout glm;
  const int* group = nullptr;  // J, 0-based; null without a gather
  bool intercept = false;
  bool gather = false;
  bool unit_scale = false;
};

FusedLayout fused_layout(const KernelCtx& ctx) {
  if (ctx.n_idata < 2) density_layout_error("fused GLM op has no layout");
  const int64_t n_gather = ctx.idata[ctx.n_idata - 2];
  const int flags = ctx.idata[ctx.n_idata - 1];
  if (n_gather < 0 || n_gather > ctx.n_idata - 2 ||
      (flags &
       ~(kBernGlmHasIntercept | kBernGlmHasGather | kBernGlmUnitScale)) != 0)
    density_layout_error("malformed fused GLM layout");
  FusedLayout f;
  f.glm = glm_layout(ctx.idata + n_gather, ctx.n_idata - 2 - n_gather);
  f.intercept = (flags & kBernGlmHasIntercept) != 0;
  f.gather = (flags & kBernGlmHasGather) != 0;
  f.unit_scale = f.gather && (flags & kBernGlmUnitScale) != 0;
  if (f.gather) {
    if (n_gather != f.glm.rows)
      density_layout_error("fused GLM gather length is not the row count");
    f.group = ctx.idata;
  }
  return f;
}

struct Inputs {
  const double* X;
  const double* base;
  bool base_vector;
  const double* beta;
  double a = 0.0;
  const double* r = nullptr;
  int64_t n_groups = 0;
  const double* Z = nullptr;
  bool z_vector = false;
  int k_r = -1, k_z = -1, k_a = -1;
};

Inputs inputs(const KernelCtx& ctx, const FusedLayout& f) {
  Inputs in{ctx.in[0].data, ctx.in[1].data, ctx.in[1].len != 1, ctx.in[2].data};
  int k = 3;
  if (f.intercept) {
    in.k_a = k;
    in.a = ctx.in[k++].data[0];
  }
  if (f.gather) {
    in.k_r = k;
    in.r = ctx.in[k].data;
    in.n_groups = ctx.in[k++].len;
    if (!f.unit_scale) {
      in.k_z = k;
      in.Z = ctx.in[k].data;
      in.z_vector = ctx.in[k].len != 1;
    }
  }
  return in;
}

// r[J[n]] * Z[n], or r[J[n]] without a Z.
[[gnu::always_inline]] inline double term_at(const Inputs& in,
                                             const FusedLayout& f, int64_t n) {
  const double rj = in.r[f.group[n]];
  if (f.unit_scale) return rj;
  return rj * (in.z_vector ? in.Z[n] : in.Z[0]);
}

// alpha[n], in the order the replaced ops add it.
[[gnu::always_inline]] inline double alpha_at(const Inputs& in,
                                              const FusedLayout& f, int64_t n) {
  double alpha = in.base_vector ? in.base[n] : in.base[0];
  if (f.intercept) alpha = alpha + in.a;
  if (f.gather) alpha = alpha + term_at(in, f, n);
  return alpha;
}

[[noreturn]] void throw_bad_outcome(const GlmLayout& glm) {
  const std::vector<int> y(glm.outcomes, glm.outcomes + glm.n_outcomes);
  stan::math::check_bounded(kFunction, "Vector of dependent variables", y, 0,
                            1);
  density_layout_error("outcome check did not throw");
}

// Stan Math checks beta, alpha and ytheta in this order when the sum is not
// finite. Rebuilding alpha and ytheta here keeps the common path free of
// them.
void check_non_finite(const KernelCtx& ctx, const FusedLayout& f,
                      const Inputs& in) {
  const int64_t N = f.glm.rows, K = f.glm.cols;
  const Eigen::Map<const Eigen::VectorXd> beta(in.beta, K);
  stan::math::check_finite(kFunction, "Weight vector", beta);
  if (!f.intercept && !f.gather && !in.base_vector) {
    stan::math::check_finite(kFunction, "Intercept", in.base[0]);
  } else {
    Eigen::VectorXd alpha(N);
    for (int64_t n = 0; n < N; ++n) alpha[n] = alpha_at(in, f, n);
    stan::math::check_finite(kFunction, "Intercept", alpha);
  }
  const Eigen::Map<const Eigen::MatrixXd> X(in.X, N, K);
  Eigen::ArrayXd ytheta = (X * beta).array();
  for (int64_t n = 0; n < N; ++n)
    ytheta[n] = (2 * f.glm.outcomes[n] - 1) * (ytheta[n] + alpha_at(in, f, n));
  stan::math::check_finite(kFunction, "Matrix of independent variables",
                           ytheta);
  (void)ctx;
}

// STANLI_FUSED_BERN_POLY_MATH=1 selects the polynomial exp and log1p
// instead of the table-driven ones, to measure the difference in one
// binary. Targets without a fused multiply-add only have the polynomials.
bool poly_math() {
  static const bool poly = [] {
    const char* v = std::getenv("STANLI_FUSED_BERN_POLY_MATH");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return poly;
}

// eta for rows [b, b + m) into yt: columns in order, x0 * b0 first and the
// others by fused multiply-adds, four columns per pass over the block.
[[gnu::always_inline]] inline void block_eta(const Inputs& in, int64_t N,
                                             int64_t K, int64_t b, int64_t m,
                                             double* yt) {
  int64_t k = 0;
  {
    const double* x0 = in.X + b;
    const double b0 = in.beta[0];
    if (K >= 4) {
      const double *x1 = x0 + N, *x2 = x1 + N, *x3 = x2 + N;
      const double b1 = in.beta[1], b2 = in.beta[2], b3 = in.beta[3];
      for (int64_t i = 0; i < m; ++i)
        yt[i] = bglm::madd(
            x3[i], b3,
            bglm::madd(x2[i], b2, bglm::madd(x1[i], b1, x0[i] * b0)));
      k = 4;
    } else {
      for (int64_t i = 0; i < m; ++i) yt[i] = x0[i] * b0;
      k = 1;
    }
  }
  for (; k + 4 <= K; k += 4) {
    const double* x0 = in.X + k * N + b;
    const double *x1 = x0 + N, *x2 = x1 + N, *x3 = x2 + N;
    const double b0 = in.beta[k], b1 = in.beta[k + 1], b2 = in.beta[k + 2],
                 b3 = in.beta[k + 3];
    for (int64_t i = 0; i < m; ++i)
      yt[i] = bglm::madd(
          x3[i], b3,
          bglm::madd(x2[i], b2,
                     bglm::madd(x1[i], b1, bglm::madd(x0[i], b0, yt[i]))));
  }
  for (; k < K; ++k) {
    const double* xk = in.X + k * N + b;
    const double bk = in.beta[k];
    for (int64_t i = 0; i < m; ++i) yt[i] = bglm::madd(xk[i], bk, yt[i]);
  }
}

// ytheta = sign * (eta + alpha) for rows [b, b + m), with alpha added in
// the order alpha_at adds it. One loop per form, so that each is free of
// branches.
[[gnu::always_inline]] inline void block_ytheta(const Inputs& in,
                                                const FusedLayout& f,
                                                const int* y, int64_t b,
                                                int64_t m, double* yt,
                                                double* sign) {
  const double* base = in.base + (in.base_vector ? b : 0);
  const int64_t bs = in.base_vector ? 1 : 0;
  const double a = in.a;
  const int* J = f.gather ? f.group + b : nullptr;
  const double* r = in.r;
  const auto finish = [&](int64_t i, double alpha) {
    sign[i] = 2.0 * y[b + i] - 1.0;
    yt[i] = sign[i] * (yt[i] + alpha);
  };
#ifdef STANLI_BGLM_NEON
  // Two rows at a time with the same operations in the same order; the
  // r[J] reads are one load per lane.
  int64_t i0 = 0;
  {
    const float64x2_t av = vdupq_n_f64(a);
    const float64x2_t zs = vdupq_n_f64(f.gather && !f.unit_scale ? in.Z[0] : 0);
    const float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
    for (; i0 + 2 <= m; i0 += 2) {
      float64x2_t alpha =
          in.base_vector ? vld1q_f64(base + i0) : vdupq_n_f64(base[0]);
      if (f.intercept) alpha = vaddq_f64(alpha, av);
      if (f.gather) {
        float64x2_t rj = vld1q_dup_f64(r + J[i0]);
        rj = vld1q_lane_f64(r + J[i0 + 1], rj, 1);
        if (!f.unit_scale)
          rj = vmulq_f64(rj, in.z_vector ? vld1q_f64(in.Z + b + i0) : zs);
        alpha = vaddq_f64(alpha, rj);
      }
      const int32x2_t yi = vld1_s32(y + b + i0);
      const float64x2_t sg =
          vsubq_f64(vmulq_f64(two, vcvtq_f64_s64(vmovl_s32(yi))), one);
      vst1q_f64(sign + i0, sg);
      vst1q_f64(yt + i0, vmulq_f64(sg, vaddq_f64(vld1q_f64(yt + i0), alpha)));
    }
  }
  for (int64_t i = i0; i < m; ++i) finish(i, alpha_at(in, f, b + i));
  return;
#endif
  if (!f.gather) {
    if (f.intercept) {
      for (int64_t i = 0; i < m; ++i) finish(i, base[i * bs] + a);
    } else {
      for (int64_t i = 0; i < m; ++i) finish(i, base[i * bs]);
    }
  } else if (f.unit_scale) {
    if (f.intercept) {
      for (int64_t i = 0; i < m; ++i) finish(i, (base[i * bs] + a) + r[J[i]]);
    } else {
      for (int64_t i = 0; i < m; ++i) finish(i, base[i * bs] + r[J[i]]);
    }
  } else {
    const double* Z = in.Z + (in.z_vector ? b : 0);
    const int64_t zs = in.z_vector ? 1 : 0;
    if (f.intercept) {
      for (int64_t i = 0; i < m; ++i)
        finish(i, (base[i * bs] + a) + r[J[i]] * Z[i * zs]);
    } else {
      for (int64_t i = 0; i < m; ++i)
        finish(i, base[i * bs] + r[J[i]] * Z[i * zs]);
    }
  }
}

// Sums of one block, in one pass over rows: four accumulators per sum,
// each taking every fourth row, added pairwise at the end. Blocks are at
// most kBlock rows, so each accumulator adds at most 64 terms; the caller
// adds the block sums with compensation. With Cols > 0, also the sums of
// x_c[i] * d[i] for Cols columns.
template <int Cols>
[[gnu::always_inline]] inline void block_sums(const double* lp, const double* d,
                                              const double* const* x, int64_t m,
                                              double* out) {
#ifdef STANLI_BGLM_NEON
  // The same four accumulators per sum as the loop below, held as two
  // two-lane vectors: lanes 0, 1 take rows 4t, 4t + 1 and lanes 2, 3 rows
  // 4t + 2, 4t + 3. Clang keeps that loop scalar.
  if (m % 4 == 0) {
    float64x2_t acc[2 + Cols][2];
    for (int k = 0; k < 2 + Cols; ++k) acc[k][0] = acc[k][1] = vdupq_n_f64(0.0);
    for (int64_t i = 0; i < m; i += 4) {
      const float64x2_t d0 = vld1q_f64(d + i), d1 = vld1q_f64(d + i + 2);
      acc[0][0] = vaddq_f64(acc[0][0], vld1q_f64(lp + i));
      acc[0][1] = vaddq_f64(acc[0][1], vld1q_f64(lp + i + 2));
      acc[1][0] = vaddq_f64(acc[1][0], d0);
      acc[1][1] = vaddq_f64(acc[1][1], d1);
      for (int c = 0; c < Cols; ++c) {
        acc[2 + c][0] =
            vaddq_f64(acc[2 + c][0], vmulq_f64(vld1q_f64(x[c] + i), d0));
        acc[2 + c][1] =
            vaddq_f64(acc[2 + c][1], vmulq_f64(vld1q_f64(x[c] + i + 2), d1));
      }
    }
    for (int k = 0; k < 2 + Cols; ++k)
      out[k] = (vgetq_lane_f64(acc[k][0], 0) + vgetq_lane_f64(acc[k][0], 1)) +
               (vgetq_lane_f64(acc[k][1], 0) + vgetq_lane_f64(acc[k][1], 1));
    return;
  }
#endif
  constexpr int L = 4;
  constexpr int S = 2 + Cols;
  double acc[S][L] = {};
  int64_t i = 0;
  for (; i + L <= m; i += L) {
    for (int l = 0; l < L; ++l) {
      acc[0][l] += lp[i + l];
      acc[1][l] += d[i + l];
      for (int c = 0; c < Cols; ++c) acc[2 + c][l] += x[c][i + l] * d[i + l];
    }
  }
  for (int l = 0; i < m; ++i, ++l) {
    acc[0][l] += lp[i];
    acc[1][l] += d[i];
    for (int c = 0; c < Cols; ++c) acc[2 + c][l] += x[c][i] * d[i];
  }
  for (int k = 0; k < S; ++k)
    out[k] = (acc[k][0] + acc[k][1]) + (acc[k][2] + acc[k][3]);
}

void sum_block(int64_t cols, const double* lp, const double* d,
               const double* const* x, int64_t m, double* out) {
  switch (cols) {
    case 0:
      return block_sums<0>(lp, d, x, m, out);
    case 1:
      return block_sums<1>(lp, d, x, m, out);
    case 2:
      return block_sums<2>(lp, d, x, m, out);
    case 3:
      return block_sums<3>(lp, d, x, m, out);
    default:
      return block_sums<4>(lp, d, x, m, out);
  }
}

// Scratch: d lp / d eta (N), then the reverse pass's sums, which the
// forward forms block by block while d is in L1: X^T d (K) and sum(d).
// STANLI_FUSED_BERN_LOG_PRODUCT=1: sum lp by bglm::elements_product, one
// log per four partial products, instead of a log1p per element. Faster,
// and less accurate when the sum is tiny; see bernoulli_glm_math.hpp.
bool log_product() {
#ifdef STANLI_BGLM_NEON
  static const bool on = [] {
    const char* v = std::getenv("STANLI_FUSED_BERN_LOG_PRODUCT");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return on;
#else
  return false;
#endif
}

void bernoulli_glm_fused_fwd(KernelCtx& ctx) {
  const FusedLayout f = fused_layout(ctx);
  const GlmLayout& glm = f.glm;
  const int64_t N = glm.rows, K = glm.cols;
  const int* y = glm.outcomes;
  unsigned bad = 0;
  for (int64_t n = 0; n < N; ++n) bad |= static_cast<unsigned>(y[n]) > 1u;
  if (bad) throw_bad_outcome(glm);
  const DensityMode mode = density_mode(ctx);
  // Stan Math returns 0 before any arithmetic when propto drops every term.
  if (N == 0 || (mode.propto && (mode.active & 0x7u) == 0)) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const Inputs in = inputs(ctx, f);
  double* d = ctx.scratch;
  const bool sums = !values_only(ctx);
  const bool beta_sums = sums && mode.is_active(2);
  thread_local std::vector<CompensatedSum> dots;
  if (beta_sums) dots.assign(static_cast<size_t>(K), CompensatedSum());
  CompensatedSum dsum;
  alignas(64) double yt[kBlock];
  alignas(64) double sign[kBlock];
  alignas(64) double lp[kBlock];
  CompensatedSum total;
  const bool poly = poly_math();
  const bool product = log_product();
  for (int64_t b = 0; b < N; b += kBlock) {
    const int64_t m = std::min(kBlock, N - b);
    block_eta(in, N, K, b, m, yt);
    block_ytheta(in, f, y, b, m, yt, sign);
    double* db = d + b;
    double block_lp = 0.0;
#ifdef STANLI_BGLM_NEON
    if (product) {
      // lp holds zeros, so the sums below add only block_lp and the
      // outside elements.
      std::fill_n(lp, m, 0.0);
      if (bglm::elements_product(yt, sign, db, m, block_lp) != 0)
        for (int64_t i = 0; i < m; ++i)
          if (!(std::fabs(yt[i]) <= bglm::kCutoff))
            bglm::stan_element(yt[i], sign[i], lp[i], db[i]);
    } else
#endif
    {
      const int64_t outside = poly ? bglm::elements<false>(yt, sign, lp, db, m)
                                   : bglm::elements<true>(yt, sign, lp, db, m);
      if (outside != 0) {
        for (int64_t i = 0; i < m; ++i)
          if (!(std::fabs(yt[i]) <= bglm::kCutoff))
            bglm::stan_element(yt[i], sign[i], lp[i], db[i]);
      }
    }
    // lp and d, with the first up to four columns of X^T d; then the other
    // columns four at a time.
    double part[6];
    const double* x[4];
    const int64_t first = beta_sums ? std::min<int64_t>(K, 4) : 0;
    for (int64_t c = 0; c < first; ++c) x[c] = in.X + c * N + b;
    sum_block(first, lp, db, x, m, part);
    total.add(part[0] + block_lp);
    if (!sums) continue;
    dsum.add(part[1]);
    for (int64_t c = 0; c < first; ++c) dots[(size_t)c].add(part[2 + c]);
    for (int64_t k = first; beta_sums && k < K; k += 4) {
      const int64_t cols = std::min<int64_t>(K - k, 4);
      for (int64_t c = 0; c < cols; ++c) x[c] = in.X + (k + c) * N + b;
      sum_block(cols, lp, db, x, m, part);
      for (int64_t c = 0; c < cols; ++c) dots[(size_t)(k + c)].add(part[2 + c]);
    }
  }
  const double sum = total.result();
  if (!std::isfinite(sum)) check_non_finite(ctx, f, in);
  if (sums) {
    for (int64_t k = 0; k < K; ++k)
      d[N + k] = beta_sums ? dots[(size_t)k].result() : 0.0;
    d[N + K] = dsum.result();
  }
  ctx.out.data[0] = sum;
}

void bernoulli_glm_fused_bwd(KernelCtx& ctx) {
  const FusedLayout f = fused_layout(ctx);
  const int64_t N = f.glm.rows, K = f.glm.cols;
  const DensityMode mode = density_mode(ctx);
  if (N == 0 || (mode.propto && (mode.active & 0x7u) == 0)) return;
  const Inputs in = inputs(ctx, f);
  const double w = ctx.out_adj;
  const double* d = ctx.scratch;
  // beta: w * (X^T d), as density_bwd applies a recorded partial.
  if (ctx.in_adj[2].data)
    for (int64_t k = 0; k < K; ++k) ctx.in_adj[2].data[k] += w * d[N + k];
  // A broadcast scalar's adjoint: w * sum(d).
  const double scalar_adj = w * d[N + K];
  // The adjoint of alpha is v[n] = w * d[n]; the rest is the backward of
  // the ADD, MUL and GATHER ops that built alpha.
  const auto v = [&](int64_t n) { return w * d[n]; };
  if (double* adj = ctx.in_adj[1].data) {
    if (in.base_vector) {
      for (int64_t n = 0; n < N; ++n) adj[n] += v(n);
    } else {
      adj[0] += scalar_adj;
    }
  }
  if (f.intercept && ctx.in_adj[in.k_a].data)
    ctx.in_adj[in.k_a].data[0] += scalar_adj;
  if (!f.gather) return;
  const int* J = f.group;
  if (double* adj = ctx.in_adj[in.k_r].data) {
    // MUL's backward, then GATHER's (elementwise.cpp gather_bwd).
    const auto g = [&](int64_t n) {
      if (f.unit_scale) return v(n);
      return v(n) * (in.z_vector ? in.Z[n] : in.Z[0]);
    };
    if (N > kPlainSumMax * in.n_groups) {
      scatter_add(adj, in.n_groups, N, [J](int64_t n) { return J[n]; }, g);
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
  if (in.k_z < 0) return;
  if (double* adj = ctx.in_adj[in.k_z].data) {
    if (in.z_vector) {
      for (int64_t n = 0; n < N; ++n) adj[n] += v(n) * in.r[J[n]];
    } else {
      add_sum(adj[0], N, [&](int64_t n) { return v(n) * in.r[J[n]]; });
    }
  }
}

int64_t bernoulli_glm_fused_scratch(const Op& op, const Slot*) {
  if (op.n_idata < 2) return 0;
  const int64_t n_gather = op.idata[op.n_idata - 2];
  const GlmLayout glm =
      glm_layout(op.idata + n_gather, op.n_idata - 2 - n_gather);
  return glm.rows + glm.cols + 1;
}

}  // namespace

void register_bernoulli_glm_fused_kernel() {
  Kernel k{bernoulli_glm_fused_fwd, bernoulli_glm_fused_bwd,
           bernoulli_glm_fused_scratch};
  k.derivative_mechanism = "recorded_partials";
  register_kernel(OP_BERNOULLI_LOGIT_GLM_FUSED, k);
}

}  // namespace stanli
