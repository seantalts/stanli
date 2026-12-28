// Native elementwise / structural ops with hand-written vjps.
#include <stanli/eigen_instances.hpp>  // first: see the header

#include <stanli/dense_blas.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/scaled_product.hpp>
#include <stanli/sparse_data_product.hpp>

#include <stan/math/prim/fun/Eigen.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace stanli {
namespace {

// OP_MATVEC: out = X * beta, X data laid out COLUMN-major (Stan/Eigen
// convention), idata = {rows, cols}. X as a parameter is out of scope.
void matvec_fwd(KernelCtx& ctx) {
  // A data X that pass_sparse_data_products compressed.
  if (ctx.udata != nullptr && sparse_matvec_forward(ctx)) return;
  const int64_t rows = ctx.idata[0];
  const int64_t cols = ctx.idata[1];
  if (dense_blas::use_gemv(rows, cols) &&
      dense_blas::gemv(false, rows, cols, 1.0, ctx.in[0].data, rows,
                       ctx.in[1].data, 0.0, ctx.out.data)) {
    return;
  }
  if (rows >= 1 && rows <= 128 && cols >= 1 && cols < 128 &&
      !dense_blas::use_gemv(rows, cols) &&
      !dense_blas::buffers_overlap(ctx.out.data, rows, ctx.in[0].data,
                                   rows * cols) &&
      !dense_blas::buffers_overlap(ctx.out.data, rows, ctx.in[1].data, cols) &&
      dense_blas::small_gemv_fwd(rows, cols, ctx.in[0].data, ctx.in[1].data,
                                 ctx.out.data)) {
    return;
  }
  Eigen::Map<const Eigen::MatrixXd> Xm(ctx.in[0].data, rows, cols);
  Eigen::Map<const Eigen::VectorXd> bm(ctx.in[1].data, cols);
  Eigen::Map<Eigen::VectorXd> outm(ctx.out.data, rows);
  outm.noalias() = Xm * bm;
}
void matvec_bwd(KernelCtx& ctx) {
  if (ctx.udata != nullptr && sparse_matvec_backward(ctx)) return;
  const int64_t rows = ctx.idata[0];
  const int64_t cols = ctx.idata[1];
  if (ctx.in_adj[1].data != nullptr) {
    if (dense_blas::use_gemv(rows, cols) &&
        dense_blas::gemv(true, rows, cols, 1.0, ctx.in[0].data, rows,
                         ctx.out_adj_vec.data, 1.0, ctx.in_adj[1].data)) {
      return;
    }
    if (rows >= 1 && rows <= 128 && cols >= 1 && cols < 128 &&
        !dense_blas::use_gemv(rows, cols) &&
        !dense_blas::buffers_overlap(ctx.in_adj[1].data, cols,
                                     ctx.out_adj_vec.data, rows) &&
        !dense_blas::buffers_overlap(ctx.in_adj[1].data, cols, ctx.in[0].data,
                                     rows * cols) &&
        dense_blas::small_gemv_bwd(rows, cols, ctx.in[0].data,
                                   ctx.out_adj_vec.data, ctx.in_adj[1].data)) {
      return;
    }
    Eigen::Map<const Eigen::MatrixXd> Xm(ctx.in[0].data, rows, cols);
    Eigen::Map<const Eigen::VectorXd> doutm(ctx.out_adj_vec.data, rows);
    Eigen::Map<Eigen::VectorXd> adjm(ctx.in_adj[1].data, cols);
    adjm.noalias() += Xm.transpose() * doutm;
  }
}

// OP_SUM_VEC: scalar out = sum(x), grouped by the variant (SumGrouping);
// 0 for an empty runtime range.
void sum_vec_fwd(KernelCtx& ctx) {
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  ctx.out.data[0] =
      sum_grouped(ctx.in[0].data + r.begin, r.len, (SumGrouping)ctx.variant);
}
void sum_vec_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  for (int64_t i = r.begin; i < r.begin + r.len; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj;
}

// OP_SEGMENT_SUM: out[r] = sum of in[idata[r] .. idata[r+1]), ascending from
// zero, so an empty segment is 0.0. idata holds out.len + 1 offsets.
void segment_sum_fwd(KernelCtx& ctx) {
  for (int64_t r = 0; r < ctx.out.len; ++r) {
    double acc = 0;
    for (int64_t k = ctx.idata[r]; k < ctx.idata[r + 1]; ++k)
      acc += ctx.in[0].data[k];
    ctx.out.data[r] = acc;
  }
}
void segment_sum_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  for (int64_t r = 0; r < ctx.out.len; ++r)
    for (int64_t k = ctx.idata[r]; k < ctx.idata[r + 1]; ++k)
      ctx.in_adj[0].data[k] += dout[r];
}

// OP_SLIDING_SUM: out[t] = sum(x[start0 + t .. start0 + t + W - 1]) for
// t = 0..trip-1. idata = {start0, W, trip}.
// Low 4 bits of variant carry SumGrouping.
void sliding_sum_fwd(KernelCtx& ctx) {
  const int64_t start0 = ctx.idata[0];
  const int64_t W = ctx.idata[1];
  const int64_t trip = ctx.idata[2];
  const double* x = ctx.in[0].data + start0;
  double* out = ctx.out.data;
  const SumGrouping grouping = (SumGrouping)(ctx.variant & 0x0Fu);
  if (grouping == SumGrouping::InOrder && W <= kPlainSumMax) {
    for (int64_t t = 0; t < trip; ++t) {
      const double* p = x + t;
      double acc = 0.0;
      for (int64_t j = 0; j < W; ++j) acc += p[j];
      out[t] = acc;
    }
    return;
  }
  for (int64_t t = 0; t < trip; ++t) out[t] = sum_grouped(x + t, W, grouping);
}

void sliding_sum_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t start0 = ctx.idata[0];
  const int64_t W = ctx.idata[1];
  const int64_t trip = ctx.idata[2];
  const double* dout =
      ctx.out_adj_vec.data != nullptr ? ctx.out_adj_vec.data : &ctx.out_adj;
  double* dx = ctx.in_adj[0].data + start0;
  const int64_t span = trip + W - 1;
  // Exact descending-trip accumulation order matching the rolled backward loop.
  for (int64_t k = 0; k < span; ++k) {
    const int64_t t_lo = k >= W ? k - W + 1 : 0;
    const int64_t t_hi = k < trip ? k : trip - 1;
    double s = dx[k];
    for (int64_t t = t_hi; t >= t_lo; --t) s += dout[t];
    dx[k] = s;
  }
}

// Bounds [2^-K, 2^K] with K = min(64, 900 / n) encoded as IEEE-754 bit ranges:
// |x| in [2^-K, 2^K] iff (abs_bits(x) - lo_bits) <= (hi_bits - lo_bits).
// Rejects 0, subnormals, inf, and NaN in a single unsigned compare.
inline uint64_t prod_abs_bits(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u & 0x7fffffffffffffffULL;
}

inline void prod_safe_bit_range(int64_t n, uint64_t& lo_bits, uint64_t& range) {
  const uint64_t k = n <= 14 ? uint64_t{64} : static_cast<uint64_t>(900 / n);
  lo_bits = (uint64_t{1023} - k) << 52;
  range = (2 * k) << 52;
}

[[gnu::cold, gnu::noinline]] double prod_vec_fwd_fallback(const double* x,
                                                          int64_t n) {
  return scaled_product(x, n);
}

// OP_PROD_VEC: the product of a vector, row vector or real array, in
// ascending order and rescaled where a partial product would overflow or
// underflow (scaled_product); 1 for an empty runtime range.
void prod_vec_fwd(KernelCtx& ctx) {
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  const double* x = ctx.in[0].data + r.begin;
  const int64_t n = r.len;
  if (n <= 0) {
    ctx.out.data[0] = 1.0;
    return;
  }
  if (n == 1) {
    ctx.out.data[0] = x[0];
    return;
  }
  if (n <= 128) {
    uint64_t lo_bits = 0;
    uint64_t range = 0;
    prod_safe_bit_range(n, lo_bits, range);
    const double x0 = x[0];
    bool ok = (prod_abs_bits(x0) - lo_bits) <= range;
    double p = x0;
    for (int64_t i = 1; i < n; ++i) {
      const double xi = x[i];
      ok &= (prod_abs_bits(xi) - lo_bits) <= range;
      p *= xi;
    }
    if (ok) {
      ctx.out.data[0] = p;
      return;
    }
  }
  ctx.out.data[0] = prod_vec_fwd_fallback(x, n);
}
// The pullback of the plain left-to-right product x0 * x1 * ... * x(n-1),
// for the inputs the guarded paths below refuse: non-finite values, and
// partial products or seeds that overflow, underflow or go subnormal. It
// forms the products that a reverse pass over that chain of multiplications
// forms, in the same order: the prefix products forward, then a suffix that
// starts at the seed and takes in one factor per step. IEEE arithmetic then
// gives the same NaN, infinity and zero for any number of zeros.
void prod_vec_bwd_fallback(const double* x, int64_t n, double dout, double* adj,
                           ScratchArena* arena) {
  ScratchMark scratch(arena);
  double* prefix = scratch.alloc<double>(static_cast<size_t>(n));
  prefix[0] = x[0];
  for (int64_t i = 1; i < n; ++i) prefix[i] = prefix[i - 1] * x[i];
  double s = dout;
  for (int64_t i = n - 1; i > 0; --i) {
    adj[i] += s * prefix[i - 1];
    s *= x[i];
  }
  adj[0] += s;
}

// Kept out of prod_vec_bwd so short ranges avoid the stack buffer and canary.
[[gnu::noinline]] bool prod_vec_bwd_in_range_loop(const double* x, int64_t n,
                                                  double dout, double* adj) {
  constexpr int64_t kMax = 128;
  uint64_t lo_bits = 0;
  uint64_t range = 0;
  prod_safe_bit_range(n, lo_bits, range);
  double pre[kMax];
  double p = 1.0;
  bool ok = true;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    ok &= (prod_abs_bits(xi) - lo_bits) <= range;
    pre[i] = p;
    p *= xi;
  }
  if (!ok) return false;
  double s = dout;
  for (int64_t i = n; i-- > 0;) {
    const double xi = x[i];
    adj[i] += pre[i] * s;
    s *= xi;
  }
  return true;
}

// The products of prod_vec_bwd below without its checks, when no check can
// fail: every |x| lies in [2^-K, 2^K] with K = min(64, 900 / n) and |dout| in
// [2^-64, 2^64], so each prefix, suffix and partial is a product of at most
// n factors and stays a finite normal far from either limit. The products
// are formed in the same order as below, so the adjoints are the same bits.
// NaN fails the unsigned range check. Returns whether it added the adjoints.
bool prod_vec_bwd_in_range(const double* x, int64_t n, double dout,
                           double* adj) {
  constexpr int64_t kMax = 128;
  constexpr uint64_t kLo64 = (uint64_t{1023} - 64) << 52;
  constexpr uint64_t kRange64 = uint64_t{128} << 52;
  if (n > kMax) return false;
  if ((prod_abs_bits(dout) - kLo64) > kRange64) return false;
  if (n >= 2 && n <= 4) {
    const double x0 = x[0];
    const double x1 = x[1];
    bool ok = ((prod_abs_bits(x0) - kLo64) <= kRange64) &
              ((prod_abs_bits(x1) - kLo64) <= kRange64);
    if (n == 2) {
      if (!ok) return false;
      adj[1] += x0 * dout;
      adj[0] += dout * x1;
      return true;
    }
    const double x2 = x[2];
    ok &= (prod_abs_bits(x2) - kLo64) <= kRange64;
    if (n == 3) {
      if (!ok) return false;
      const double p2 = x0 * x1;
      adj[2] += p2 * dout;
      const double s1 = dout * x2;
      adj[1] += x0 * s1;
      adj[0] += s1 * x1;
      return true;
    }
    const double x3 = x[3];
    ok &= (prod_abs_bits(x3) - kLo64) <= kRange64;
    if (!ok) return false;
    const double p2 = x0 * x1;
    const double p3 = p2 * x2;
    adj[3] += p3 * dout;
    const double s2 = dout * x3;
    adj[2] += p2 * s2;
    const double s1 = s2 * x2;
    adj[1] += x0 * s1;
    adj[0] += s1 * x1;
    return true;
  }
  return prod_vec_bwd_in_range_loop(x, n, dout, adj);
}

[[gnu::cold, gnu::noinline]] void prod_vec_bwd_slow(const double* x, int64_t n,
                                                    double dout, double* adj,
                                                    ScratchArena* arena) {
  constexpr double kMinNormal = std::numeric_limits<double>::min();
  if (!std::isfinite(dout) || (dout != 0.0 && std::fabs(dout) < kMinNormal)) {
    prod_vec_bwd_fallback(x, n, dout, adj, arena);
    return;
  }
  if (dout == 0.0) {
    double max_prod = 1.0;
    for (int64_t i = 0; i < n; ++i) {
      const double xi = x[i];
      if (!std::isfinite(xi)) {
        prod_vec_bwd_fallback(x, n, dout, adj, arena);
        return;
      }
      const double ax = std::fabs(xi);
      if (ax > 1.0) {
        max_prod *= ax;
        if (!std::isfinite(max_prod)) {
          prod_vec_bwd_fallback(x, n, dout, adj, arena);
          return;
        }
      }
    }
    return;
  }

  ScratchMark scratch(arena);
  double* buf = scratch.alloc<double>(static_cast<size_t>(n));

  double p = 1.0;
  double post_zero_max = 1.0;
  bool prefix_zero = false;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    if (!std::isfinite(xi)) {
      prod_vec_bwd_fallback(x, n, dout, adj, arena);
      return;
    }
    buf[i] = p;
    if (xi == 0.0) {
      p = 0.0;
      prefix_zero = true;
    } else if (!prefix_zero) {
      p *= xi;
      if (!std::isfinite(p) || std::fabs(p) < kMinNormal) {
        prod_vec_bwd_fallback(x, n, dout, adj, arena);
        return;
      }
    } else {
      const double ax = std::fabs(xi);
      if (ax > 1.0) {
        post_zero_max *= ax;
        if (!std::isfinite(post_zero_max)) {
          prod_vec_bwd_fallback(x, n, dout, adj, arena);
          return;
        }
      }
    }
  }

  double s = dout;
  bool suffix_zero = false;
  for (int64_t i = n; i-- > 0;) {
    const double c = buf[i] * s;
    if (!std::isfinite(c) ||
        (buf[i] != 0.0 && !suffix_zero && std::fabs(c) < kMinNormal)) {
      prod_vec_bwd_fallback(x, n, dout, adj, arena);
      return;
    }
    buf[i] = c;
    const double xi = x[i];
    if (xi == 0.0) {
      s = 0.0;
      suffix_zero = true;
    } else if (!suffix_zero) {
      s *= xi;
      if (!std::isfinite(s) || std::fabs(s) < kMinNormal) {
        prod_vec_bwd_fallback(x, n, dout, adj, arena);
        return;
      }
    }
  }
  for (int64_t i = 0; i < n; ++i) adj[i] += buf[i];
}

void prod_vec_bwd(KernelCtx& ctx) {
  double* adj_base = ctx.in_adj[0].data;
  if (!adj_base) return;
  const CheckedRange r =
      ctx.n_in == 3
          ? checked_range(ctx.in[1].data[0], ctx.in[2].data[0], ctx.in[0].len)
          : CheckedRange{0, ctx.in[0].len};
  const int64_t n = r.len;
  if (n <= 0) return;
  double* adj = adj_base + r.begin;
  const double dout = ctx.out_adj;
  if (n == 1) {
    adj[0] += dout;
    return;
  }
  const double* x = ctx.in[0].data + r.begin;
  if (prod_vec_bwd_in_range(x, n, dout, adj)) return;
  prod_vec_bwd_slow(x, n, dout, adj, ctx_scratch(ctx));
}

// OP_GATHER:
//   variant 0/1/6: 1-input static gather: out[k] = in[0][idata[k]] (0-based;
//                  variant 1 has no adjacent duplicate indices; variant 6
//                  forces compensated scatter_add for high multiplicity).
//   variant 2:     trip-structured scalar spread: idata = {flat_idx, T, L,
//                  flags}, out.len == T * L, 0 <= flat_idx < in[0].len, where
//                  flags bit 0 = grouped (loop-local Extract) and bit 1 =
//                  pairwise (add_sum per trip for OP_ADD/OP_SUB/OP_MUL).
//   variant 3/4/5: 2-input tiled gather where in[1] is the scalar tile offset
//                  `off` into idata (variant 4 has no adjacent duplicates;
//                  variant 5 forces compensated scatter_add).
BackwardPrimalReads gather_primal_reads(uint8_t variant, uint8_t in_active,
                                        int n_in) {
  (void)in_active;
  (void)n_in;
  if (variant >= 3 && variant <= 5) return {0x2, 0};
  return {0, 0};
}
void gather_fwd(KernelCtx& ctx) {
  if (ctx.variant == 2) {
    const double v = ctx.in[0].data[ctx.idata[0]];
    std::fill_n(ctx.out.data, ctx.out.len, v);
    return;
  }
  const bool tiled = ctx.variant >= 3 && ctx.variant <= 5;
  const int* __restrict idata =
      ctx.idata + (tiled ? (int64_t)ctx.in[1].data[0] : 0);
  const double* __restrict src = ctx.in[0].data;
  double* __restrict dst = ctx.out.data;
  const int64_t n = ctx.out.len;
  for (int64_t k = 0; k < n; ++k) dst[k] = src[idata[k]];
}
// Run-structured persistent-compensation scatter for OP_GATHER using direct
// contiguous vector loads and GPR 64-bit run checks (avoids NEON->GPR umaxv
// stalls on ARM64 and scalar _mm256_set_pd packing on x86-64). Matches
// scatter_add_comp's lane grouping, finiteness guards, and replay fallback.
inline bool gather_run4_eq(const int* idata, int64_t k, uint64_t r64) noexcept {
  uint64_t w0 = 0, w1 = 0;
  std::memcpy(&w0, idata + k, sizeof(w0));
  std::memcpy(&w1, idata + k + 2, sizeof(w1));
  return ((w0 ^ r64) | (w1 ^ r64)) == 0;
}

[[gnu::always_inline]] inline void gather_accum_run4(
    int64_t& k, int64_t n, uint64_t r64, const int* __restrict idata,
    const double* __restrict out_adj, double (&c)[kScatterLanes],
    double (&e)[kScatterLanes]) noexcept {
  constexpr int L = kScatterLanes;
#if defined(__aarch64__) || defined(_M_ARM64)
  constexpr auto add = [](float64x2_t x, float64x2_t y) {
    return vaddq_f64(x, y);
  };
  constexpr auto sub = [](float64x2_t x, float64x2_t y) {
    return vsubq_f64(x, y);
  };
  float64x2_t c01 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
  float64x2_t e01 = vdupq_n_f64(0.0), e23 = vdupq_n_f64(0.0);
  do {
    two_sum_into_vec(c01, vld1q_f64(out_adj + k), e01, add, sub);
    two_sum_into_vec(c23, vld1q_f64(out_adj + k + 2), e23, add, sub);
    k += L;
  } while (k + L <= n && gather_run4_eq(idata, k, r64));
  vst1q_f64(c, c01);
  vst1q_f64(c + 2, c23);
  vst1q_f64(e, e01);
  vst1q_f64(e + 2, e23);
#elif defined(__AVX2__)
  constexpr auto add = [](__m256d x, __m256d y) { return _mm256_add_pd(x, y); };
  constexpr auto sub = [](__m256d x, __m256d y) { return _mm256_sub_pd(x, y); };
  __m256d cv = _mm256_setzero_pd(), ev = _mm256_setzero_pd();
  do {
    two_sum_into_vec(cv, _mm256_loadu_pd(out_adj + k), ev, add, sub);
    k += L;
  } while (k + L <= n && gather_run4_eq(idata, k, r64));
  _mm256_storeu_pd(c, cv);
  _mm256_storeu_pd(e, ev);
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
  constexpr auto add = [](__m128d x, __m128d y) { return _mm_add_pd(x, y); };
  constexpr auto sub = [](__m128d x, __m128d y) { return _mm_sub_pd(x, y); };
  __m128d c01 = _mm_setzero_pd(), c23 = _mm_setzero_pd();
  __m128d e01 = _mm_setzero_pd(), e23 = _mm_setzero_pd();
  do {
    two_sum_into_vec(c01, _mm_loadu_pd(out_adj + k), e01, add, sub);
    two_sum_into_vec(c23, _mm_loadu_pd(out_adj + k + 2), e23, add, sub);
    k += L;
  } while (k + L <= n && gather_run4_eq(idata, k, r64));
  _mm_storeu_pd(c, c01);
  _mm_storeu_pd(c + 2, c23);
  _mm_storeu_pd(e, e01);
  _mm_storeu_pd(e + 2, e23);
#else
  do {
    for (int l = 0; l < L; ++l) two_sum_into(c[l], out_adj[k + l], e[l]);
    k += L;
  } while (k + L <= n && gather_run4_eq(idata, k, r64));
#endif
}

void gather_scatter_comp_runs(double* __restrict slots, double* __restrict comp,
                              int64_t n, const int* __restrict idata,
                              const double* __restrict out_adj) noexcept {
  constexpr int L = kScatterLanes;
  int64_t k = 0;
  while (k < n) {
    const int run = idata[k];
    const uint64_t r64 =
        static_cast<uint32_t>(run) |
        (static_cast<uint64_t>(static_cast<uint32_t>(run)) << 32);
    if (k + L <= n && gather_run4_eq(idata, k, r64)) {
      const int64_t run_start = k;
      double c[L] = {}, e[L] = {};
      gather_accum_run4(k, n, r64, idata, out_adj, c, e);
      double sv = slots[run], ce = comp[run];
      double sv_try = sv, ce_try = ce;
      double c01 = c[0], e01 = e[0];
      two_sum_into(c01, c[1], e01);
      e01 += e[1];
      double c23 = c[2], e23 = e[2];
      two_sum_into(c23, c[3], e23);
      e23 += e[3];
      double c_tot = c01, e_tot = e01;
      two_sum_into(c_tot, c23, e_tot);
      e_tot += e23;
      bool finite_ok = std::isfinite(c_tot) && std::isfinite(e_tot);
      if (finite_ok) {
        two_sum_finite_into(sv_try, c_tot, ce_try);
        ce_try += e_tot;
        finite_ok = std::isfinite(sv_try) && std::isfinite(ce_try);
      }
      if (finite_ok) {
        while (k < n && idata[k] == run)
          two_sum_into(sv_try, out_adj[k++], ce_try);
        if (!std::isfinite(sv_try) || !std::isfinite(ce_try)) [[unlikely]]
          finite_ok = false;
      } else {
        while (k < n && idata[k] == run) ++k;
      }
      if (finite_ok) {
        sv = sv_try;
        ce = ce_try;
      } else {
        for (int64_t i = run_start; i < k; ++i)
          two_sum_finite_into(sv, out_adj[i], ce);
      }
      slots[run] = sv;
      comp[run] = ce;
    } else {
      double sv = slots[run], ce = comp[run];
      do {
        two_sum_finite_into(sv, out_adj[k++], ce);
      } while (k < n && idata[k] == run);
      slots[run] = sv;
      comp[run] = ce;
    }
  }
}

// A source element that receives many adjoints, as theta does in
// log(theta[doc[n], k]) once the loop over n becomes one vector gather, needs
// a compensated sum.
STANLI_ALIGN_FUNCTION_64 void gather_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  double* __restrict in_adj = ctx.in_adj[0].data;
  const double* __restrict out_adj = ctx.out_adj_vec.data;
  if (ctx.variant == 2) {
    const int* idata = ctx.idata;
    const int idx = idata[0];
    const int64_t T = idata[1], L = idata[2];
    const int flags = idata[3];
    const bool grouped = (flags & 1) != 0;
    const bool pairwise = (flags & 2) != 0;
    double acc = in_adj[idx];
    for (int64_t t = T - 1; t >= 0; --t) {
      const double* row = out_adj + t * L;
      if (grouped) {
        // Loop-local Extract: each trip sums its L terms into the local
        // Extract adjoint (starting from 0.0), using add_sum when pairwise is
        // set (OP_ADD/OP_SUB/OP_MUL kernels) or sequential addition otherwise,
        // then adds the trip sum into in_adj[idx] in descending trip order.
        double trip = 0.0;
        if (pairwise)
          add_sum(trip, L, row);
        else
          for (int64_t j = 0; j < L; ++j) trip += row[j];
        acc += trip;
      } else {
        // Loop-invariant scalar: each trip adds directly into in_adj[idx] in
        // descending trip order, using add_sum when pairwise is set or
        // sequential addition otherwise.
        if (pairwise)
          add_sum(acc, L, row);
        else
          for (int64_t j = 0; j < L; ++j) acc += row[j];
      }
    }
    in_adj[idx] = acc;
    return;
  }
  const bool tiled = ctx.variant >= 3 && ctx.variant <= 5;
  const int* __restrict idata =
      ctx.idata + (tiled ? (int64_t)ctx.in[1].data[0] : 0);
  const int64_t n = ctx.out.len;
  if (ctx.variant == 6 || ctx.variant == 5 ||
      (ctx.variant <= 1 && n > kPlainSumMax * ctx.in[0].len)) {
    if (ctx.scratch != nullptr) {
      if (n >= 4 && ctx.in[0].len > 0 &&
          is_scatter_run_structured(n,
                                    [idata](int64_t k) { return idata[k]; })) {
        gather_scatter_comp_runs(in_adj, ctx.scratch, n, idata, out_adj);
        return;
      }
      scatter_add_comp(
          in_adj, ctx.scratch, ctx.in[0].len, n,
          [idata](int64_t k) { return idata[k]; },
          [out_adj](int64_t k) { return out_adj[k]; }, ctx_scratch(ctx));
      return;
    }
    scatter_add(
        in_adj, ctx.in[0].len, n, [idata](int64_t k) { return idata[k]; },
        [out_adj](int64_t k) { return out_adj[k]; }, ctx_scratch(ctx));
    return;
  }
  if (ctx.variant == 1 || ctx.variant == 4) {
    for (int64_t k = 0; k < n; ++k) in_adj[idata[k]] += out_adj[k];
    return;
  }
  int64_t k = 0;
  while (k < n) {
    const int idx = idata[k];
    double sum = out_adj[k];
    int64_t j = k + 1;
    while (j < n && idata[j] == idx) sum += out_adj[j++];
    in_adj[idx] += sum;
    k = j;
  }
}

}  // namespace

// Called from Executor's constructor path; a static registrar object in a
// static library dropped by the linker.
void register_elementwise_kernels() {
  register_kernel(OP_MATVEC, Kernel{matvec_fwd, matvec_bwd, nullptr, nullptr,
                                    backward_reads_bilinear});
  register_kernel(OP_SUM_VEC, Kernel{sum_vec_fwd, sum_vec_bwd, nullptr, nullptr,
                                     backward_reads_none});
  register_kernel(OP_SEGMENT_SUM,
                  Kernel{segment_sum_fwd, segment_sum_bwd, nullptr, nullptr,
                         backward_reads_none});
  register_kernel(OP_SLIDING_SUM,
                  Kernel{sliding_sum_fwd, sliding_sum_bwd, nullptr, nullptr,
                         backward_reads_none});
  register_kernel(OP_PROD_VEC, Kernel{prod_vec_fwd, prod_vec_bwd, nullptr,
                                      nullptr, backward_reads_in0_only});
  register_kernel(OP_GATHER, Kernel{gather_fwd, gather_bwd, nullptr, nullptr,
                                    gather_primal_reads});
}

}  // namespace stanli
