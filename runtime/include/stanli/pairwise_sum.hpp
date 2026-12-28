// Long sums that stay accurate to a few ULP.
//
// When a pass merges a loop of scalar calls into one vector call, one kernel
// adds thousands of terms into one value. A plain running sum then loses up
// to about n/2 ULP, and is often less accurate than CmdStan, which adds the
// same terms one call at a time. A pairwise sum splits the range in halves,
// so its error grows with log2(n) instead of n.
//
// Up to kPairwiseBlock terms are added one at a time, in the order that the
// kernel always used. That keeps short sums bit for bit equal to the scalar
// operations and Stan Math calls that they replace.
#ifndef STANLI_PAIRWISE_SUM_HPP
#define STANLI_PAIRWISE_SUM_HPP

#include <stanli/block_math_prim.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__SSE2__) || defined(__x86_64__) || \
    defined(_M_X64)
#include <immintrin.h>
#endif

namespace stanli {

inline constexpr int64_t kPairwiseBlock = 8;

// An autodiff sum() or mean() of up to kPlainSumMax terms adds in order,
// as Stan Math does; a longer one is compensated (compensated_sum). A
// compensated sum costs about seven operations per term, so the cutoff gives
// up its accuracy on sums of up to 32 terms for speed. Measured on arm64,
// 181 independent sums of 32 terms take 4.4 ns each plain and 10.1 ns
// compensated, and a model that adds 181 sums of 11 terms had a 1.14x
// slower gradient with the cutoff at 8. A sum without autodiff is
// compensated at any length (SumGrouping::Compensated).
inline constexpr int64_t kPlainSumMax = 32;

// The sum that pairwise_sum forms when log2(Blocks) halvings, and no fewer,
// split every part of the range down to kPairwiseBlock terms or fewer. Each
// of the Blocks blocks then has m or m + 1 terms. The blocks are added side
// by side rather than one after another, so that the processor can overlap
// their additions, and no call separates them.
template <int Blocks, typename Term>
[[gnu::always_inline]] inline double pairwise_blocks(int64_t begin, int64_t end,
                                                     const Term& term) {
  int64_t start[Blocks + 1];
  start[0] = begin;
  start[Blocks] = end;
  for (int step = Blocks; step > 1; step /= 2) {
    for (int j = 0; j < Blocks; j += step)
      start[j + step / 2] = start[j] + (start[j + step] - start[j]) / 2;
  }
  const int64_t m = (end - begin) / Blocks;
  double sum[Blocks] = {};
  for (int64_t t = 0; t < m; ++t) {
    for (int j = 0; j < Blocks; ++j) sum[j] += term(start[j] + t);
  }
  for (int j = 0; j < Blocks; ++j)
    if (start[j] + m < start[j + 1]) sum[j] += term(start[j] + m);
  for (int width = Blocks; width > 1; width /= 2) {
    for (int j = 0; j < width / 2; ++j) sum[j] = sum[2 * j] + sum[2 * j + 1];
  }
  return sum[0];
}

// term(begin) + ... + term(end - 1): blocks of up to kPairwiseBlock terms in
// order, and the blocks pairwise.
template <typename Term>
double pairwise_sum(int64_t begin, int64_t end, const Term& term) {
  const int64_t n = end - begin;
  if (n <= kPairwiseBlock) {
    double sum = 0.0;
    for (int64_t i = begin; i < end; ++i) sum += term(i);
    return sum;
  }
  // The halving reaches its blocks at one level for every n up to
  // 8 * kPairwiseBlock except 17 and 33 to 35, which the recursion handles.
  if (n <= 2 * kPairwiseBlock) return pairwise_blocks<2>(begin, end, term);
  if (n <= 4 * kPairwiseBlock && n / 2 > kPairwiseBlock)
    return pairwise_blocks<4>(begin, end, term);
  if (n <= 8 * kPairwiseBlock && n / 4 > kPairwiseBlock)
    return pairwise_blocks<8>(begin, end, term);
  const int64_t mid = begin + n / 2;
  return pairwise_sum(begin, mid, term) + pairwise_sum(mid, end, term);
}

// Out-of-line contiguous-array and dot-product specializations (defined in
// block_math.cpp) so plain array and dot callers share one unrolled copy.
double pairwise_sum(const double* x, int64_t n);
double pairwise_dot(const double* a, const double* b, int64_t n);
double pairwise_neg_sum(const double* x, int64_t n);
double pairwise_masked_rev_dot(const double* a, const double* b,
                               const double* mask, int64_t n);
double pairwise_sum_fn(int64_t begin, int64_t end,
                       double (*fn)(const void*, int64_t), const void* ctx);

// Non-templated callback wrapper preserving exact pairwise_sum halving order
// without duplicating 29 inlined copies of cold/branchy lambdas per caller.
template <typename Term>
inline double pairwise_sum_cb(int64_t begin, int64_t end, const Term& term) {
  return pairwise_sum_fn(
      begin, end,
      [](const void* ctx, int64_t i) -> double {
        return (*static_cast<const Term*>(ctx))(i);
      },
      &term);
}

// Reuse canonical Knuth TwoSum primitives from block_math_prim.hpp.
using block_math::two_sum_error;
using block_math::two_sum_error_safe;
using block_math::two_sum_finite_into;
using block_math::two_sum_into;

// The total of four lanes of a compensated sum and their errors, added
// pairwise; an infinite or NaN total comes back without its correction.
inline double combine_lanes(double (&sum)[4], double (&error)[4]) {
  for (int width = 4; width > 1; width /= 2) {
    for (int j = 0; j < width / 2; ++j) {
      const double s = sum[2 * j] + sum[2 * j + 1];
      const double e = std::isfinite(s)
                           ? two_sum_error_safe(sum[2 * j], sum[2 * j + 1], s)
                           : 0.0;
      sum[j] = s;
      error[j] = error[2 * j] + error[2 * j + 1] + e;
    }
  }
  return std::isfinite(sum[0]) ? sum[0] + error[0] : sum[0];
}

// x[0] + ... + x[n - 1] compensated one term at a time, in order, with
// two_sum_finite_into. The four-lane sums below fall back to this when
// their result is not finite: a lane can overflow on terms whose sum is
// finite ({1e308, -1e308, 1e308, -1e308, ...} puts 1e308 twice in lanes 0
// and 2), and a lane's error can become NaN near overflow. Terms whose sum
// overflows, and NaN terms, give what a plain sum gives here too.
[[gnu::cold, gnu::noinline]] inline double compensated_sum_in_order(
    const double* x, int64_t n) {
  double sum = 0.0, error = 0.0;
  for (int64_t i = 0; i < n; ++i) two_sum_finite_into(sum, x[i], error);
  return std::isfinite(sum) ? sum + error : sum;
}

// x[0] + ... + x[n - 1] with Neumaier's compensation, which keeps the exact
// rounding error of every addition and adds the errors at the end. Knuth's
// two-sum finds each error without Neumaier's comparison. Four lanes each
// take every fourth term, and the lanes and their errors are combined the
// same way at the end; written out, the lanes vectorize and the result does
// not depend on the vector width. The result is within about
// eps * |sum| + (n * eps)^2 * sum(|x|) of the exact sum (Ogita, Rump and
// Oishi's Sum2): close to correctly rounded unless the terms cancel to
// almost nothing. An infinite or NaN total is returned without its
// correction, which would be NaN, so non-finite terms give what a plain sum
// gives. When the lanes give a result that is not finite, the terms are
// added again in order (compensated_sum_in_order): only then is the loop
// not branch-free.
inline double compensated_sum(const double* x, int64_t n) {
  constexpr int kLanes = 4;
  double sum[kLanes] = {}, error[kLanes] = {};
  int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int j = 0; j < kLanes; ++j) two_sum_into(sum[j], x[i + j], error[j]);
  }
  for (int j = 0; i < n; ++i, ++j) two_sum_into(sum[j], x[i], error[j]);
  const double r = combine_lanes(sum, error);
  if (std::isfinite(r)) [[likely]]
    return r;
  return compensated_sum_in_order(x, n);
}

// x[0] + ... + x[n - 1] in order with Knuth's two-sum, adding the rounding
// errors at the end: compensated_sum's accuracy for a short sum, with one
// dependent addition per term. [1e16, 1, -1e16, 1] sums to 2, where a plain
// sum gives 1. Falls back to compensated_sum_in_order on non-finite results
// so intermediate overflow near DBL_MAX recovers identically to
// compensated_sum.
inline double compensated_sum_short(const double* x, int64_t n) {
  double sum = 0.0, error = 0.0;
  for (int64_t i = 0; i < n; ++i) two_sum_into(sum, x[i], error);
  const double r = std::isfinite(sum) ? sum + error : sum;
  if (std::isfinite(r)) [[likely]]
    return r;
  return compensated_sum_in_order(x, n);
}

// The sum of x[0, n) with a SumGrouping: a Pairwise sum is pairwise at any
// length; an InOrder sum adds in order up to kPlainSumMax terms and is
// compensated beyond; a Compensated sum is compensated at any length, in
// order up to kPlainSumMax terms and in four lanes beyond.
inline double sum_grouped(const double* x, int64_t n, SumGrouping grouping) {
  if (n == 0) return 0.0;
  if (grouping == SumGrouping::Pairwise) return pairwise_sum(x, n);
  if (n > kPlainSumMax) return compensated_sum(x, n);
  if (grouping == SumGrouping::Compensated) return compensated_sum_short(x, n);
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) sum += x[i];
  return sum;
}

// Unfused SIMD leaf for contiguous dot/sum pairwise trees. No __restrict on
// a/b so aliased dot products (a == b) remain UB-free.
template <bool IsDot>
inline double vec_reduce_leaf_simd(const double* a, const double* b, int64_t n,
                                   double& max_abs) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  if constexpr (!IsDot) (void)b;
#if defined(__aarch64__) || defined(_M_ARM64) ||                      \
    ((defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)) && \
     !defined(__AVX2__))
#if defined(__aarch64__) || defined(_M_ARM64)
  using Vec2 = float64x2_t;
  constexpr auto load2 = [](const double* p) noexcept { return vld1q_f64(p); };
  constexpr auto mul2 = [](Vec2 x, Vec2 y) noexcept { return vmulq_f64(x, y); };
  constexpr auto add2 = [](Vec2 x, Vec2 y) noexcept { return vaddq_f64(x, y); };
  constexpr auto max2 = [](Vec2 x, Vec2 y) noexcept { return vmaxq_f64(x, y); };
  const auto abs2 = [](Vec2 x) noexcept { return vabsq_f64(x); };
  Vec2 s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
  Vec2 s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
  Vec2 m0 = vdupq_n_f64(0.0);
#else
  using Vec2 = __m128d;
  const Vec2 abs_m = _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffLL));
  constexpr auto load2 = [](const double* p) noexcept {
    return _mm_loadu_pd(p);
  };
  constexpr auto mul2 = [](Vec2 x, Vec2 y) noexcept {
    return _mm_mul_pd(x, y);
  };
  constexpr auto add2 = [](Vec2 x, Vec2 y) noexcept {
    return _mm_add_pd(x, y);
  };
  constexpr auto max2 = [](Vec2 x, Vec2 y) noexcept {
    return _mm_max_pd(x, y);
  };
  const auto abs2 = [&](Vec2 x) noexcept { return _mm_and_pd(x, abs_m); };
  Vec2 s0 = _mm_setzero_pd(), s1 = _mm_setzero_pd();
  Vec2 s2 = _mm_setzero_pd(), s3 = _mm_setzero_pd();
  Vec2 m0 = _mm_setzero_pd();
#endif
  auto term = [&](int64_t i) noexcept {
    const Vec2 va = load2(a + i);
    if constexpr (IsDot)
      return mul2(va, load2(b + i));
    else
      return va;
  };
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const Vec2 t0 = term(i), t1 = term(i + 2);
    const Vec2 t2 = term(i + 4), t3 = term(i + 6);
    s0 = add2(s0, t0), s1 = add2(s1, t1);
    s2 = add2(s2, t2), s3 = add2(s3, t3);
    m0 = max2(m0, max2(max2(abs2(t0), abs2(t1)), max2(abs2(t2), abs2(t3))));
  }
  for (; i + 2 <= n; i += 2) {
    const Vec2 t = term(i);
    s0 = add2(s0, t);
    m0 = max2(m0, abs2(t));
  }
  s0 = add2(add2(s0, s1), add2(s2, s3));
#if defined(__aarch64__) || defined(_M_ARM64)
  double r = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1);
  double lm = std::max(vgetq_lane_f64(m0, 0), vgetq_lane_f64(m0, 1));
#else
  double v[2];
  _mm_storeu_pd(v, s0);
  double r = v[0] + v[1];
  _mm_storeu_pd(v, m0);
  double lm = std::max(v[0], v[1]);
#endif
#elif defined(__AVX2__)
  const __m256d abs_m =
      _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  __m256d m0 = _mm256_setzero_pd();
  auto term = [&](int64_t i) noexcept {
    const __m256d va = _mm256_loadu_pd(a + i);
    if constexpr (IsDot)
      return _mm256_mul_pd(va, _mm256_loadu_pd(b + i));
    else
      return va;
  };
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256d t0 = term(i), t1 = term(i + 4);
    s0 = _mm256_add_pd(s0, t0), s1 = _mm256_add_pd(s1, t1);
    m0 = _mm256_max_pd(
        m0, _mm256_max_pd(_mm256_and_pd(t0, abs_m), _mm256_and_pd(t1, abs_m)));
  }
  for (; i + 4 <= n; i += 4) {
    const __m256d t = term(i);
    s0 = _mm256_add_pd(s0, t);
    m0 = _mm256_max_pd(m0, _mm256_and_pd(t, abs_m));
  }
  s0 = _mm256_add_pd(s0, s1);
  alignas(32) double v[4];
  _mm256_storeu_pd(v, s0);
  double r = (v[0] + v[1]) + (v[2] + v[3]);
  _mm256_storeu_pd(v, m0);
  double lm = std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
#else
  double s[8] = {}, lm = 0.0;
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int j = 0; j < 8; ++j) {
      const double t = IsDot ? a[i + j] * b[i + j] : a[i + j];
      s[j] += t, lm = std::max(lm, std::fabs(t));
    }
  }
  for (int j = 0; i + j < n; ++j) {
    const double t = IsDot ? a[i + j] * b[i + j] : a[i + j];
    s[j] += t, lm = std::max(lm, std::fabs(t));
  }
  max_abs = std::max(max_abs, lm);
  for (int w = 8; w > 1; w /= 2)
    for (int j = 0; j < w / 2; ++j) s[j] = s[2 * j] + s[2 * j + 1];
  return s[0];
#endif
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__AVX2__) || \
    defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
  for (; i < n; ++i) {
    const double t = IsDot ? a[i] * b[i] : a[i];
    r += t, lm = std::max(lm, std::fabs(t));
  }
  max_abs = std::max(max_abs, lm);
  return r;
#endif
}

template <bool IsDot, int64_t Leaf>
inline double pairwise_reduce_simd(const double* a, const double* b, int64_t n,
                                   double& max_abs) noexcept {
  if (n <= Leaf) return vec_reduce_leaf_simd<IsDot>(a, b, n, max_abs);
  const int64_t mid = n / 2;
  return pairwise_reduce_simd<IsDot, Leaf>(a, b, mid, max_abs) +
         pairwise_reduce_simd<IsDot, Leaf>(a + mid, IsDot ? b + mid : nullptr,
                                           n - mid, max_abs);
}

inline bool pairwise_sum_safe(double r, double max_abs, int64_t n) noexcept {
  return std::isfinite(r) && ((max_abs <= 1e300 && n <= 10000000) ||
                              max_abs <= 1e307 / static_cast<double>(n));
}

inline double pairwise_sum_simd(const double* x, int64_t n) {
  if (n <= 0) return 0.0;
  double max_abs = 0.0;
  const double r = pairwise_reduce_simd<false, 128>(x, nullptr, n, max_abs);
  if (pairwise_sum_safe(r, max_abs, n)) [[likely]]
    return r;
  return pairwise_sum(x, n);
}

inline double pairwise_dot_simd(const double* a, const double* b, int64_t n) {
  if (n <= 0) return 0.0;
  double max_abs = 0.0;
  const double r = pairwise_reduce_simd<true, 256>(a, b, n, max_abs);
  if (pairwise_sum_safe(r, max_abs, n)) [[likely]]
    return r;
  return pairwise_dot(a, b, n);
}

inline void add_sum(double& acc, int64_t n, const double* x) {
  if (n <= kPairwiseBlock) {
    for (int64_t i = 0; i < n; ++i) acc += x[i];
    return;
  }
  acc += n > 64 ? pairwise_sum_simd(x, n) : pairwise_sum(x, n);
}

inline void add_dot(double& acc, int64_t n, const double* a, const double* b) {
  if (n <= kPairwiseBlock) {
    for (int64_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return;
  }
  acc += n > 64 ? pairwise_dot_simd(a, b, n) : pairwise_dot(a, b, n);
}

inline void add_neg_sum(double& acc, int64_t n, const double* x) {
  if (n <= kPairwiseBlock) {
    for (int64_t i = 0; i < n; ++i) acc += -x[i];
    return;
  }
  acc += pairwise_neg_sum(x, n);
}

inline void add_masked_rev_dot(double& acc, int64_t n, const double* a,
                               const double* b, const double* mask) {
  if (n <= kPairwiseBlock) {
    for (int64_t j = 0; j < n; ++j) {
      const int64_t k = n - 1 - j;
      acc += mask[k] != 0.0 ? a[k] * b[k] : 0.0;
    }
    return;
  }
  acc += pairwise_masked_rev_dot(a, b, mask, n);
}

// acc += term(0) + ... + term(n - 1). A short sum goes into acc one term at a
// time; a longer one is summed pairwise and added once.
template <typename Term>
void add_sum(double& acc, int64_t n, const Term& term) {
  if (n <= kPairwiseBlock) {
    for (int64_t i = 0; i < n; ++i) acc += term(i);
    return;
  }
  acc += pairwise_sum(0, n, term);
}

// The cold end of the lane scatters: for each slot s that bad[s] marks,
// (slots[s], comp[s]) takes the values for s again, in order, with
// two_sum_finite_into. One pass over the values serves every marked slot.
template <typename Slot, typename Value>
[[gnu::cold, gnu::noinline]] void scatter_replay_in_order(
    double* slots, double* comp, const uint8_t* bad, int64_t n,
    const Slot& slot, const Value& value) {
  for (int64_t k = 0; k < n; ++k) {
    const auto s = static_cast<int64_t>(slot(k));
    if (bad[s]) two_sum_finite_into(slots[s], value(k), comp[s]);
  }
}

inline constexpr int kScatterLanes = 4;
// Up to this many slots, scatter_add_dense keeps four lanes per slot; their
// sums and errors then take 32 KiB.
inline constexpr int64_t kScatterLaneSlotsMax = 512;

template <typename Slot, typename Value>
inline int64_t scatter_add_run(double* slots, double* comp, int64_t k,
                               int64_t n, int64_t s, const Slot& slot,
                               const Value& value) {
  const int64_t run_start = k;
  const double sv0 = slots[s], se0 = comp[s];
  double sv = sv0, se = se0;
  do {
    two_sum_into(sv, value(k), se);
  } while (++k < n && static_cast<int64_t>(slot(k)) == s);
  if (!std::isfinite(sv) || !std::isfinite(se)) [[unlikely]] {
    sv = sv0;
    se = se0;
    for (int64_t i = run_start; i < k; ++i)
      two_sum_finite_into(sv, value(i), se);
  }
  slots[s] = sv;
  comp[s] = se;
  return k;
}

// Shared lane-independent Knuth TwoSum step parameterized by vector add/sub.
template <typename Vec, typename AddFn, typename SubFn>
[[gnu::always_inline]] inline void two_sum_into_vec(Vec& sum, Vec b, Vec& error,
                                                    AddFn add,
                                                    SubFn sub) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const Vec next = add(sum, b);
  const Vec b_part = sub(next, sum);
  error = add(error, add(sub(sum, sub(next, b_part)), sub(b, b_part)));
  sum = next;
}

// Four-lane sum-first / error-second update over slot-major lane slices
// (`sr[s * L + h + l]`, `er[s * L + h + l]`). Using a single base pointer for
// `sr` and one for `er` avoids holding 2 * L base pointers live and eliminates
// stack spills in the L = 8 inner loop on x86-64.
template <int L, int H>
[[gnu::always_inline]] inline void scatter_add_4lane_step(
    double* __restrict sr, double* __restrict er, int64_t s0, int64_t s1,
    int64_t s2, int64_t s3, double b0, double b1, double b2,
    double b3) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const int64_t o0 = s0 * L + H, o1 = s1 * L + H + 1;
  const int64_t o2 = s2 * L + H + 2, o3 = s3 * L + H + 3;
#if defined(__aarch64__) || defined(_M_ARM64)
  const float64x2_t b01 = {b0, b1}, b23 = {b2, b3};
  const float64x2_t a01 = {sr[o0], sr[o1]}, a23 = {sr[o2], sr[o3]};
  const float64x2_t n01 = vaddq_f64(a01, b01);
  const float64x2_t n23 = vaddq_f64(a23, b23);
  vst1q_lane_f64(sr + o0, n01, 0);
  vst1q_lane_f64(sr + o1, n01, 1);
  vst1q_lane_f64(sr + o2, n23, 0);
  vst1q_lane_f64(sr + o3, n23, 1);
  const float64x2_t bp01 = vsubq_f64(n01, a01);
  const float64x2_t bp23 = vsubq_f64(n23, a23);
  const float64x2_t d01 =
      vaddq_f64(vsubq_f64(a01, vsubq_f64(n01, bp01)), vsubq_f64(b01, bp01));
  const float64x2_t d23 =
      vaddq_f64(vsubq_f64(a23, vsubq_f64(n23, bp23)), vsubq_f64(b23, bp23));
  const float64x2_t e01 = vaddq_f64(float64x2_t{er[o0], er[o1]}, d01);
  const float64x2_t e23 = vaddq_f64(float64x2_t{er[o2], er[o3]}, d23);
  vst1q_lane_f64(er + o0, e01, 0);
  vst1q_lane_f64(er + o1, e01, 1);
  vst1q_lane_f64(er + o2, e23, 0);
  vst1q_lane_f64(er + o3, e23, 1);
#elif defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
  const auto loadp = [](const double* p, int64_t x, int64_t y) noexcept {
    return _mm_loadh_pd(_mm_load_sd(p + x), p + y);
  };
  const auto storep = [](double* p, int64_t x, int64_t y, __m128d v) noexcept {
    _mm_store_sd(p + x, v);
    _mm_storeh_pd(p + y, v);
  };
  const __m128d b01 = _mm_set_pd(b1, b0), b23 = _mm_set_pd(b3, b2);
  const __m128d a01 = loadp(sr, o0, o1), a23 = loadp(sr, o2, o3);
  const __m128d n01 = _mm_add_pd(a01, b01), n23 = _mm_add_pd(a23, b23);
  storep(sr, o0, o1, n01);
  storep(sr, o2, o3, n23);
  const __m128d bp01 = _mm_sub_pd(n01, a01), bp23 = _mm_sub_pd(n23, a23);
  const __m128d d01 =
      _mm_add_pd(_mm_sub_pd(a01, _mm_sub_pd(n01, bp01)), _mm_sub_pd(b01, bp01));
  const __m128d d23 =
      _mm_add_pd(_mm_sub_pd(a23, _mm_sub_pd(n23, bp23)), _mm_sub_pd(b23, bp23));
  storep(er, o0, o1, _mm_add_pd(loadp(er, o0, o1), d01));
  storep(er, o2, o3, _mm_add_pd(loadp(er, o2, o3), d23));
#else
  const double a0 = sr[o0], a1 = sr[o1], a2 = sr[o2], a3 = sr[o3];
  const double e0 = er[o0], e1 = er[o1], e2 = er[o2], e3 = er[o3];
  const double n0 = a0 + b0, n1 = a1 + b1, n2 = a2 + b2, n3 = a3 + b3;
  sr[o0] = n0;
  sr[o1] = n1;
  sr[o2] = n2;
  sr[o3] = n3;
  er[o0] = e0 + two_sum_error(a0, b0, n0);
  er[o1] = e1 + two_sum_error(a1, b1, n1);
  er[o2] = e2 + two_sum_error(a2, b2, n2);
  er[o3] = e3 + two_sum_error(a3, b3, n3);
#endif
}

// O(1) run-structure check for scatter_add_comp. For short arrays, checks the
// first four elements; for longer arrays, samples 16 evenly spaced 4-element
// windows so random survey rows that happen to start with a short repeat
// (e.g. [1, 1, 1, 1, 3, ...]) are routed to the laned scatter instead of the
// serial run loop.
template <typename Slot>
[[gnu::always_inline]] inline bool is_scatter_run_structured(int64_t n,
                                                             const Slot& slot) {
  if (n < 2) return false;
  if (n < 32) {
    return static_cast<int64_t>(slot(0)) == static_cast<int64_t>(slot(1)) ||
           (n >= 4 &&
            (static_cast<int64_t>(slot(1)) == static_cast<int64_t>(slot(2)) ||
             static_cast<int64_t>(slot(2)) == static_cast<int64_t>(slot(3))));
  }
  const int64_t step = (n - 4) / 15;
  int hits = 0;
  for (int i = 0; i < 16; ++i) {
    const int64_t pos = i * step;
    const auto s0 = static_cast<uint64_t>(static_cast<int64_t>(slot(pos)));
    const uint64_t diff =
        (s0 ^ static_cast<uint64_t>(static_cast<int64_t>(slot(pos + 1)))) |
        (s0 ^ static_cast<uint64_t>(static_cast<int64_t>(slot(pos + 2)))) |
        (s0 ^ static_cast<uint64_t>(static_cast<int64_t>(slot(pos + 3))));
    hits += (diff == 0);
  }
  return hits >= 9;
}

struct ScatterRawSlot {
  const int* p;
  int operator()(int64_t k) const noexcept { return p[k]; }
};
struct ScatterRawValue {
  const double* p;
  double operator()(int64_t k) const noexcept { return p[k]; }
};

template <typename Slot>
[[gnu::always_inline]] inline bool scatter_run4_eq(const Slot& slot, int64_t k,
                                                   int64_t run) noexcept {
  if constexpr (std::is_same_v<std::decay_t<Slot>, ScatterRawSlot>) {
    const uint64_t r64 =
        static_cast<uint32_t>(run) |
        (static_cast<uint64_t>(static_cast<uint32_t>(run)) << 32);
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, slot.p + k, sizeof(w0));
    std::memcpy(&w1, slot.p + k + 2, sizeof(w1));
    return ((w0 ^ r64) | (w1 ^ r64)) == 0;
  } else {
    const auto r = static_cast<uint64_t>(run);
    return ((static_cast<uint64_t>(static_cast<int64_t>(slot(k))) ^ r) |
            (static_cast<uint64_t>(static_cast<int64_t>(slot(k + 1))) ^ r) |
            (static_cast<uint64_t>(static_cast<int64_t>(slot(k + 2))) ^ r) |
            (static_cast<uint64_t>(static_cast<int64_t>(slot(k + 3))) ^ r)) ==
           0;
  }
}

// Combines compensated pair (s1, e1) into (s0, e0).
[[gnu::always_inline]] inline void merge_comp(double& s0, double& e0, double s1,
                                              double e1) noexcept {
  two_sum_into(s0, s1, e0);
  e0 += e1;
}

template <typename Slot, typename Value>
[[gnu::always_inline]] inline int64_t accumulate_run_4lane(
    int64_t k, int64_t n, int64_t run, const Slot& slot, const Value& value,
    double (&c)[kScatterLanes], double (&e)[kScatterLanes]) {
  constexpr int L = kScatterLanes;
  constexpr bool kRawVal = std::is_same_v<std::decay_t<Value>, ScatterRawValue>;
  const auto next_all_run = [&]() {
    return k + L <= n && scatter_run4_eq(slot, k, run);
  };
#if defined(__aarch64__) || defined(_M_ARM64) ||                      \
    ((defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)) && \
     !defined(__AVX2__))
#if defined(__aarch64__) || defined(_M_ARM64)
  using Vec2 = float64x2_t;
  constexpr auto add = [](Vec2 x, Vec2 y) { return vaddq_f64(x, y); };
  constexpr auto sub = [](Vec2 x, Vec2 y) { return vsubq_f64(x, y); };
  constexpr auto load2 = [](const double* p) { return vld1q_f64(p); };
  constexpr auto store2 = [](double* p, Vec2 v) { vst1q_f64(p, v); };
  constexpr auto make2 = [](double x, double y) { return Vec2{x, y}; };
  Vec2 c01 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
  Vec2 e01 = vdupq_n_f64(0.0), e23 = vdupq_n_f64(0.0);
#else
  using Vec2 = __m128d;
  constexpr auto add = [](Vec2 x, Vec2 y) { return _mm_add_pd(x, y); };
  constexpr auto sub = [](Vec2 x, Vec2 y) { return _mm_sub_pd(x, y); };
  constexpr auto load2 = [](const double* p) { return _mm_loadu_pd(p); };
  constexpr auto store2 = [](double* p, Vec2 v) { _mm_storeu_pd(p, v); };
  constexpr auto make2 = [](double x, double y) { return _mm_set_pd(y, x); };
  Vec2 c01 = _mm_setzero_pd(), c23 = _mm_setzero_pd();
  Vec2 e01 = _mm_setzero_pd(), e23 = _mm_setzero_pd();
#endif
  do {
    if constexpr (kRawVal) {
      two_sum_into_vec(c01, load2(value.p + k), e01, add, sub);
      two_sum_into_vec(c23, load2(value.p + k + 2), e23, add, sub);
    } else {
      two_sum_into_vec(c01, make2(value(k), value(k + 1)), e01, add, sub);
      two_sum_into_vec(c23, make2(value(k + 2), value(k + 3)), e23, add, sub);
    }
    k += L;
  } while (next_all_run());
  store2(c, c01);
  store2(c + 2, c23);
  store2(e, e01);
  store2(e + 2, e23);
#elif defined(__AVX2__)
  constexpr auto add = [](__m256d x, __m256d y) { return _mm256_add_pd(x, y); };
  constexpr auto sub = [](__m256d x, __m256d y) { return _mm256_sub_pd(x, y); };
  __m256d cv = _mm256_setzero_pd(), ev = _mm256_setzero_pd();
  do {
    if constexpr (kRawVal) {
      two_sum_into_vec(cv, _mm256_loadu_pd(value.p + k), ev, add, sub);
    } else {
      const __m256d vv =
          _mm256_set_pd(value(k + 3), value(k + 2), value(k + 1), value(k));
      two_sum_into_vec(cv, vv, ev, add, sub);
    }
    k += L;
  } while (next_all_run());
  _mm256_storeu_pd(c, cv);
  _mm256_storeu_pd(e, ev);
#else
  do {
    for (int l = 0; l < L; ++l) two_sum_into(c[l], value(k + l), e[l]);
    k += L;
  } while (next_all_run());
#endif
  return k;
}

template <bool Persistent, int L>
[[gnu::always_inline]] inline bool scatter_reduce_lanes(const double* sr,
                                                        const double* er,
                                                        double* slots,
                                                        double* comp,
                                                        int64_t s) {
  double total = slots[s], e = Persistent ? comp[s] : 0.0;
  if constexpr (Persistent) {
    int ok = 1;
    for (int l = 0; l < L; ++l) {
      const double sv = sr[l], ev = er[l];
      ok &= static_cast<int>(std::isfinite(sv)) &
            static_cast<int>(std::isfinite(ev));
      two_sum_finite_into(total, sv, e);
      e += ev;
      ok &= static_cast<int>(std::isfinite(total)) &
            static_cast<int>(std::isfinite(e));
    }
    if (ok) [[likely]] {
      slots[s] = total;
      comp[s] = e;
      return true;
    }
    return false;
  }
  for (int l = 0; l < L; ++l) {
    two_sum_finite_into(total, sr[l], e);
    e += er[l];
  }
  const double r = std::isfinite(total) ? total + e : total;
  if (std::isfinite(r)) [[likely]] {
    slots[s] = r;
    return true;
  }
  return false;
}

template <bool Persistent, int L, typename Slot, typename Value>
[[gnu::cold, gnu::noinline]] void scatter_laned_replay(
    double* slots, double* comp, const double* sum, const double* error,
    int64_t n_slots, int64_t n, int64_t start_s, const Slot& slot,
    const Value& value, ScratchArena* scratch) {
  ScratchMark mark(scratch);
  uint8_t* bad = mark.alloc_zero<uint8_t>(static_cast<size_t>(n_slots));
  for (int64_t s = start_s; s < n_slots; ++s) {
    if (!scatter_reduce_lanes<Persistent, L>(sum + s * L, error + s * L, slots,
                                             comp, s))
      bad[s] = 1;
  }
  if constexpr (Persistent) {
    scatter_replay_in_order(slots, comp, bad, n, slot, value);
  } else {
    double* replay_err = mark.alloc_zero<double>(static_cast<size_t>(n_slots));
    scatter_replay_in_order(slots, replay_err, bad, n, slot, value);
    for (int64_t s = 0; s < n_slots; ++s)
      if (bad[s] && std::isfinite(slots[s])) slots[s] += replay_err[s];
  }
}

template <bool Persistent, bool CheckRuns, int L, typename Slot, typename Value>
[[gnu::always_inline]] inline void scatter_add_laned_impl(
    double* slots, double* comp, int64_t n_slots, int64_t n, const Slot& slot,
    const Value& value, double* buf, ScratchArena* scratch) {
  double* __restrict sum = buf;
  double* __restrict error = buf + L * n_slots;
  int64_t k = 0;
  if constexpr (L == 4) {
    while (k + L <= n) {
      const auto s0 = static_cast<int64_t>(slot(k));
      const auto s1 = static_cast<int64_t>(slot(k + 1));
      const auto s2 = static_cast<int64_t>(slot(k + 2));
      const auto s3 = static_cast<int64_t>(slot(k + 3));
      if constexpr (CheckRuns) {
        if (s0 == s1 && s0 == s2 && s0 == s3) {
          const int64_t run = s0;
          double c[4] = {}, e[4] = {};
          k = accumulate_run_4lane(k, n, run, slot, value, c, e);
          double* sr = sum + run * L;
          double* er = error + run * L;
          for (int l = 0; l < 4; ++l) {
            if constexpr (Persistent) {
              two_sum_finite_into(sr[l], c[l], er[l]);
              if (std::isfinite(c[l]) && std::isfinite(sr[l])) er[l] += e[l];
            } else {
              merge_comp(sr[l], er[l], c[l], e[l]);
            }
          }
          continue;
        }
      }
      scatter_add_4lane_step<4, 0>(sum, error, s0, s1, s2, s3, value(k),
                                   value(k + 1), value(k + 2), value(k + 3));
      k += 4;
    }
  } else if constexpr (L == 8 || L == 16) {
    // 4-lane halves keep TwoSum intermediates in registers while preserving
    // L independent lanes per slot to avoid forwarding collisions.
    const auto step4 = [&](auto h_tag) {
      const int64_t j = k + decltype(h_tag)::value;
      scatter_add_4lane_step<L, decltype(h_tag)::value>(
          sum, error, static_cast<int64_t>(slot(j)),
          static_cast<int64_t>(slot(j + 1)), static_cast<int64_t>(slot(j + 2)),
          static_cast<int64_t>(slot(j + 3)), value(j), value(j + 1),
          value(j + 2), value(j + 3));
    };
    while (k + L <= n) {
      step4(std::integral_constant<int, 0>{});
      step4(std::integral_constant<int, 4>{});
      if constexpr (L == 16) {
        step4(std::integral_constant<int, 8>{});
        step4(std::integral_constant<int, 12>{});
      }
      k += L;
    }
  } else {
    while (k + L <= n) {
      for (int l = 0; l < L; ++l) {
        const auto s = static_cast<int64_t>(slot(k + l));
        two_sum_into(sum[s * L + l], value(k + l), error[s * L + l]);
      }
      k += L;
    }
  }
  const int64_t rem = n - k;
  for (int64_t i = 0; i < L && i < rem; ++i) {
    const int64_t idx = k + i;
    const auto s = static_cast<int64_t>(slot(idx));
    two_sum_into(sum[s * L], value(idx), error[s * L]);
  }
  for (int64_t s = 0; s < n_slots; ++s) {
    if (!scatter_reduce_lanes<Persistent, L>(sum + s * L, error + s * L, slots,
                                             comp, s)) {
      scatter_laned_replay<Persistent, L>(slots, comp, sum, error, n_slots, n,
                                          s, slot, value, scratch);
      return;
    }
  }
}

template <bool Persistent, bool CheckRuns = true, int L = kScatterLanes,
          typename Slot, typename Value>
void scatter_add_laned(double* slots, double* comp, int64_t n_slots, int64_t n,
                       const Slot& slot, const Value& value,
                       ScratchArena* scratch) {
  // Keep below the 4 KiB stack-probe threshold while covering L=8 up to
  // n_slots=26 and L=4 up to n_slots=52 without touching ScratchArena.
  constexpr size_t kStackDoubles = 416;
  const auto size = static_cast<size_t>(2 * L * n_slots);
  if (size <= kStackDoubles) {
    alignas(16) double stack_buf[kStackDoubles];
    std::memset(stack_buf, 0, size * sizeof(double));
    scatter_add_laned_impl<Persistent, CheckRuns, L>(
        slots, comp, n_slots, n, slot, value, stack_buf, scratch);
    return;
  }
  ScratchMark mark(scratch);
  double* buf = mark.alloc_zero<double>(size);
  scatter_add_laned_impl<Persistent, CheckRuns, L>(slots, comp, n_slots, n,
                                                   slot, value, buf, scratch);
}

// scatter_add when every slot receives kScatterLanes values on average or
// more, by Knuth's two-sum into a sum and an error per slot. With few slots
// the same slot comes back within a few values, and each addition would wait
// for the previous one through memory, so value k goes to lane k % 4, each
// lane keeps its own sum and error for every slot. At the end each slot adds
// its lanes and all their errors; a slot whose total is then not finite
// adds its values again in order (as compensated_sum does). With more
// slots, one lane adds into the slots in place, in order. Runs of values for
// one slot stay in registers and still apply Knuth's two-sum to every term
// so cancellation within a run is never lost.
template <typename Slot, typename Value>
void scatter_add_dense(double* slots, int64_t n_slots, int64_t n,
                       const Slot& slot, const Value& value,
                       ScratchArena* scratch = nullptr) {
  if (n_slots > kScatterLaneSlotsMax) {
    ScratchMark mark(scratch);
    double* error = mark.alloc_zero<double>(static_cast<size_t>(n_slots));
    for (int64_t k = 0; k < n;) {
      k = scatter_add_run(slots, error, k, n, static_cast<int64_t>(slot(k)),
                          slot, value);
    }
    for (int64_t s = 0; s < n_slots; ++s)
      if (std::isfinite(slots[s])) slots[s] += error[s];
    return;
  }
  scatter_add_laned<false>(slots, nullptr, n_slots, n, slot, value, scratch);
}

// Persistent-compensation scatter: accumulates `value(k)` into the caller's
// `(slots[slot(k)], comp[slot(k)])` compensated pairs without flushing `comp`
// into `slots`. Preserves exact cancellation across multiple tiled/tail
// scatter calls that target the same adjoint cell.
template <typename Slot, typename Value>
void scatter_add_comp(double* slots, double* comp, int64_t n_slots, int64_t n,
                      const Slot& slot, const Value& value,
                      ScratchArena* scratch = nullptr) {
  if (n <= 0 || n_slots <= 0) return;
  constexpr int L = kScatterLanes;
  // Run-structured indices (e.g. sorted group/doc ids, regardless of n_slots):
  // accumulate each contiguous run in registers (4 independent compensated
  // lanes for runs >= 4) and fold directly into (slots[run], comp[run]),
  // avoiding both store-to-load stalls and per-tile buffer zero/flush.
  if (is_scatter_run_structured(n, slot)) {
    int64_t k = 0;
    while (k < n) {
      const auto run = static_cast<int64_t>(slot(k));
      if (k + L <= n && scatter_run4_eq(slot, k, run)) {
        const int64_t run_start = k;
        double c[L] = {}, e[L] = {};
        k = accumulate_run_4lane(k, n, run, slot, value, c, e);
        double sv = slots[run], ce = comp[run];
        double sv_try = sv, ce_try = ce;
        merge_comp(c[0], e[0], c[1], e[1]);
        merge_comp(c[2], e[2], c[3], e[3]);
        merge_comp(c[0], e[0], c[2], e[2]);
        bool lane_finite = std::isfinite(c[0]) && std::isfinite(e[0]);
        if (lane_finite) {
          two_sum_finite_into(sv_try, c[0], ce_try);
          ce_try += e[0];
          lane_finite = std::isfinite(sv_try) && std::isfinite(ce_try);
        }
        if (lane_finite) {
          while (k < n && static_cast<int64_t>(slot(k)) == run) {
            two_sum_into(sv_try, value(k), ce_try);
            ++k;
          }
          if (!std::isfinite(sv_try) || !std::isfinite(ce_try)) [[unlikely]]
            lane_finite = false;
        } else {
          while (k < n && static_cast<int64_t>(slot(k)) == run) ++k;
        }
        if (lane_finite) {
          sv = sv_try;
          ce = ce_try;
        } else {
          // Strided 4-lane grouping can overflow cancelling runs (either in
          // the 4-lane prefix or at the scalar tail); replay the full run
          // sequentially in original order.
          for (int64_t i = run_start; i < k; ++i)
            two_sum_finite_into(sv, value(i), ce);
        }
        slots[run] = sv;
        comp[run] = ce;
      } else {
        k = scatter_add_run(slots, comp, k, n, run, slot, value);
      }
    }
    return;
  }
  // Small slot counts use wider lane counts (16 for <= 8, 8 for <= 64) to
  // cut same-slot store-to-load forwarding collisions while staying
  // L1-resident.
  if (n_slots <= 8 && n >= 16 * n_slots) {
    scatter_add_laned<true, false, 16>(slots, comp, n_slots, n, slot, value,
                                       scratch);
    return;
  }
  if (n_slots <= 64 && n >= 8 * n_slots) {
    scatter_add_laned<true, false, 8>(slots, comp, n_slots, n, slot, value,
                                      scratch);
    return;
  }
  if (n_slots <= kScatterLaneSlotsMax && n >= kScatterLanes * n_slots) {
    scatter_add_laned<true, false>(slots, comp, n_slots, n, slot, value,
                                   scratch);
    return;
  }
  // Sparse / many-slot path: single load of slot(k) per element and branchless
  // finite-error select so random-index gathers (like LDA) avoid mispredicted
  // run-detection and finite-check branches.
  for (int64_t k = 0; k < n; ++k) {
    const auto s = static_cast<int64_t>(slot(k));
    const double sv = slots[s];
    const double b = value(k);
    const double next = sv + b;
    const double err = two_sum_error_safe(sv, b, next);
    slots[s] = next;
    const double ce = comp[s];
    comp[s] = std::isfinite(next) ? ce + err : ce;
  }
}

// slots[slot(k)] += value(k) for k in [0, n). The sum for each slot is
// compensated, so that a slot that receives thousands of values stays within
// a few ULP of their exact sum. When the values are few for the number of
// slots, grouping them by slot would cost time in proportion to the number
// of slots on every call, so a slot keeps the rounding error of its running
// sum by Neumaier's rule instead, and the error is added at the end to a
// slot that received more than kPairwiseBlock values. A slot that received
// fewer ends on the plain running sum. slot(k) must lie in [0, n_slots).
template <typename Slot, typename Value>
void scatter_add(double* slots, int64_t n_slots, int64_t n, const Slot& slot,
                 const Value& value, ScratchArena* scratch = nullptr) {
  if (n <= kPairwiseBlock) {  // no slot can receive a long sum
    for (int64_t k = 0; k < n; ++k) slots[slot(k)] += value(k);
    return;
  }
  if (n >= kScatterLanes * n_slots) {
    scatter_add_dense(slots, n_slots, n, slot, value, scratch);
    return;
  }
  using Correction = ScratchArena::ScatterCorrection;
  ScratchMark mark(scratch);
  Correction* corrections = nullptr;
  size_t* touched = nullptr;
  size_t n_touched = 0;
  const bool use_reusable = scratch != nullptr && !scratch->scatter_in_use();
  if (use_reusable) {
    corrections =
        scratch->scatter_corrections(static_cast<size_t>(n_slots)).data();
    touched = mark.alloc<size_t>(static_cast<size_t>(n));
    scratch->set_scatter_in_use(true);
  } else {
    corrections = mark.alloc_zero<Correction>(static_cast<size_t>(n_slots));
  }
  // Ensure every touched correction entry is reset to zero and the in-use flag
  // is released on scope exit even if slot(k) or value(k) throws mid-loop.
  struct TouchGuard {
    ScratchArena* arena;
    bool owned_reusable;
    Correction* corr;
    const size_t* idx;
    size_t* count;
    ~TouchGuard() {
      if (idx != nullptr) {
        for (size_t j = 0; j < *count; ++j) corr[idx[j]] = {};
      }
      if (owned_reusable) arena->set_scatter_in_use(false);
    }
  } guard{scratch, use_reusable, corrections, touched, &n_touched};

  // A run of values for one slot is added in registers.
  for (int64_t k = 0; k < n;) {
    const auto s = static_cast<size_t>(slot(k));
    double sum = slots[s];
    Correction c = corrections[s];
    const bool first_touch = (c.count == 0);
    do {
      two_sum_finite_into(sum, value(k), c.error);
      ++c.count;
    } while (++k < n && static_cast<size_t>(slot(k)) == s);
    slots[s] = sum;
    corrections[s] = c;
    if (first_touch && touched != nullptr) touched[n_touched++] = s;
  }
  // Apply accumulated errors to slots with long sums and reset visited entries.
  const auto finish = [&](size_t s) {
    Correction& c = corrections[s];
    if (c.count > kPairwiseBlock && std::isfinite(slots[s]))
      slots[s] += c.error;
    c = {};
  };
  if (touched != nullptr) {
    for (size_t j = 0; j < n_touched; ++j) finish(touched[j]);
    n_touched = 0;
  } else if (n_slots <= n) {
    for (int64_t s = 0; s < n_slots; ++s) finish(static_cast<size_t>(s));
  } else {
    for (int64_t k = 0; k < n; ++k) finish(static_cast<size_t>(slot(k)));
  }
}

}  // namespace stanli

#endif
