// The per-element arithmetic of the fused GLM kernel
// (fused_glm_gather.cpp), written so that clang vectorizes it on arm64
// (NEON) and x86-64. All transcendental tables and constants come from
// veclift/math_tables.hpp and block_math_prim.hpp (single source of truth).
//
// Stan Math computes, for ytheta = sign * (x * beta + alpha) and
// em = exp(-ytheta),
//   lp = ytheta > 20  ? -em
//      : ytheta < -20 ? ytheta
//      :                -log1p(em)
//   d lp / d eta = ytheta > 20  ? sign * em
//                : ytheta < -20 ? sign
//                :                sign * em / (em + 1).
// For |ytheta| <= 20 this file computes the same quantities from
// u = exp(-|ytheta|), which lies in [exp(-20), 1]:
//   ytheta >= 0: lp = -log1p(u),          d = sign * u / (1 + u)
//   ytheta <  0: lp = ytheta - log1p(u),  d = sign / (1 + u)
// These are equal in exact arithmetic. For ytheta >= 0, u and 1 + u are
// Stan's em and em + 1, so the derivative is the same division. For
// ytheta < 0, Stan takes log1p of a number up to exp(20), and this form
// avoids that.
//
// Elements with |ytheta| > 20 or a NaN take Stan Math's own formula with
// std::exp and std::log1p, in a separate scalar pass.
#ifndef STANLI_FUSED_GLM_MATH_HPP
#define STANLI_FUSED_GLM_MATH_HPP

#include <stanli/block_math_prim.hpp>

#include <cmath>
#include <cstdint>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__FMA__) && defined(__SSE2__)
#include <immintrin.h>
#endif

namespace stanli {
namespace fglm {

using block_math::log1p_unit;
using block_math::madd;

inline constexpr double kCutoff = 20.0;

// exp(-a) for a in [0, 20]. Callers clamp a; outside the range the result
// is meaningless but finite.
[[gnu::always_inline]] inline double exp_neg_upto_20(double a) {
  return block_math::exp_normal(-a);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
// Table-driven exp over veclift::math_tables::kExpTab (needs FMA for accuracy
// and throughput; targets without FMA keep the polynomial exp_normal).
#define STANLI_FGLM_TABLES 1

// exp(-a) for a in [0, 20], reusing block_math::exp_tab / kExpTab.
[[gnu::always_inline]] inline double exp_neg_upto_20_tab(double a) {
  return block_math::exp_tab(-a);
}

// exp(x) for any x, reusing block_math::exp_scalar / kExpTab.
[[gnu::always_inline]] inline double exp_tab(double x) {
  return block_math::exp_scalar(x);
}

// log1p(u) for u in [0, 1], reusing block_math::log1p_unit.
[[gnu::always_inline]] inline double log1p_unit_tab(double u) {
  return block_math::log1p_unit(u);
}
#endif

#if defined(STANLI_FGLM_TABLES) && defined(__aarch64__)
// Two-lane NEON implementations reading solely from veclift::math_tables.
// Lane for lane, the results equal block_math::exp_tab and
// block_math::log1p_unit.
#define STANLI_FGLM_NEON 1

// Shared NEON core for exp(x) over veclift::math_tables::kExpTab (|x| <= 700).
[[gnu::always_inline]] inline float64x2_t exp_core_neon(float64x2_t x) {
  namespace mt = veclift::math_tables;
  const float64x2_t shift = vdupq_n_f64(mt::kRoundShift);
  const uint64x2_t shift_bits = vdupq_n_u64(mt::kRoundShiftBits);
  const float64x2_t z = vfmaq_f64(shift, x, vdupq_n_f64(mt::kExpInvLn2N));
  const float64x2_t kd = vsubq_f64(z, shift);
  const uint64x2_t ki = vsubq_u64(vreinterpretq_u64_f64(z), shift_bits);
  float64x2_t r = vfmsq_f64(x, kd, vdupq_n_f64(mt::kExpTabHi));
  r = vfmsq_f64(r, kd, vdupq_n_f64(mt::kExpTabLo));
  const mt::ExpTabEntry& e0 = mt::kExpTab[vgetq_lane_u64(ki, 0) & 127];
  const mt::ExpTabEntry& e1 = mt::kExpTab[vgetq_lane_u64(ki, 1) & 127];
  float64x2_t tail = vld1q_dup_f64(&e0.tail);
  tail = vld1q_lane_f64(&e1.tail, tail, 1);
  uint64x2_t sbits = vld1q_dup_u64(&e0.sbits);
  sbits = vld1q_lane_u64(&e1.sbits, sbits, 1);
  const float64x2_t s =
      vreinterpretq_f64_u64(vaddq_u64(sbits, vshlq_n_u64(ki, 45)));
  const float64x2_t r2 = vmulq_f64(r, r);
  const float64x2_t p23 =
      vfmaq_f64(vdupq_n_f64(mt::kExpC2), r, vdupq_n_f64(mt::kExpC3));
  const float64x2_t p45 =
      vfmaq_f64(vdupq_n_f64(mt::kExpC4), r, vdupq_n_f64(mt::kExpC5));
  const float64x2_t p = vaddq_f64(
      vaddq_f64(tail, r),
      vaddq_f64(vmulq_f64(r2, p23), vmulq_f64(vmulq_f64(r2, r2), p45)));
  return vfmaq_f64(s, s, p);
}

[[gnu::always_inline]] inline float64x2_t exp_neg_upto_20_neon(float64x2_t a) {
  return exp_core_neon(vnegq_f64(a));
}

// exp_tab on two lanes for |x| <= kExpTabMaxAbs. Lanes outside that range
// (and NaN) come back as placeholders, and *outside is set; the caller then
// takes exp_tab for them.
[[gnu::always_inline]] inline float64x2_t exp_tab_neon(float64x2_t x,
                                                       bool* outside) {
  const uint64x2_t in =
      vcaleq_f64(x, vdupq_n_f64(veclift::math_tables::kExpTabMaxAbs));
  *outside = (vgetq_lane_u64(in, 0) & vgetq_lane_u64(in, 1)) == 0;
  return exp_core_neon(vbslq_f64(in, x, vdupq_n_f64(0.0)));
}

// Two-lane NEON form of block_math::log1p_unit (table-free FDLIBM minimax
// polynomial over veclift::math_tables constants, u in [0, 1]) given u1 = 1 +
// u.
[[gnu::always_inline]] inline float64x2_t log1p_unit_u1_neon(float64x2_t u,
                                                             float64x2_t u1) {
  namespace mt = veclift::math_tables;
  const float64x2_t one = vdupq_n_f64(1.0);
  const float64x2_t zero = vdupq_n_f64(0.0);
  const uint64x2_t big = vcgeq_f64(u1, vdupq_n_f64(mt::kLog1pUnitSqrt2));
  const float64x2_t k = vbslq_f64(big, one, zero);
  const float64x2_t c_raw = vmulq_f64(vsubq_f64(u, vsubq_f64(u1, one)),
                                      vdupq_n_f64(mt::kLog1pUnitCorrScale));
  const float64x2_t c = vbslq_f64(big, c_raw, zero);
  const float64x2_t f_big = vfmaq_f64(vdupq_n_f64(-1.0), vdupq_n_f64(0.5), u1);
  const float64x2_t f = vbslq_f64(big, f_big, u);
  const float64x2_t hfsq = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(f, f));
  const float64x2_t s = vdivq_f64(f, vaddq_f64(vdupq_n_f64(2.0), f));
  const float64x2_t z = vmulq_f64(s, s);
  const float64x2_t w = vmulq_f64(z, z);
  float64x2_t t1 =
      vfmaq_f64(vdupq_n_f64(mt::kLog1pLp4), w, vdupq_n_f64(mt::kLog1pLp6));
  t1 = vmulq_f64(w, vfmaq_f64(vdupq_n_f64(mt::kLog1pLp2), w, t1));
  float64x2_t t2 =
      vfmaq_f64(vdupq_n_f64(mt::kLog1pLp5), w, vdupq_n_f64(mt::kLog1pLp7));
  t2 = vfmaq_f64(vdupq_n_f64(mt::kLog1pLp3), w, t2);
  t2 = vmulq_f64(z, vfmaq_f64(vdupq_n_f64(mt::kLog1pLp1), w, t2));
  const float64x2_t R = vaddq_f64(t2, t1);
  const float64x2_t lo = vfmaq_f64(c, k, vdupq_n_f64(mt::kLn2Lo));
  const float64x2_t inner =
      vsubq_f64(hfsq, vfmaq_f64(lo, s, vaddq_f64(hfsq, R)));
  return vsubq_f64(vmulq_f64(k, vdupq_n_f64(mt::kLn2Hi)), vsubq_f64(inner, f));
}

[[gnu::always_inline]] inline float64x2_t log1p_unit_neon(float64x2_t u) {
  return log1p_unit_u1_neon(u, vaddq_f64(vdupq_n_f64(1.0), u));
}
#endif

#if defined(STANLI_FGLM_TABLES) && defined(__FMA__) && defined(__SSE2__) && \
    !defined(__aarch64__)
// Two-lane SSE2+FMA implementations reading solely from veclift::math_tables.
// Uses scalar table loads (never vgatherdpd) for fast L1 throughput on x86-64.
#define STANLI_FGLM_SSE2 1

[[gnu::always_inline]] inline __m128d exp_core_sse2(__m128d x) {
  namespace mt = veclift::math_tables;
  const __m128d shift = _mm_set1_pd(mt::kRoundShift);
  const __m128i shift_bits =
      _mm_set1_epi64x(static_cast<long long>(mt::kRoundShiftBits));
  const __m128d z = _mm_fmadd_pd(x, _mm_set1_pd(mt::kExpInvLn2N), shift);
  const __m128d kd = _mm_sub_pd(z, shift);
  const __m128i ki = _mm_sub_epi64(_mm_castpd_si128(z), shift_bits);
  __m128d r = _mm_fnmadd_pd(kd, _mm_set1_pd(mt::kExpTabHi), x);
  r = _mm_fnmadd_pd(kd, _mm_set1_pd(mt::kExpTabLo), r);
#if defined(__SSE4_1__)
  const uint64_t k0 = static_cast<uint64_t>(_mm_cvtsi128_si64(ki));
  const uint64_t k1 = static_cast<uint64_t>(_mm_extract_epi64(ki, 1));
#else
  alignas(16) uint64_t kv[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(kv), ki);
  const uint64_t k0 = kv[0];
  const uint64_t k1 = kv[1];
#endif
  const mt::ExpTabEntry& e0 = mt::kExpTab[k0 & 127];
  const mt::ExpTabEntry& e1 = mt::kExpTab[k1 & 127];
  const __m128d tail = _mm_set_pd(e1.tail, e0.tail);
  const __m128i sbits = _mm_set_epi64x(static_cast<long long>(e1.sbits),
                                       static_cast<long long>(e0.sbits));
  const __m128d s =
      _mm_castsi128_pd(_mm_add_epi64(sbits, _mm_slli_epi64(ki, 45)));
  const __m128d r2 = _mm_mul_pd(r, r);
  const __m128d p23 =
      _mm_fmadd_pd(r, _mm_set1_pd(mt::kExpC3), _mm_set1_pd(mt::kExpC2));
  const __m128d p45 =
      _mm_fmadd_pd(r, _mm_set1_pd(mt::kExpC5), _mm_set1_pd(mt::kExpC4));
  const __m128d p = _mm_add_pd(
      _mm_add_pd(tail, r),
      _mm_add_pd(_mm_mul_pd(r2, p23), _mm_mul_pd(_mm_mul_pd(r2, r2), p45)));
  return _mm_fmadd_pd(s, p, s);
}

[[gnu::always_inline]] inline __m128d exp_neg_upto_20_sse2(__m128d a) {
  const __m128d sign_mask = _mm_set1_pd(-0.0);
  return exp_core_sse2(_mm_xor_pd(a, sign_mask));
}

[[gnu::always_inline]] inline __m128d log1p_unit_u1_sse2(__m128d u,
                                                         __m128d u1) {
  namespace mt = veclift::math_tables;
  const __m128d one = _mm_set1_pd(1.0);
  const __m128d big = _mm_cmpge_pd(u1, _mm_set1_pd(mt::kLog1pUnitSqrt2));
  const __m128d k = _mm_and_pd(big, one);
  const __m128d c_raw = _mm_mul_pd(_mm_sub_pd(u, _mm_sub_pd(u1, one)),
                                   _mm_set1_pd(mt::kLog1pUnitCorrScale));
  const __m128d c = _mm_and_pd(big, c_raw);
  const __m128d f_big = _mm_fmadd_pd(_mm_set1_pd(0.5), u1, _mm_set1_pd(-1.0));
  const __m128d f = _mm_or_pd(_mm_and_pd(big, f_big), _mm_andnot_pd(big, u));
  const __m128d hfsq = _mm_mul_pd(_mm_set1_pd(0.5), _mm_mul_pd(f, f));
  const __m128d s = _mm_div_pd(f, _mm_add_pd(_mm_set1_pd(2.0), f));
  const __m128d z = _mm_mul_pd(s, s);
  const __m128d w = _mm_mul_pd(z, z);
  __m128d t1 =
      _mm_fmadd_pd(w, _mm_set1_pd(mt::kLog1pLp6), _mm_set1_pd(mt::kLog1pLp4));
  t1 = _mm_mul_pd(w, _mm_fmadd_pd(w, t1, _mm_set1_pd(mt::kLog1pLp2)));
  __m128d t2 =
      _mm_fmadd_pd(w, _mm_set1_pd(mt::kLog1pLp7), _mm_set1_pd(mt::kLog1pLp5));
  t2 = _mm_fmadd_pd(w, t2, _mm_set1_pd(mt::kLog1pLp3));
  t2 = _mm_mul_pd(z, _mm_fmadd_pd(w, t2, _mm_set1_pd(mt::kLog1pLp1)));
  const __m128d R = _mm_add_pd(t2, t1);
  const __m128d lo = _mm_fmadd_pd(k, _mm_set1_pd(mt::kLn2Lo), c);
  const __m128d inner =
      _mm_sub_pd(hfsq, _mm_fmadd_pd(s, _mm_add_pd(hfsq, R), lo));
  return _mm_sub_pd(_mm_mul_pd(k, _mm_set1_pd(mt::kLn2Hi)),
                    _mm_sub_pd(inner, f));
}
#endif

// Stan Math's formula for one element, for the elements the vector pass
// leaves: |ytheta| > 20, and NaN.
inline void stan_element(double ytheta, double sign, double& lp, double& d) {
  if (ytheta > kCutoff) {
    const double em = std::exp(-ytheta);
    lp = -em;
    d = sign * em;
  } else if (ytheta < -kCutoff) {
    lp = ytheta;
    d = sign;
  } else {
    const double em = std::exp(-ytheta);
    lp = -std::log1p(em);
    d = sign * em / (em + 1);
  }
}

#ifdef STANLI_FGLM_NEON
// lp and d of two elements from y = ytheta, u = exp(-|ytheta|) and the sign.
// Issue the d division before log1p_unit_u1_neon's own division so both
// overlap in the pipeline.
[[gnu::always_inline]] inline void lp_d_neon(float64x2_t y, float64x2_t u,
                                             float64x2_t sg, float64x2_t& lp,
                                             float64x2_t& d) {
  const float64x2_t one = vdupq_n_f64(1.0);
  const float64x2_t u1 = vaddq_f64(one, u);
  const uint64x2_t neg = vcltq_f64(y, vdupq_n_f64(0.0));
  d = vmulq_f64(sg, vdivq_f64(vbslq_f64(neg, one, u), u1));
  const float64x2_t l = log1p_unit_u1_neon(u, u1);
  lp = vbslq_f64(neg, vsubq_f64(y, l), vnegq_f64(l));
}
#elif defined(STANLI_FGLM_SSE2)
[[gnu::always_inline]] inline void lp_d_sse2(__m128d y, __m128d u, __m128d sg,
                                             __m128d& lp, __m128d& d) {
  const __m128d one = _mm_set1_pd(1.0);
  const __m128d u1 = _mm_add_pd(one, u);
  const __m128d neg = _mm_cmplt_pd(y, _mm_setzero_pd());
  const __m128d num = _mm_or_pd(_mm_and_pd(neg, one), _mm_andnot_pd(neg, u));
  d = _mm_mul_pd(sg, _mm_div_pd(num, u1));
  const __m128d l = log1p_unit_u1_sse2(u, u1);
  const __m128d neg_l = _mm_xor_pd(l, _mm_set1_pd(-0.0));
  lp = _mm_or_pd(_mm_and_pd(neg, _mm_sub_pd(y, l)), _mm_andnot_pd(neg, neg_l));
}
#endif

// The first of elements' two loops: u[i] = exp(-|yt[i]|), clamped to the
// range, and the count of elements outside [-20, 20] or NaN.
template <bool Tables>
[[gnu::always_inline]] inline int64_t exp_pass(const double* yt, double* u,
                                               int64_t n) {
  int64_t outside = 0;
  int64_t i0 = 0;
#ifdef STANLI_FGLM_NEON
  if (Tables) {
    const float64x2_t cut = vdupq_n_f64(kCutoff);
    uint64x2_t out_count = vdupq_n_u64(0);
    for (; i0 + 2 <= n; i0 += 2) {
      const float64x2_t a = vabsq_f64(vld1q_f64(yt + i0));
      const uint64x2_t in = vcleq_f64(a, cut);  // false for NaN
      // An all-ones lane is -1: subtracting it counts the lane as outside.
      out_count = vsubq_u64(
          out_count,
          vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(in))));
      vst1q_f64(u + i0, exp_neg_upto_20_neon(vbslq_f64(in, a, cut)));
    }
    outside += static_cast<int64_t>(vgetq_lane_u64(out_count, 0) +
                                    vgetq_lane_u64(out_count, 1));
  }
#elif defined(STANLI_FGLM_SSE2)
  if (Tables) {
    const __m128d cut = _mm_set1_pd(kCutoff);
    const __m128d abs_mask =
        _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffLL));
    for (; i0 + 2 <= n; i0 += 2) {
      const __m128d a = _mm_and_pd(_mm_loadu_pd(yt + i0), abs_mask);
      const __m128d in = _mm_cmple_pd(a, cut);  // false for NaN
      const int mask = _mm_movemask_pd(in);
      outside += ((~mask) & 1) + (((~mask) >> 1) & 1);
      const __m128d ac = _mm_or_pd(_mm_and_pd(in, a), _mm_andnot_pd(in, cut));
      _mm_storeu_pd(u + i0, exp_neg_upto_20_sse2(ac));
    }
  }
#endif
  for (int64_t i = i0; i < n; ++i) {
    const double a = std::fabs(yt[i]);
    outside += !(a <= kCutoff);
    const double ac = a <= kCutoff ? a : kCutoff;
#ifdef STANLI_FGLM_TABLES
    u[i] = Tables ? exp_neg_upto_20_tab(ac) : exp_neg_upto_20(ac);
#else
    u[i] = exp_neg_upto_20(ac);
#endif
  }
  return outside;
}

// lp[i] and d[i] of one element from y = ytheta and u = exp(-|ytheta|).
template <bool Tables>
[[gnu::always_inline]] inline void lp_d_scalar(double y, double u, double sg,
                                               double& lp, double& d) {
#ifdef STANLI_FGLM_TABLES
  const double l = Tables ? log1p_unit_tab(u) : log1p_unit(u);
#else
  const double l = log1p_unit(u);
#endif
  const bool neg = y < 0.0;
  lp = neg ? y - l : -l;
  d = sg * ((neg ? 1.0 : u) / (1.0 + u));
}

// lp[i] and d[i] from yt[i] (= sign * eta) and sign[i], for i < n. Returns
// how many elements were outside [-20, 20] or NaN; their lp and d are then
// placeholders that stan_element must overwrite. Two loops rather than one:
// exp and log1p in one loop body make a dependency chain too long for the
// out-of-order window to overlap iterations (measured 4.2 ns per element on
// an M3 Ultra, against 2.5 ns for the same work in two loops). Callers pass
// blocks that fit in L1.
template <bool Tables>
[[gnu::always_inline]] inline int64_t elements(const double* yt,
                                               const double* sign, double* lp,
                                               double* d, int64_t n) {
  // d holds u = exp(-|ytheta|) between the two loops.
  const int64_t outside = exp_pass<Tables>(yt, d, n);
  int64_t i = 0;
#ifdef STANLI_FGLM_NEON
  if (Tables) {
    for (; i + 2 <= n; i += 2) {
      float64x2_t l, dv;
      lp_d_neon(vld1q_f64(yt + i), vld1q_f64(d + i), vld1q_f64(sign + i), l,
                dv);
      vst1q_f64(lp + i, l);
      vst1q_f64(d + i, dv);
    }
  }
#elif defined(STANLI_FGLM_SSE2)
  if (Tables) {
    for (; i + 2 <= n; i += 2) {
      __m128d l, dv;
      lp_d_sse2(_mm_loadu_pd(yt + i), _mm_loadu_pd(d + i),
                _mm_loadu_pd(sign + i), l, dv);
      _mm_storeu_pd(lp + i, l);
      _mm_storeu_pd(d + i, dv);
    }
  }
#endif
  for (; i < n; ++i) lp_d_scalar<Tables>(yt[i], d[i], sign[i], lp[i], d[i]);
  return outside;
}

}  // namespace fglm
}  // namespace stanli

#endif
