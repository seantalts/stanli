// The per-element arithmetic of the fused GLM kernel
// (fused_glm_gather.cpp), written so that clang vectorizes it on arm64
// (NEON) and x86-64. The bernoulli_logit_glm part, its tables and its
// accuracy measurements come from the H2 spike (commit 808c3f9a,
// bernoulli_glm_math.hpp); exp_tab extends its exp to the range that
// poisson_log_glm needs.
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
// exp and log1p only need these narrow ranges, so each is a short
// branch-free polynomial. exp_neg_upto_20 reduces by ln 2 and evaluates a
// degree-13 Taylor polynomial by Horner's rule with fused multiply-adds.
// log1p_unit is fdlibm's log1p (Lp1..Lp7, the same minimax polynomial), with
// fdlibm's two cases written as a select. Both are within about one ULP of
// the correctly rounded result on their ranges; tests check this against a
// 50-digit reference.
//
// Elements with |ytheta| > 20 or a NaN take Stan Math's own formula with
// std::exp and std::log1p, in a separate scalar pass.
#ifndef STANLI_FUSED_GLM_MATH_HPP
#define STANLI_FUSED_GLM_MATH_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace stanli {
namespace fglm {

// A fused multiply-add where the hardware has one. Baseline x86-64 has
// none, and std::fma is then a library call; the unfused form costs at most
// about one more rounding in the polynomials.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
[[gnu::always_inline]] inline double madd(double a, double b, double c) {
  return std::fma(a, b, c);
}
#else
[[gnu::always_inline]] inline double madd(double a, double b, double c) {
  return a * b + c;
}
#endif

inline constexpr double kCutoff = 20.0;
inline constexpr double kLn2HiConst = 6.93147180369123816490e-01;
inline constexpr double kLn2LoConst = 1.90821492927058770002e-10;

// exp(-a) for a in [0, 20]. Callers clamp a; outside the range the result
// is meaningless but finite.
[[gnu::always_inline]] inline double exp_neg_upto_20(double a) {
  constexpr double kInvLn2 = 1.44269504088896338700e+00;
  // fdlibm's split of ln 2: kLn2Hi has 32 trailing zero bits, so k * kLn2Hi
  // is exact for |k| < 2^20.
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  const double x = -a;
  const double k = std::rint(x * kInvLn2);         // in [-29, 0]
  const double r = (x - k * kLn2Hi) - k * kLn2Lo;  // |r| <= 0.3466
  // Taylor coefficients 1/n!, n = 13 down to 0. The first neglected term
  // is r^14 / 14! < 5e-18.
#if defined(__wasm_simd128__)
  // Estrin evaluation reduces serial dependency depth from 13 to 4 on f64x2
  // (<= 2 ULP for exp, <= 3 ULP composed with log1p_unit; within k=20).
  const double r2 = r * r;
  const double r4 = r2 * r2;
  const double r8 = r4 * r4;
  const double p01 = 1.0 + r;
  const double p23 = 0.5 + r * (1.0 / 6.0);
  const double p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
  const double p67 = (1.0 / 720.0) + r * (1.0 / 5040.0);
  const double p89 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
  const double p1011 = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
  const double p1213 = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
  const double q03 = p01 + r2 * p23;
  const double q47 = p45 + r2 * p67;
  const double q811 = p89 + r2 * p1011;
  const double p = (q03 + r4 * q47) + r8 * (q811 + r4 * p1213);
#else
  double p = 1.0 / 6227020800.0;
  p = madd(p, r, 1.0 / 479001600.0);
  p = madd(p, r, 1.0 / 39916800.0);
  p = madd(p, r, 1.0 / 3628800.0);
  p = madd(p, r, 1.0 / 362880.0);
  p = madd(p, r, 1.0 / 40320.0);
  p = madd(p, r, 1.0 / 5040.0);
  p = madd(p, r, 1.0 / 720.0);
  p = madd(p, r, 1.0 / 120.0);
  p = madd(p, r, 1.0 / 24.0);
  p = madd(p, r, 1.0 / 6.0);
  p = madd(p, r, 0.5);
  p = madd(p, r, 1.0);
  p = madd(p, r, 1.0);
#endif
  // 2^k for k in [-29, 0]: build the exponent field directly.
  const int64_t bits = (static_cast<int64_t>(k) + 1023) << 52;
  double scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return p * scale;
}

// log1p(u) for u in [0, 1]. fdlibm's s_log1p.c: 1 + u is reduced to
// m * 2^k with m in [sqrt(2)/2, sqrt(2)), k in {0, 1}, and log(m) comes from
// s = f / (2 + f) with f = m - 1. When k = 1 the rounding error of 1 + u
// is carried as c / (1 + u). When k = 0, f = u exactly and c = 0.
[[gnu::always_inline]] inline double log1p_unit(double u) {
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  constexpr double kSqrt2 = 1.41421356237309514547e+00;
  constexpr double Lp1 = 6.666666666666735130e-01;
  constexpr double Lp2 = 3.999999999940941908e-01;
  constexpr double Lp3 = 2.857142874366239149e-01;
  constexpr double Lp4 = 2.222219843214978396e-01;
  constexpr double Lp5 = 1.818357216161805012e-01;
  constexpr double Lp6 = 1.531383769920937332e-01;
  constexpr double Lp7 = 1.479819860511658591e-01;
  const double u1 = 1.0 + u;
  const bool big = u1 >= kSqrt2;
  const double k = big ? 1.0 : 0.0;
  // u1 - 1 is exact (Sterbenz), and so is u - (u1 - 1): it is the rounding
  // error of 1 + u.
  const double c = big ? (u - (u1 - 1.0)) / u1 : 0.0;
  const double f = big ? 0.5 * u1 - 1.0 : u;
  const double hfsq = 0.5 * f * f;
  const double s = f / (2.0 + f);
  const double z = s * s;
#if defined(__wasm_simd128__)
  const double w = z * z;
  const double t1 = w * (Lp2 + w * (Lp4 + w * Lp6));
  const double t2 = z * (Lp1 + w * (Lp3 + w * (Lp5 + w * Lp7)));
  const double R = t2 + t1;
#else
  const double R =
      z * (Lp1 +
           z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))));
#endif
  // With k = 0 and c = 0 this is fdlibm's f - (hfsq - s * (hfsq + R)).
  return k * kLn2Hi - ((hfsq - (s * (hfsq + R) + (k * kLn2Lo + c))) - f);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
// Table-driven forms of the two functions above. They need a fused
// multiply-add to form log1p's reduced argument exactly, so a target
// without one keeps the polynomials.
#define STANLI_FGLM_TABLES 1
#include "fused_glm_tables.inc"

// exp(-a) for a in [0, 20]: x = -a = (128 e + j) ln2 / 128 + r with
// |r| <= ln2 / 256, so exp(x) = 2^e * 2^(j / 128) * exp(r), and exp(r) - 1
// is a degree-5 polynomial (first neglected term r^6 / 720 < 6e-19).
// 2^(j/128) is carried as kExpHi + kExpLo.
[[gnu::always_inline]] inline double exp_neg_upto_20_tab(double a) {
  constexpr double kInvLn2N = 0x1.71547652b82fep+7;  // 128 / ln 2
  // ln 2 / 128 split so that k * kLn2HiN is exact for |k| < 2^14.
  constexpr double kLn2HiN = 0x1.62e42fefa0000p-8;
  constexpr double kLn2LoN = 0x1.cf79abc9e3b3ap-47;
  const double x = -a;
  const double kf = std::rint(x * kInvLn2N);  // in [-3694, 0]
  // One rounding each, as the NEON form's fused multiply-subtracts.
  const double r = madd(-kf, kLn2LoN, madd(-kf, kLn2HiN, x));
  const int64_t k = static_cast<int64_t>(kf);
  const int64_t j = k & 127;
  const int64_t e = k >> 7;  // floor(k / 128)
  double q = 1.0 / 120.0;
  q = madd(q, r, 1.0 / 24.0);
  q = madd(q, r, 1.0 / 6.0);
  q = madd(q, r, 0.5);
  q = madd(q, r, 1.0);
  q = q * r;  // exp(r) - 1
  const double t = kExpHi[j];
  const double res = t + madd(t, q, kExpLo[j]);
  const int64_t bits = (e + 1023) << 52;
  double scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return res * scale;
}

// exp(x) for any x: the same reduction as exp_neg_upto_20_tab for
// |x| <= 700, where 2^e stays a normal number, and std::exp outside that
// range and for NaN. Here k reaches about 1.3e5, beyond the 2^14 for which
// k * kLn2HiN is exact; the fused multiply-add forms x - k * kLn2HiN with
// one rounding of a result below ln2 / 256, an absolute error under 2^-61,
// so exp(r) keeps its accuracy.
[[gnu::always_inline]] inline double exp_tab(double x) {
  if (!(std::fabs(x) <= 700.0)) return std::exp(x);
  constexpr double kInvLn2N = 0x1.71547652b82fep+7;
  constexpr double kLn2HiN = 0x1.62e42fefa0000p-8;
  constexpr double kLn2LoN = 0x1.cf79abc9e3b3ap-47;
  const double kf = std::rint(x * kInvLn2N);
  const double r = madd(-kf, kLn2LoN, madd(-kf, kLn2HiN, x));
  const int64_t k = static_cast<int64_t>(kf);
  const int64_t j = k & 127;
  const int64_t e = k >> 7;
  double q = 1.0 / 120.0;
  q = madd(q, r, 1.0 / 24.0);
  q = madd(q, r, 1.0 / 6.0);
  q = madd(q, r, 0.5);
  q = madd(q, r, 1.0);
  q = q * r;
  const double t = kExpHi[j];
  const double res = t + madd(t, q, kExpLo[j]);
  const int64_t bits = (e + 1023) << 52;
  double scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return res * scale;
}

// log1p(u) for u in [0, 1]. v = 1 + u = 2^e m with m in [1, 2) (e = 1 only
// for v = 2); j is m's top seven fraction bits, c = kLogInv[j] is close to
// 1 / m, and log(m) = -log(c) + log1p(m c - 1), with |m c - 1| < 1/128 and
// m c - 1 formed exactly by one fused multiply-add. The rounding error of
// 1 + u enters as err / v, taken as err c (1 - rr). Entry 0 of the tables
// is c = 1, -log(c) = 0, so a small u loses no relative accuracy.
[[gnu::always_inline]] inline double log1p_unit_tab(double u) {
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  const double v = 1.0 + u;
  const double err = u - (v - 1.0);
  uint64_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  const double e = static_cast<double>(static_cast<int64_t>(bits >> 52) - 1023);
  const uint64_t mbits = (bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
  double m;
  std::memcpy(&m, &mbits, sizeof m);
  const uint64_t j = (bits >> 45) & 127;
  const double c = kLogInv[j];
  const double rr = std::fma(m, c, -1.0);
  // log1p(rr) - rr, degree 8 (first neglected term rr^9 / 9 < 1.3e-20).
  double q = -1.0 / 8.0;
  q = madd(q, rr, 1.0 / 7.0);
  q = madd(q, rr, -1.0 / 6.0);
  q = madd(q, rr, 1.0 / 5.0);
  q = madd(q, rr, -1.0 / 4.0);
  q = madd(q, rr, 1.0 / 3.0);
  q = madd(q, rr, -0.5);
  q = q * (rr * rr);
  const double ec = err * c;
  const double corr = madd(-ec, rr, ec);
  const double hi = kLogHi[j] + e * kLn2Hi;
  const double lo = (kLogLo[j] + e * kLn2Lo) + corr;
  return hi + (rr + (lo + q));
}
#endif

#if defined(STANLI_FGLM_TABLES) && defined(__aarch64__)
// The same two functions on two lanes with NEON intrinsics. Clang does not
// vectorize the scalar forms, because their table reads are gathers; here
// each lane's entry is loaded on its own. Lane for lane, the results equal
// the scalar forms above bit for bit.
#define STANLI_FGLM_NEON 1
[[gnu::always_inline]] inline float64x2_t lookup(const double* table,
                                                 uint64x2_t j) {
  float64x2_t t = vld1q_dup_f64(table + vgetq_lane_u64(j, 0));
  return vld1q_lane_f64(table + vgetq_lane_u64(j, 1), t, 1);
}

[[gnu::always_inline]] inline float64x2_t exp_neg_upto_20_neon(float64x2_t a) {
  const float64x2_t x = vnegq_f64(a);
  const float64x2_t kf =
      vrndnq_f64(vmulq_f64(x, vdupq_n_f64(0x1.71547652b82fep+7)));
  float64x2_t r = vfmsq_f64(x, kf, vdupq_n_f64(0x1.62e42fefa0000p-8));
  r = vfmsq_f64(r, kf, vdupq_n_f64(0x1.cf79abc9e3b3ap-47));
  const int64x2_t k = vcvtq_s64_f64(kf);
  const uint64x2_t j = vreinterpretq_u64_s64(vandq_s64(k, vdupq_n_s64(127)));
  const int64x2_t e = vshrq_n_s64(k, 7);
  float64x2_t q = vdupq_n_f64(1.0 / 120.0);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), q, r);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), q, r);
  q = vfmaq_f64(vdupq_n_f64(0.5), q, r);
  q = vfmaq_f64(vdupq_n_f64(1.0), q, r);
  q = vmulq_f64(q, r);
  const float64x2_t t = lookup(kExpHi, j);
  const float64x2_t res = vaddq_f64(t, vfmaq_f64(lookup(kExpLo, j), t, q));
  const float64x2_t scale =
      vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(e, vdupq_n_s64(1023)), 52));
  return vmulq_f64(res, scale);
}

// exp_tab on two lanes, lane for lane the same as the scalar form for
// |x| <= 700. Lanes outside that range (and NaN) come back as placeholders,
// and *outside is set; the caller then takes exp_tab for them.
[[gnu::always_inline]] inline float64x2_t exp_tab_neon(float64x2_t x,
                                                       bool* outside) {
  const uint64x2_t in = vcaleq_f64(x, vdupq_n_f64(700.0));  // false for NaN
  *outside = (vgetq_lane_u64(in, 0) & vgetq_lane_u64(in, 1)) == 0;
  x = vbslq_f64(in, x, vdupq_n_f64(0.0));
  const float64x2_t kf =
      vrndnq_f64(vmulq_f64(x, vdupq_n_f64(0x1.71547652b82fep+7)));
  float64x2_t r = vfmsq_f64(x, kf, vdupq_n_f64(0x1.62e42fefa0000p-8));
  r = vfmsq_f64(r, kf, vdupq_n_f64(0x1.cf79abc9e3b3ap-47));
  const int64x2_t k = vcvtq_s64_f64(kf);
  const uint64x2_t j = vreinterpretq_u64_s64(vandq_s64(k, vdupq_n_s64(127)));
  const int64x2_t e = vshrq_n_s64(k, 7);
  float64x2_t q = vdupq_n_f64(1.0 / 120.0);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), q, r);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), q, r);
  q = vfmaq_f64(vdupq_n_f64(0.5), q, r);
  q = vfmaq_f64(vdupq_n_f64(1.0), q, r);
  q = vmulq_f64(q, r);
  const float64x2_t t = lookup(kExpHi, j);
  const float64x2_t res = vaddq_f64(t, vfmaq_f64(lookup(kExpLo, j), t, q));
  const float64x2_t scale =
      vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(e, vdupq_n_s64(1023)), 52));
  return vmulq_f64(res, scale);
}

[[gnu::always_inline]] inline float64x2_t log1p_unit_neon(float64x2_t u) {
  const float64x2_t one = vdupq_n_f64(1.0);
  const float64x2_t v = vaddq_f64(one, u);
  const float64x2_t err = vsubq_f64(u, vsubq_f64(v, one));
  const uint64x2_t bits = vreinterpretq_u64_f64(v);
  const float64x2_t e = vcvtq_f64_s64(vsubq_s64(
      vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)));
  const float64x2_t m = vreinterpretq_f64_u64(
      vorrq_u64(vandq_u64(bits, vdupq_n_u64(0x000fffffffffffffULL)),
                vdupq_n_u64(0x3ff0000000000000ULL)));
  const uint64x2_t j = vandq_u64(vshrq_n_u64(bits, 45), vdupq_n_u64(127));
  const float64x2_t c = lookup(kLogInv, j);
  const float64x2_t rr = vfmaq_f64(vdupq_n_f64(-1.0), m, c);
  float64x2_t q = vdupq_n_f64(-1.0 / 8.0);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), q, rr);
  q = vfmaq_f64(vdupq_n_f64(-1.0 / 6.0), q, rr);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), q, rr);
  q = vfmaq_f64(vdupq_n_f64(-1.0 / 4.0), q, rr);
  q = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), q, rr);
  q = vfmaq_f64(vdupq_n_f64(-0.5), q, rr);
  q = vmulq_f64(q, vmulq_f64(rr, rr));
  const float64x2_t ec = vmulq_f64(err, c);
  const float64x2_t corr = vfmsq_f64(ec, ec, rr);
  const float64x2_t hi =
      vaddq_f64(lookup(kLogHi, j), vmulq_f64(e, vdupq_n_f64(kLn2HiConst)));
  const float64x2_t lo = vaddq_f64(
      vaddq_f64(lookup(kLogLo, j), vmulq_f64(e, vdupq_n_f64(kLn2LoConst))),
      corr);
  return vaddq_f64(hi, vaddq_f64(rr, vaddq_f64(lo, q)));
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
[[gnu::always_inline]] inline void lp_d_neon(float64x2_t y, float64x2_t u,
                                             float64x2_t sg, float64x2_t& lp,
                                             float64x2_t& d) {
  const float64x2_t one = vdupq_n_f64(1.0);
  const float64x2_t l = log1p_unit_neon(u);
  const uint64x2_t neg = vcltq_f64(y, vdupq_n_f64(0.0));
  lp = vbslq_f64(neg, vsubq_f64(y, l), vnegq_f64(l));
  d = vmulq_f64(sg, vdivq_f64(vbslq_f64(neg, one, u), vaddq_f64(one, u)));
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
#endif
  for (; i < n; ++i) lp_d_scalar<Tables>(yt[i], d[i], sign[i], lp[i], d[i]);
  return outside;
}

}  // namespace fglm
}  // namespace stanli

#endif
