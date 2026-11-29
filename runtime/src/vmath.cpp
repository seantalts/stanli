// exp and log after the scalar math/scalar/ha/exp.c and log.c of ARM
// Optimized Routines (Szabolcs Nagy's algorithms, also in glibc 2.28 and
// later; MIT licence, see vmath_tables.hpp). Each function is written once
// over a set of operations and compiled at 1 lane and, with NEON or SSE2, at
// 2 lanes. Every form gives the same bits: the packet paths below compute
// what AOR's scalar code computes, lane by lane, and test_vmath checks it.
//
// No product is fused into a later add. Every multiply and add is its own
// function, so clang's default contraction, which works within one
// expression, has nothing to fuse; and CMake compiles this file with
// -ffp-contract=off for compilers that fuse across statements, such as GCC.
// test_vmath's known-answer hash changes if a compiler fuses anyway.
#include <stanli/vmath.hpp>

#include "vmath_tables.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// STANLI_VMATH_NO_SIMD builds only the 1-lane form, as on targets without
// NEON or SSE2 (WebAssembly among them), so that the tests can run it.
#if !defined(STANLI_VMATH_NO_SIMD) && defined(__aarch64__) && \
    defined(__ARM_NEON)
#define STANLI_VMATH_NEON 1
#include <arm_neon.h>
#elif !defined(STANLI_VMATH_NO_SIMD) && defined(__x86_64__)
#define STANLI_VMATH_SSE2 1
#include <immintrin.h>
#endif

// The rare paths stay out of line, so that the hot loop keeps its constants
// in registers.
#define STANLI_VMATH_COLD __attribute__((noinline))

namespace stanli::vmath {
namespace {

using namespace tables;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

uint64_t as_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
double as_double(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// ---- operations ------------------------------------------------------------
// mul_add(a, b, c) is a * b + c with two roundings.
struct S1 {
  using P = double;
  using U = uint64_t;
  using M = bool;
  static P set(double v) { return v; }
  static U setu(uint64_t v) { return v; }
  static P load(const double* p) { return *p; }
  static void store(double* p, P v) { *p = v; }
  static P add(P a, P b) { return a + b; }
  static P sub(P a, P b) { return a - b; }
  static P mul(P a, P b) { return a * b; }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) { return std::fabs(a); }
  static U asU(P a) { return as_bits(a); }
  static P asP(U a) { return as_double(a); }
  static U addu(U a, U b) { return a + b; }
  static U subu(U a, U b) { return a - b; }
  static U andu(U a, U b) { return a & b; }
  static U oru(U a, U b) { return a | b; }
  static U xoru(U a, U b) { return a ^ b; }
  template <int K>
  static U shr(U a) {
    return a >> K;
  }
  template <int K>
  static U shl(U a) {
    return a << K;
  }
  static M lt(P a, P b) { return a < b; }
  static M le(P a, P b) { return a <= b; }
  static M eq(P a, P b) { return a == b; }
  static M ngt(P a, P b) { return !(a > b); }
  static M both(M a, M b) { return a && b; }
  static P sel(M m, P a, P b) { return m ? a : b; }
  static bool all(M m) { return m; }
  static bool any(M m) { return m; }
  // a = base[2 i], b = base[2 i + 1], for i < 128.
  static void pair(const double* base, U i, P& a, P& b) {
    a = base[2 * i];
    b = base[2 * i + 1];
  }
};

#if defined(STANLI_VMATH_NEON)
struct V2 {
  static constexpr int W = 2;
  using P = float64x2_t;
  using U = uint64x2_t;
  using M = uint64x2_t;
  static P set(double v) { return vdupq_n_f64(v); }
  static U setu(uint64_t v) { return vdupq_n_u64(v); }
  static P load(const double* p) { return vld1q_f64(p); }
  static void store(double* p, P v) { vst1q_f64(p, v); }
  static P add(P a, P b) { return vaddq_f64(a, b); }
  static P sub(P a, P b) { return vsubq_f64(a, b); }
  static P mul(P a, P b) { return vmulq_f64(a, b); }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) { return vabsq_f64(a); }
  static U asU(P a) { return vreinterpretq_u64_f64(a); }
  static P asP(U a) { return vreinterpretq_f64_u64(a); }
  static U addu(U a, U b) { return vaddq_u64(a, b); }
  static U subu(U a, U b) { return vsubq_u64(a, b); }
  static U andu(U a, U b) { return vandq_u64(a, b); }
  static U oru(U a, U b) { return vorrq_u64(a, b); }
  static U xoru(U a, U b) { return veorq_u64(a, b); }
  template <int K>
  static U shr(U a) {
    return vshrq_n_u64(a, K);
  }
  template <int K>
  static U shl(U a) {
    return vshlq_n_u64(a, K);
  }
  static M lt(P a, P b) { return vcltq_f64(a, b); }
  static M le(P a, P b) { return vcleq_f64(a, b); }
  static M eq(P a, P b) { return vceqq_f64(a, b); }
  static M ngt(P a, P b) {
    return vreinterpretq_u64_u32(
        vmvnq_u32(vreinterpretq_u32_u64(vcgtq_f64(a, b))));
  }
  static M both(M a, M b) { return vandq_u64(a, b); }
  static P sel(M m, P a, P b) { return vbslq_f64(m, a, b); }
  static bool all(M m) {
    return vminvq_u32(vreinterpretq_u32_u64(m)) == 0xffffffffu;
  }
  static bool any(M m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0; }
  static void pair(const double* base, U i, P& a, P& b) {
    const float64x2_t l0 = vld1q_f64(base + 2 * vgetq_lane_u64(i, 0));
    const float64x2_t l1 = vld1q_f64(base + 2 * vgetq_lane_u64(i, 1));
    a = vzip1q_f64(l0, l1);
    b = vzip2q_f64(l0, l1);
  }
};
#elif defined(STANLI_VMATH_SSE2)
struct V2 {
  static constexpr int W = 2;
  using P = __m128d;
  using U = __m128i;
  using M = __m128d;
  static P set(double v) { return _mm_set1_pd(v); }
  static U setu(uint64_t v) { return _mm_set1_epi64x((long long)v); }
  static P load(const double* p) { return _mm_loadu_pd(p); }
  static void store(double* p, P v) { _mm_storeu_pd(p, v); }
  static P add(P a, P b) { return _mm_add_pd(a, b); }
  static P sub(P a, P b) { return _mm_sub_pd(a, b); }
  static P mul(P a, P b) { return _mm_mul_pd(a, b); }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) {
    return _mm_and_pd(a,
                      _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffll)));
  }
  static U asU(P a) { return _mm_castpd_si128(a); }
  static P asP(U a) { return _mm_castsi128_pd(a); }
  static U addu(U a, U b) { return _mm_add_epi64(a, b); }
  static U subu(U a, U b) { return _mm_sub_epi64(a, b); }
  static U andu(U a, U b) { return _mm_and_si128(a, b); }
  static U oru(U a, U b) { return _mm_or_si128(a, b); }
  static U xoru(U a, U b) { return _mm_xor_si128(a, b); }
  template <int K>
  static U shr(U a) {
    return _mm_srli_epi64(a, K);
  }
  template <int K>
  static U shl(U a) {
    return _mm_slli_epi64(a, K);
  }
  static M lt(P a, P b) { return _mm_cmplt_pd(a, b); }
  static M le(P a, P b) { return _mm_cmple_pd(a, b); }
  static M eq(P a, P b) { return _mm_cmpeq_pd(a, b); }
  static M ngt(P a, P b) { return _mm_cmpngt_pd(a, b); }
  static M both(M a, M b) { return _mm_and_pd(a, b); }
  static P sel(M m, P a, P b) {
    return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b));
  }
  static bool all(M m) { return _mm_movemask_pd(m) == 3; }
  static bool any(M m) { return _mm_movemask_pd(m) != 0; }
  static void pair(const double* base, U i, P& a, P& b) {
    const long long i0 = _mm_cvtsi128_si64(i);
    const long long i1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(i, i));
    const __m128d l0 = _mm_load_pd(base + 2 * i0);
    const __m128d l1 = _mm_load_pd(base + 2 * i1);
    a = _mm_unpacklo_pd(l0, l1);
    b = _mm_unpackhi_pd(l0, l1);
  }
};
#endif

// ---- exp -------------------------------------------------------------------
// exp(x) = 2^(k/N) exp(r), N = 128, with ki = round(x N / ln2), k = ki >> 7
// and |r| <= ln2 / 256.
//
// AOR computes most results in one step, scale + scale * tmp with
// scale = 2^(ki/N), and the rest in two steps (its specialcase). The one
// step gives the two-step bits when -123776.5 < z = x N / ln2 < 131071.5:
// * z < 131071.5 means k <= 1023, so scale is finite. Up there scale * tmp
//   is never subnormal, so the product and the sum round as they do in the
//   two-step form, and a sum that overflows gives inf in both.
// * z > -123776.5 means k >= -967, so scale >= 2^-967. When scale * tmp is
//   normal, the two-step form computes the same products scaled by 2^1022,
//   exactly. When it is subnormal, |scale * tmp| < 2^-1022 is below a
//   quarter of ulp(scale) >= 2^-1019, so both forms round the sum to scale.
//   A normal result (k >= -1021) is not enough: below k = -967 the one step
//   rounds a subnormal scale * tmp to a multiple of 2^-1074 before the add,
//   and that double rounding can differ from the two-step form.
//
// The bounds are tested on x, which needs no multiply, so a subnormal x
// never reaches a multiply (a microcode assist on Intel CPUs) in the hot
// path. Rounding is monotone, so x <= kExpXHi exactly when z < 131071.5,
// and so on.
constexpr double kExpXHi = 0x1.62e3d73697a3p+9;    // 709.78000528720986
constexpr double kExpXLo = -0x1.4f2354fd98bf3p+9;  // -670.27603120764104
// The two-step form without AOR's correction for subnormal results gives
// AOR's bits for k >= -1021, where the scaled y >= 2 * (1 - 2^-8) > 1 and
// the correction is never taken, and up to |x| < 1024.
constexpr double kExpXMedHi = 0x1.ffbcd12f288b1p+9;   // 1023.4751337955441
constexpr double kExpXMedLo = -0x1.61da5d84bbe02p+9;  // -707.70597895787819
// For |x| below this, exp(x) is 1 + x rounded, which is 1.
constexpr double kExpTiny = 0x1p-54;

// The main path from z = kExpInvLn2N * x: tmp, the bits of scale, and kd,
// which is ki as a double.
template <class O>
void exp_parts(typename O::P x, typename O::P z, typename O::P& tmp,
               typename O::U& sbits, typename O::P& kd) {
  using P = typename O::P;
  using U = typename O::U;
  kd = O::add(z, O::set(kExpShift));
  const U ki = O::asU(kd);
  kd = O::sub(kd, O::set(kExpShift));
  P r = O::mul_add(kd, O::set(kExpNegLn2hiN), x);
  r = O::mul_add(kd, O::set(kExpNegLn2loN), r);
  const U idx = O::andu(ki, O::setu(127));
  const U top = O::template shl<45>(ki);
  P tail, sb;
  O::pair(kExpTab, idx, tail, sb);
  const P r2 = O::mul(r, r);
  // tmp = tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5)
  const P p23 = O::mul_add(r, O::set(kExpC[1]), O::set(kExpC[0]));
  const P p45 = O::mul_add(r, O::set(kExpC[3]), O::set(kExpC[2]));
  tmp = O::add(tail, r);
  tmp = O::mul_add(r2, p23, tmp);
  tmp = O::mul_add(O::mul(r2, r2), p45, tmp);
  sbits = O::addu(O::asU(sb), top);
}

// The one-step result scale + scale * tmp.
template <class O>
typename O::P exp_one_step(typename O::P x) {
  typename O::P tmp, kd;
  typename O::U sbits;
  exp_parts<O>(x, O::mul(O::set(kExpInvLn2N), x), tmp, sbits, kd);
  const typename O::P scale = O::asP(sbits);
  return O::mul_add(scale, tmp, scale);
}

// exp(x) for |x| >= 1024, inf and NaN, as AOR returns it (without errno).
double exp_huge(double x) {
  if (std::isnan(x)) return 1.0 + x;
  if (x < 0) return 0.0;
  return kInf;
}

// 2^-1022 * y for y in [0, 1] that is a multiple of 2^-52, built with
// integer operations: the bits of the multiply, without a subnormal
// floating-point result (another microcode assist on Intel CPUs).
template <class O>
typename O::P scale_down_subnormal(typename O::P y) {
  const typename O::P t = O::add(O::mul(y, O::set(0x1p52)), O::set(0x1p52));
  return O::asP(O::subu(O::asU(t), O::setu(0x4330000000000000ull)));
}

// AOR's two-step specialcase on every lane, in packet arithmetic. Every lane
// must have |x| < 1024. kd >= 0 is AOR's test (ki & 0x80000000) == 0.
template <class O>
typename O::P exp_two_step(typename O::P tmp, typename O::U sbits,
                           typename O::P kd) {
  using P = typename O::P;
  const auto pos = O::le(O::set(0.0), kd);
  const P sp = O::asP(O::subu(sbits, O::setu(1009ull << 52)));
  if (O::all(pos)) return O::mul(O::set(0x1p1009), O::mul_add(sp, tmp, sp));
  const P sn = O::asP(O::addu(sbits, O::setu(1022ull << 52)));
  const P s = O::sel(pos, sp, sn);
  const P y = O::mul_add(s, tmp, s);
  // Positive lanes have y >= 2^14, so only negative lanes can be small.
  const auto small = O::lt(y, O::set(1.0));
  P r = O::sel(pos, O::mul(O::set(0x1p1009), O::sel(pos, y, O::set(1.0))),
               O::mul(O::set(0x1p-1022), O::sel(small, O::set(1.0), y)));
  if (O::any(small)) {
    // AOR's correction against double rounding of a subnormal result.
    P lo = O::mul_add(s, tmp, O::sub(s, y));
    const P hi = O::add(O::set(1.0), y);
    lo = O::add(O::add(O::sub(O::set(1.0), hi), y), lo);
    P y2 = O::sub(O::add(hi, lo), O::set(1.0));
    y2 = O::sel(O::eq(y2, O::set(0.0)), O::set(0.0), y2);
    r = O::sel(small, scale_down_subnormal<O>(O::sel(small, y2, O::set(0.0))),
               r);
  }
  return r;
}

// Packets whose lanes all have kExpXMedLo <= x <= kExpXMedHi and
// |x| >= 2^-54: the one step on the lanes in fast, the two-step form without
// the correction on the others. The two-step form is not used on fast lanes:
// for 0 <= k < 42 its s * tmp, with s = scale * 2^-1009, can be subnormal,
// and that double rounding can differ from the one step.
template <class O>
typename O::P exp_medium(typename O::P x, typename O::M fast) {
  using P = typename O::P;
  using U = typename O::U;
  P tmp, kd;
  U sbits;
  exp_parts<O>(x, O::mul(O::set(kExpInvLn2N), x), tmp, sbits, kd);
  const P scale = O::sel(fast, O::asP(sbits), O::set(1.0));
  const P single = O::mul_add(scale, tmp, scale);
  const auto pos = O::le(O::set(0.0), kd);
  const P s = O::sel(pos, O::asP(O::subu(sbits, O::setu(1009ull << 52))),
                     O::asP(O::addu(sbits, O::setu(1022ull << 52))));
  const P two = O::mul(O::sel(pos, O::set(0x1p1009), O::set(0x1p-1022)),
                       O::mul_add(s, tmp, s));
  return O::sel(fast, single, two);
}

template <class O>
typename O::M exp_fast_lanes(typename O::P x) {
  return O::both(O::both(O::le(O::set(kExpXLo), x), O::le(x, O::set(kExpXHi))),
                 O::le(O::set(kExpTiny), O::abs(x)));
}

template <class O>
typename O::M exp_medium_lanes(typename O::P x) {
  return O::both(
      O::both(O::le(O::set(kExpXMedLo), x), O::le(x, O::set(kExpXMedHi))),
      O::le(O::set(kExpTiny), O::abs(x)));
}

// One value outside the one-step range: AOR's specialcase.
STANLI_VMATH_COLD double exp_special(double x) {
  if (!(std::fabs(x) < 1024.0)) return exp_huge(x);
  double tmp, kd;
  uint64_t sbits;
  exp_parts<S1>(x, S1::mul(kExpInvLn2N, x), tmp, sbits, kd);
  if (kd >= 0) {
    const double scale = as_double(sbits - (1009ull << 52));
    return S1::mul(0x1p1009, S1::mul_add(scale, tmp, scale));
  }
  const double scale = as_double(sbits + (1022ull << 52));
  double y = S1::mul_add(scale, tmp, scale);
  if (y < 1.0) {
    double lo = S1::mul_add(scale, tmp, scale - y);
    const double hi = 1.0 + y;
    lo = 1.0 - hi + y + lo;
    y = (hi + lo) - 1.0;
    if (y == 0.0) y = 0.0;
    return scale_down_subnormal<S1>(y);
  }
  return S1::mul(0x1p-1022, y);
}

// One branch on the fast path: the three tests are combined without short
// circuits, and none of them multiplies.
double exp_one(double x) {
  const double ax = std::fabs(x);
  if ((x >= kExpXLo) & (x <= kExpXHi) & (ax >= kExpTiny))
    return exp_one_step<S1>(x);
  if (ax < kExpTiny) return 1.0;
  return exp_special(x);
}

// Packets with a lane outside the medium range. Every lane is computed in
// packet arithmetic; only lanes with |x| >= 1024, inf or NaN go to scalar
// code.
template <class O>
STANLI_VMATH_COLD typename O::P exp_rare(typename O::P x) {
  using P = typename O::P;
  using U = typename O::U;
  const P ax = O::abs(x);
  const auto tiny = O::lt(ax, O::set(kExpTiny));
  if (O::all(tiny)) return O::set(1.0);
  const auto in_range = O::lt(ax, O::set(1024.0));
  // Tiny lanes, and lanes outside (-1024, 1024), compute exp(0) = 1, so
  // that no lane works on garbage or on subnormal numbers. For tiny x, 1 is
  // 1 + x rounded, as in AOR.
  const P xs = O::sel(tiny, O::set(0.0), O::sel(in_range, x, O::set(0.0)));
  const P z = O::mul(O::set(kExpInvLn2N), xs);
  const auto fast =
      O::both(O::lt(z, O::set(131071.5)), O::lt(O::set(-123776.5), z));
  P tmp, kd;
  U sbits;
  exp_parts<O>(xs, z, tmp, sbits, kd);
  // Lanes outside the fast range never touch their one-step scale, whose
  // bits can be subnormal there.
  const P scale = O::sel(fast, O::asP(sbits), O::set(1.0));
  P y = O::mul_add(scale, tmp, scale);
  if (!O::all(fast)) y = O::sel(fast, y, exp_two_step<O>(tmp, sbits, kd));
  if (!O::all(in_range)) {
    double xv[O::W], yv[O::W];
    O::store(xv, x);
    O::store(yv, y);
    for (int j = 0; j < O::W; ++j)
      if (!(std::fabs(xv[j]) < 1024.0)) yv[j] = exp_huge(xv[j]);
    y = O::load(yv);
  }
  return y;
}

// Packets whose lanes are all in the one-step range take it; packets whose
// lanes all have a normal result (or overflow) take exp_medium; the rest
// (tiny or subnormal x, subnormal results, |x| > 1023.47, inf, NaN) go to
// exp_rare.
template <class O>
typename O::P exp_packet(typename O::P x) {
  const typename O::M fast = exp_fast_lanes<O>(x);
  if (O::all(fast)) return exp_one_step<O>(x);
  if (O::all(exp_medium_lanes<O>(x))) return exp_medium<O>(x, fast);
  return exp_rare<O>(x);
}

// ---- log -------------------------------------------------------------------
constexpr uint64_t kLogOff = 0x3fe6000000000000ull;
// AOR's near-1 interval, where a polynomial in x - 1 is used.
constexpr double kNear1Lo = 1.0 - 0x1p-4;
constexpr double kNear1Hi = 1.0 + 0x1.09p-4;

template <class O>
typename O::P log_near1(typename O::P x) {
  using P = typename O::P;
  const P r = O::sub(x, O::set(1.0));
  const P r2 = O::mul(r, r);
  const P r3 = O::mul(r, r2);
  P i3 = O::mul_add(r, O::set(kLogB[8]), O::set(kLogB[7]));
  i3 = O::mul_add(r2, O::set(kLogB[9]), i3);
  i3 = O::mul_add(r3, O::set(kLogB[10]), i3);
  P i2 = O::mul_add(r, O::set(kLogB[5]), O::set(kLogB[4]));
  i2 = O::mul_add(r2, O::set(kLogB[6]), i2);
  i2 = O::mul_add(r3, i3, i2);
  P i1 = O::mul_add(r, O::set(kLogB[2]), O::set(kLogB[1]));
  i1 = O::mul_add(r2, O::set(kLogB[3]), i1);
  i1 = O::mul_add(r3, i2, i1);
  P y = O::mul(r3, i1);
  // B[0] r^2 in two parts, with rhi = r rounded to 26 bits.
  P w = O::mul(r, O::set(0x1p27));
  const P rhi = O::sub(O::add(r, w), w);
  const P rlo = O::sub(r, rhi);
  w = O::mul(O::mul(rhi, rhi), O::set(kLogB[0]));
  const P hi = O::add(r, w);
  P lo = O::add(O::sub(r, hi), w);
  lo = O::mul_add(O::mul(O::set(kLogB[0]), rlo), O::add(rhi, r), lo);
  y = O::add(y, lo);
  return O::add(y, hi);
}

// log(x) from the bits ix of a normal positive finite x, or of a subnormal
// x normalized as AOR does, outside the near-1 interval.
template <class O>
typename O::P log_main(typename O::U ix) {
  using P = typename O::P;
  using U = typename O::U;
  const U tmp = O::subu(ix, O::setu(kLogOff));
  const U i = O::andu(O::template shr<45>(tmp), O::setu(127));
  const U iz = O::subu(ix, O::andu(tmp, O::setu(0xfffull << 52)));
  P invc, logc, chi, clo;
  O::pair(kLogTab, i, invc, logc);
  O::pair(kLogTab2, i, chi, clo);
  const P z = O::asP(iz);
  // AOR's form for targets without fused multiply-add.
  const P r = O::mul(O::sub(O::sub(z, chi), clo), invc);
  // k = (int64_t)tmp >> 52, exactly, without 64-bit arithmetic shifts or
  // integer conversion: (2^52 + k + 2048) - (2^52 + 2048).
  const U kb = O::oru(O::xoru(O::template shr<52>(tmp), O::setu(0x800)),
                      O::setu(0x4330000000000000ull));
  const P kd = O::sub(O::asP(kb), O::set(0x1p52 + 2048.0));
  const P w = O::mul_add(kd, O::set(kLogLn2hi), logc);
  const P hi = O::add(w, r);
  const P lo = O::mul_add(kd, O::set(kLogLn2lo), O::add(O::sub(w, hi), r));
  const P r2 = O::mul(r, r);
  const P q = O::mul_add(r2, O::mul_add(r, O::set(kLogA[4]), O::set(kLogA[3])),
                         O::mul_add(r, O::set(kLogA[2]), O::set(kLogA[1])));
  P y = O::mul_add(r2, O::set(kLogA[0]), lo);
  y = O::mul_add(O::mul(r, r2), q, y);
  return O::add(y, hi);
}

// The bits that AOR's log works on for a subnormal x: those of x * 2^52
// minus 52 << 52. x * 2^52 = m * 2^-1022 for the integer significand m, so
// the bits are those of the double m minus 1074 << 52. m comes from integer
// operations and one exact subtraction, without subnormal arithmetic.
template <class O>
typename O::U log_subnormal_bits(typename O::U ix) {
  const typename O::P m = O::sub(
      O::asP(O::oru(ix, O::setu(0x4330000000000000ull))), O::set(0x1p52));
  return O::subu(O::asU(m), O::setu(1074ull << 52));
}

double log_one(double x) {
  if (x >= kNear1Lo && x < kNear1Hi) return log_near1<S1>(x);
  uint64_t ix = as_bits(x);
  if (!(x >= 0x1p-1022 && x <= kMax)) {
    if (x == 0) return -kInf;
    if (x == kInf) return x;
    if (!(x > 0)) return kNaN;
    ix = log_subnormal_bits<S1>(ix);
  }
  return log_main<S1>(ix);
}

// Packets with a lane that is not a normal positive finite number: every
// lane in packet arithmetic, with zero, negative numbers, inf and NaN
// selected in at the end.
template <class O>
STANLI_VMATH_COLD typename O::P log_rare(typename O::P x, typename O::M near1) {
  using P = typename O::P;
  using U = typename O::U;
  const auto normal =
      O::both(O::le(O::set(0x1p-1022), x), O::le(x, O::set(kMax)));
  const auto subnormal =
      O::both(O::lt(O::set(0.0), x), O::lt(x, O::set(0x1p-1022)));
  const U ix = O::asU(x);
  const P bits = O::sel(subnormal, O::asP(log_subnormal_bits<O>(ix)),
                        O::sel(normal, x, O::set(2.0)));
  P y = log_main<O>(O::asU(bits));
  if (O::any(near1)) y = O::sel(near1, log_near1<O>(x), y);
  y = O::sel(O::ngt(x, O::set(0.0)), O::set(kNaN), y);
  y = O::sel(O::eq(x, O::set(0.0)), O::set(-kInf), y);
  y = O::sel(O::eq(x, O::set(kInf)), O::set(kInf), y);
  return y;
}

// A packet that is all in the near-1 interval computes only that
// polynomial; otherwise the main path, with the near-1 lanes selected in.
template <class O>
typename O::P log_packet(typename O::P x) {
  using P = typename O::P;
  const auto near1 =
      O::both(O::le(O::set(kNear1Lo), x), O::lt(x, O::set(kNear1Hi)));
  if (O::all(near1)) return log_near1<O>(x);
  // The test comes after the main path, which is faster for ordinary
  // packets than testing first.
  P y = log_main<O>(O::asU(x));
  if (O::any(near1)) y = O::sel(near1, log_near1<O>(x), y);
  const auto normal =
      O::both(O::le(O::set(0x1p-1022), x), O::le(x, O::set(kMax)));
  if (!O::all(normal)) return log_rare<O>(x, near1);
  return y;
}

// ---- spans
// ------------------------------------------------------------------- The tail,
// when n is not a multiple of the width, uses the 1-lane form, which gives the
// same bits.
template <class O, class F, class F1>
void span(const double* x, double* y, std::size_t n, F packet, F1 one) {
  std::size_t i = 0;
  for (; i + O::W <= n; i += O::W) O::store(y + i, packet(O::load(x + i)));
  for (; i < n; ++i) y[i] = one(x[i]);
}

void exp_w1(const double* x, double* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = exp_one(x[i]);
}
void log_w1(const double* x, double* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = log_one(x[i]);
}

#if defined(STANLI_VMATH_NEON) || defined(STANLI_VMATH_SSE2)
constexpr bool kHave2 = true;
void exp_w2(const double* x, double* y, std::size_t n) {
  span<V2>(x, y, n, exp_packet<V2>, exp_one);
}
void log_w2(const double* x, double* y, std::size_t n) {
  span<V2>(x, y, n, log_packet<V2>, log_one);
}
#else
constexpr bool kHave2 = false;
void exp_w2(const double* x, double* y, std::size_t n) { exp_w1(x, y, n); }
void log_w2(const double* x, double* y, std::size_t n) { log_w1(x, y, n); }
#endif

}  // namespace

double exp(double x) { return exp_one(x); }
double log(double x) { return log_one(x); }

void exp(const double* x, double* y, std::size_t n) { exp_w2(x, y, n); }
void log(const double* x, double* y, std::size_t n) { log_w2(x, y, n); }

bool exp_lanes(int width, const double* x, double* y, std::size_t n) {
  if (width == 1)
    exp_w1(x, y, n);
  else if (width == 2 && kHave2)
    exp_w2(x, y, n);
  else
    return false;
  return true;
}

bool log_lanes(int width, const double* x, double* y, std::size_t n) {
  if (width == 1)
    log_w1(x, y, n);
  else if (width == 2 && kHave2)
    log_w2(x, y, n);
  else
    return false;
  return true;
}

int lanes() { return kHave2 ? 2 : 1; }

}  // namespace stanli::vmath
