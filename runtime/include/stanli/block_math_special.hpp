// Branch-free lanes of special functions for the 64-lane block helpers of
// block_math.hpp: erfc, the slope of its pullback, and lgamma for positive
// arguments. Each lane is a
// scalar function of plain double arithmetic, so a loop over a block
// vectorizes to NEON, SSE2 or WASM SIMD128 without intrinsics, and a lane
// has the same bits whichever loop computes it.
//
// Standard library only (no Eigen, Boost or Stan Math), like
// block_math_prim.hpp.
#ifndef STANLI_BLOCK_MATH_SPECIAL_HPP
#define STANLI_BLOCK_MATH_SPECIAL_HPP

#include <stanli/block_math_prim.hpp>

#include <cmath>
#include <cstdint>

namespace stanli {
namespace block_math {

// exp(hi + lo) * 2^bias for hi + lo in about [-745 - 0.69 bias, 700 -
// 0.69 bias], with |lo| < 1 the low part of an argument that a double cannot
// hold: exp_tab with lo added to the reduced argument. hi - k * kExpTabHi is
// exact when hi is a multiple of 2^-40 (as the callers' hi are), so the
// argument keeps about 2^-60 relative accuracy and the result is within 1 ULP
// before the scaling. A bias lets a result that would underflow keep its
// bits until the caller scales it back by 2^-bias, once.
template <int bias>
STANLI_BLOCK_ALWAYS_INLINE double exp_tab_dd(double hi, double lo) noexcept {
  const double z = (hi + lo) * kExpInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = (hi - kd * kExpTabHi) + (lo - kd * kExpTabLo);
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s =
      bits_double(e.sbits + (ki << 45) + (static_cast<uint64_t>(bias) << 52));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, kExpC3, kExpC2) +
                   (r2 * r2) * madd(r, kExpC5, kExpC4);
  return madd(s, p, s);
}

// ---------------------------------------------------------------------------
// erfc
//
// fdlibm's s_erf.c (FreeBSD msun; coefficients from there), in its four
// regions of a = |x|:
//   near  a < 0.84375:     erfc = 1 - (x + x R0(x^2)), or for x >= 1/4
//                          0.5 - (x - 0.5 + x R0(x^2));
//         a < 1.25:        (1 - erx) - R1(a - 1), or 1 + (erx + R1) for x < 0;
//   far   a < 1/0.35:      exp(-z^2 - 0.5625 + (z - a)(z + a) + R2(1/a^2)) / a,
//         a >= 1/0.35:     the same with R3, and 2 minus it for x < 0,
// where each R is a ratio of polynomials and z is a with its low 32 bits
// cleared, so z^2 is exact. Each half evaluates one ratio with
// coefficients chosen per lane (the shorter polynomial padded with zeros,
// which Horner's rule passes through exactly). Where fdlibm takes two
// exponentials, the far half takes exp_tab_dd of the exact
// -z^2 - 0.5625 plus the rest, biased by 2^600 so that the subnormal
// results near a = 27 come out of the same arithmetic; a is clamped at
// 27.5, past which erfc rounds to 0 (or 2), and NaN passes through. So the
// lanes need no libm call: every double takes this arithmetic.
//
// Accuracy against 120-bit mpmath (test_block_math_ulp.cpp): within 2 ULP
// for x > 0 and 1 ULP for x < 0, where Apple's libm erfc reaches 6.
// ---------------------------------------------------------------------------

using veclift::math_tables::kErfcClamp;
using veclift::math_tables::kErfcErx;
using veclift::math_tables::kErfcExpBias;
using veclift::math_tables::kErfcExpUnscale;
using veclift::math_tables::kErfcFarD2;
using veclift::math_tables::kErfcFarD3;
using veclift::math_tables::kErfcFarN2;
using veclift::math_tables::kErfcFarN3;
using veclift::math_tables::kErfcHiOff;
using veclift::math_tables::kErfcNearD0;
using veclift::math_tables::kErfcNearD1;
using veclift::math_tables::kErfcNearMax;
using veclift::math_tables::kErfcNearN0;
using veclift::math_tables::kErfcNearN1;
using veclift::math_tables::kErfcR0Thresh;
using veclift::math_tables::kErfcR2Thresh;

STANLI_BLOCK_ALWAYS_INLINE double erfc_sel(bool c, double a, double b) {
  return c ? a : b;
}

// erfc(x) for |x| < kErfcNearMax.
STANLI_BLOCK_ALWAYS_INLINE double erfc_near(double x) noexcept {
  const double a = std::fabs(x);
  const bool r0 = a < kErfcR0Thresh;
  const double v = r0 ? x * x : a - 1.0;
  // pp0..pp4 / 1 + qq1..qq5 for r0, pa0..pa6 / 1 + qa1..qa6 otherwise.
  const double n6 = erfc_sel(r0, kErfcNearN0[6], kErfcNearN1[6]);
  const double n5 = erfc_sel(r0, kErfcNearN0[5], kErfcNearN1[5]);
  const double n4 = erfc_sel(r0, kErfcNearN0[4], kErfcNearN1[4]);
  const double n3 = erfc_sel(r0, kErfcNearN0[3], kErfcNearN1[3]);
  const double n2 = erfc_sel(r0, kErfcNearN0[2], kErfcNearN1[2]);
  const double n1 = erfc_sel(r0, kErfcNearN0[1], kErfcNearN1[1]);
  const double n0 = erfc_sel(r0, kErfcNearN0[0], kErfcNearN1[0]);
  const double d6 = erfc_sel(r0, kErfcNearD0[5], kErfcNearD1[5]);
  const double d5 = erfc_sel(r0, kErfcNearD0[4], kErfcNearD1[4]);
  const double d4 = erfc_sel(r0, kErfcNearD0[3], kErfcNearD1[3]);
  const double d3 = erfc_sel(r0, kErfcNearD0[2], kErfcNearD1[2]);
  const double d2 = erfc_sel(r0, kErfcNearD0[1], kErfcNearD1[1]);
  const double d1 = erfc_sel(r0, kErfcNearD0[0], kErfcNearD1[0]);
  const double p = madd(
      v, madd(v, madd(v, madd(v, madd(v, madd(v, n6, n5), n4), n3), n2), n1),
      n0);
  const double q = madd(
      v, madd(v, madd(v, madd(v, madd(v, madd(v, d6, d5), d4), d3), d2), d1),
      1.0);
  const double y = p / q;
  const double xy = x * y;
  const double e0 = x < 0.25 ? 1.0 - (x + xy) : 0.5 - ((x - 0.5) + xy);
  const double e1 = x > 0.0 ? (1.0 - kErfcErx) - y : 1.0 + (kErfcErx + y);
  return r0 ? e0 : e1;
}

// erfc(x) for |x| >= kErfcNearMax, infinities and NaN included.
STANLI_BLOCK_ALWAYS_INLINE double erfc_far(double x) noexcept {
  const double a0 = std::fabs(x);
  const double a = a0 < kErfcClamp ? a0 : kErfcClamp;  // NaN takes 27.5 too
  const bool r2 = a < kErfcR2Thresh;  // 1/0.35 (fdlibm: 0x4006db6d)
  const double s = 1.0 / (a * a);
  // ra0..ra7 / 1 + sa1..sa8 for r2, rb0..rb6 / 1 + sb1..sb7 otherwise.
  const double n7 = erfc_sel(r2, kErfcFarN2[7], kErfcFarN3[7]);
  const double n6 = erfc_sel(r2, kErfcFarN2[6], kErfcFarN3[6]);
  const double n5 = erfc_sel(r2, kErfcFarN2[5], kErfcFarN3[5]);
  const double n4 = erfc_sel(r2, kErfcFarN2[4], kErfcFarN3[4]);
  const double n3 = erfc_sel(r2, kErfcFarN2[3], kErfcFarN3[3]);
  const double n2 = erfc_sel(r2, kErfcFarN2[2], kErfcFarN3[2]);
  const double n1 = erfc_sel(r2, kErfcFarN2[1], kErfcFarN3[1]);
  const double n0 = erfc_sel(r2, kErfcFarN2[0], kErfcFarN3[0]);
  const double d8 = erfc_sel(r2, kErfcFarD2[7], kErfcFarD3[7]);
  const double d7 = erfc_sel(r2, kErfcFarD2[6], kErfcFarD3[6]);
  const double d6 = erfc_sel(r2, kErfcFarD2[5], kErfcFarD3[5]);
  const double d5 = erfc_sel(r2, kErfcFarD2[4], kErfcFarD3[4]);
  const double d4 = erfc_sel(r2, kErfcFarD2[3], kErfcFarD3[3]);
  const double d3 = erfc_sel(r2, kErfcFarD2[2], kErfcFarD3[2]);
  const double d2 = erfc_sel(r2, kErfcFarD2[1], kErfcFarD3[1]);
  const double d1 = erfc_sel(r2, kErfcFarD2[0], kErfcFarD3[0]);
  const double r = madd(
      s,
      madd(s,
           madd(s, madd(s, madd(s, madd(s, madd(s, n7, n6), n5), n4), n3), n2),
           n1),
      n0);
  const double q = madd(
      s,
      madd(s,
           madd(s,
                madd(s, madd(s, madd(s, madd(s, madd(s, d8, d7), d6), d5), d4),
                     d3),
                d2),
           d1),
      1.0);
  const double z = bits_double(double_bits(a) & 0xFFFFFFFF00000000ULL);
  const double hi = -(z * z) - kErfcHiOff;
  const double lo = (z - a) * (z + a) + r / q;
  const double e = (exp_tab_dd<kErfcExpBias>(hi, lo) / a) * kErfcExpUnscale;
  const double y = x > 0.0 ? e : 2.0 - e;
  return x == x ? y : x;
}

// Whether erfc_scalar / erfc_slope_scalar / block_erfc / block_erfc_slope run
// the rational lanes below. On baseline x86-64 (SSE2 without AVX2), libm's
// erfc and exp (IFUNC AVX2+FMA on Linux glibc) are faster than SSE2-emulated
// lanes, so baseline x86-64 builds call libm. Builds for AVX2, arm64 and WASM
// run the lanes.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__)
inline constexpr bool kBlockErfcLanes = false;
#else
inline constexpr bool kBlockErfcLanes = true;
#endif

// erfc(x) for every double.
STANLI_BLOCK_ALWAYS_INLINE double erfc_lane(double x) noexcept {
  return std::fabs(x) < kErfcNearMax ? erfc_near(x) : erfc_far(x);
}

// Scalar erfc(x): uses erfc_lane where faster than libm, std::erfc on baseline
// x86-64.
STANLI_BLOCK_ALWAYS_INLINE double erfc_scalar(double x) noexcept {
  if constexpr (kBlockErfcLanes)
    return erfc_lane(x);
  else
    return std::erfc(x);
}

// The slope of erfc, -2/sqrt(pi) exp(-x^2), for every double: x^2 split
// into its double and its rounding error (Veltkamp-Dekker, exact without an
// FMA), so exp_tab_dd takes the exact -x^2; biased by 2^600 so subnormal
// slopes keep their bits; -0.0 past |x| = 27.5, NaN for NaN.
STANLI_BLOCK_ALWAYS_INLINE double erfc_slope_lane(double x) noexcept {
  constexpr double kNegTwoOverSqrtPi = -1.1283791670955125738961589031215452;
  const double a0 = std::fabs(x);
  const bool big = !(a0 <= 27.5);
  const double a = big ? 27.5 : a0;
  const double x2 = a * a;
  const double c = 134217729.0 * a;
  const double ah = c - (c - a);
  const double al = a - ah;
  const double err = ((ah * ah - x2) + 2.0 * ah * al) + al * al;
  const double e = exp_tab_dd<600>(-x2, -err);
  const double y = (kNegTwoOverSqrtPi * e) * 0x1p-600;
  return big ? (x == x ? -0.0 : x) : y;
}

// Scalar erfc'(x) = -2/sqrt(pi) * exp(-x^2): uses erfc_slope_lane where faster
// than libm, libm exp with Veltkamp-Dekker x^2 error correction (matching
// stanli::erfc_slope) on baseline x86-64.
STANLI_BLOCK_ALWAYS_INLINE double erfc_slope_scalar(double x) noexcept {
  if constexpr (kBlockErfcLanes) {
    return erfc_slope_lane(x);
  } else {
    constexpr double kNegTwoOverSqrtPi = -1.1283791670955125738961589031215452;
    const double ex = std::exp(-(x * x));
    if (ex == 0.0) return -0.0;
    if (std::fabs(x) <= 2.0) return kNegTwoOverSqrtPi * ex;
    const double x2 = x * x;
    const double c = 134217729.0 * x;
    const double xh = c - (c - x);
    const double xl = x - xh;
    const double e = ((xh * xh - x2) + 2.0 * xh * xl) + xl * xl;
    return kNegTwoOverSqrtPi * (ex * (1.0 - e));
  }
}

// lgamma for positive x, after fdlibm's e_lgamma_r.c with each branch made a
// lane select. Three regions, which block_lgamma runs as separate loops:
// lgamma_lane_small for [kLgammaLaneMin, 2), lgamma_lane_mid for [2, 8) and
// lgamma_lane_big for [8, kLgammaLaneMax). Each is within 2 ULP of the
// exact value (tests/test_block_math_ulp.cpp). Other arguments (zero,
// subnormal, negative, huge, inf and NaN) go to Stan Math's lgamma.
using veclift::math_tables::kLgammaA;
using veclift::math_tables::kLgammaHiI0Hi;
using veclift::math_tables::kLgammaHiI1Hi;
using veclift::math_tables::kLgammaLaneMax;
using veclift::math_tables::kLgammaLaneMin;
using veclift::math_tables::kLgammaLoI0Hi;
using veclift::math_tables::kLgammaLoI1Hi;
using veclift::math_tables::kLgammaLoMaxHi;
using veclift::math_tables::kLgammaR;
using veclift::math_tables::kLgammaS;
using veclift::math_tables::kLgammaT;
using veclift::math_tables::kLgammaTC;
using veclift::math_tables::kLgammaTF;
using veclift::math_tables::kLgammaTT;
using veclift::math_tables::kLgammaU;
using veclift::math_tables::kLgammaV;
using veclift::math_tables::kLgammaW;

STANLI_BLOCK_ALWAYS_INLINE uint32_t high_word(double x) noexcept {
  return static_cast<uint32_t>(double_bits(x) >> 32);
}

// lgamma(x) for kLgammaLaneMin <= x < 2: lgamma(x) = -log(x) + lgamma(x + 1)
// below 0.9, then one of three expansions, around 1, around the minimum at
// 1.4616 and around 2, chosen by the high word of x as in fdlibm.
STANLI_BLOCK_ALWAYS_INLINE double lgamma_lane_small(double x) noexcept {
  const uint32_t ix = high_word(x);
  const bool lo = ix <= kLgammaLoMaxHi;  // x < 0.9
  const bool i0 = lo ? ix >= kLgammaLoI0Hi : ix >= kLgammaHiI0Hi;
  const bool i1 = !i0 && (lo ? ix >= kLgammaLoI1Hi : ix >= kLgammaHiI1Hi);
  const double y = lo ? (i0   ? 1.0 - x
                         : i1 ? x - (kLgammaTC - 1.0)
                              : x)
                      : (i0   ? 2.0 - x
                         : i1 ? x - kLgammaTC
                              : x - 1.0);
  const double r0 = lo ? -log_normal(x) : 0.0;
  const double z = y * y;
  const double pa1 =
      kLgammaA[0] +
      z * (kLgammaA[2] +
           z * (kLgammaA[4] +
                z * (kLgammaA[6] + z * (kLgammaA[8] + z * kLgammaA[10]))));
  const double pa2 =
      z *
      (kLgammaA[1] +
       z * (kLgammaA[3] +
            z * (kLgammaA[5] +
                 z * (kLgammaA[7] + z * (kLgammaA[9] + z * kLgammaA[11])))));
  const double ra = (y * pa1 + pa2) - 0.5 * y;
  const double w = z * y;
  const double pt1 =
      kLgammaT[0] +
      w * (kLgammaT[3] +
           w * (kLgammaT[6] + w * (kLgammaT[9] + w * kLgammaT[12])));
  const double pt2 =
      kLgammaT[1] +
      w * (kLgammaT[4] +
           w * (kLgammaT[7] + w * (kLgammaT[10] + w * kLgammaT[13])));
  const double pt3 =
      kLgammaT[2] +
      w * (kLgammaT[5] +
           w * (kLgammaT[8] + w * (kLgammaT[11] + w * kLgammaT[14])));
  const double rt = kLgammaTF + (z * pt1 - (kLgammaTT - w * (pt2 + y * pt3)));
  const double pu =
      y * (kLgammaU[0] +
           y * (kLgammaU[1] +
                y * (kLgammaU[2] +
                     y * (kLgammaU[3] + y * (kLgammaU[4] + y * kLgammaU[5])))));
  const double pv =
      1.0 + y * (kLgammaV[0] +
                 y * (kLgammaV[1] +
                      y * (kLgammaV[2] + y * (kLgammaV[3] + y * kLgammaV[4]))));
  const double ru = -0.5 * y + pu / pv;
  return r0 + (i0 ? ra : i1 ? rt : ru);
}

// lgamma(x) for 2 <= x < 8: a rational function of the fraction of x plus
// the log of the product (x - 1)(x - 2)...(x - floor(x) + 1).
STANLI_BLOCK_ALWAYS_INLINE double lgamma_lane_mid(double x) noexcept {
  const double t = (x + kRoundShift) - kRoundShift;  // nearest integer
  const double k = t > x ? t - 1.0 : t;              // floor(x)
  const double y = x - k;
  const double p =
      y * (kLgammaS[0] +
           y * (kLgammaS[1] +
                y * (kLgammaS[2] +
                     y * (kLgammaS[3] +
                          y * (kLgammaS[4] +
                               y * (kLgammaS[5] + y * kLgammaS[6]))))));
  const double q =
      1.0 +
      y * (kLgammaR[0] +
           y * (kLgammaR[1] +
                y * (kLgammaR[2] +
                     y * (kLgammaR[3] + y * (kLgammaR[4] + y * kLgammaR[5])))));
  const double r = 0.5 * y + p / q;
  double z = k >= 7.0 ? y + 6.0 : 1.0;
  z *= k >= 6.0 ? y + 5.0 : 1.0;
  z *= k >= 5.0 ? y + 4.0 : 1.0;
  z *= k >= 4.0 ? y + 3.0 : 1.0;
  z *= k >= 3.0 ? y + 2.0 : 1.0;
  return r + log_normal(z);
}

// lgamma(x) for 8 <= x < kLgammaLaneMax: Stirling's series.
STANLI_BLOCK_ALWAYS_INLINE double lgamma_lane_big(double x) noexcept {
  const double t = log_normal(x);
  const double z = 1.0 / x;
  const double y = z * z;
  const double w =
      kLgammaW[0] +
      z * (kLgammaW[1] +
           y * (kLgammaW[2] +
                y * (kLgammaW[3] +
                     y * (kLgammaW[4] + y * (kLgammaW[5] + y * kLgammaW[6])))));
  return (x - 0.5) * (t - 1.0) + w;
}

// lgamma(x) for kLgammaLaneMin <= x < kLgammaLaneMax.
STANLI_BLOCK_ALWAYS_INLINE double lgamma_lane(double x) noexcept {
  return x < 2.0   ? lgamma_lane_small(x)
         : x < 8.0 ? lgamma_lane_mid(x)
                   : lgamma_lane_big(x);
}

// Pure-double positive lgamma helper for reflection (zero libm lgamma, zero
// signgam, zero Boost). Overflows naturally to +Inf past ~2.55e305.
STANLI_BLOCK_ALWAYS_INLINE double lgamma_pos_scalar(double x) noexcept {
  if (x < kLgammaLaneMin) return -std::log(x);
  if (x < 2.0) return lgamma_lane_small(x);
  if (x < 8.0) return lgamma_lane_mid(x);
  return lgamma_lane_big(x);
}

// Double-double evaluation of lgamma(x) = -log(|d| * (1/Gamma(1-d)) *
// prod_{k=1..n}(k+d)) for negative x = -(n + d) near |Gamma(x)| == 1 roots
// (2 <= n <= 24, d in [-0.5, 0.5] exact by Sterbenz). Avoids catastrophic
// subtraction of log(pi/|sin(pi*d)|) - lgamma(1+|x|) and achieves <= 1 ULP
// even at x = -2.4570247382208006 (where |lgamma(x)| ~ 5.6e-17).
STANLI_BLOCK_NOINLINE inline double lgamma_neg_root_scalar(double rnd,
                                                           double d) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  struct Dd {
    double hi;
    double lo;
  };
  const auto quick_two_sum = [](double a, double b) noexcept -> Dd {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    const double s = a + b;
    return {s, b - (s - a)};
  };
  const auto two_sum = [](double a, double b) noexcept -> Dd {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
  };
  const auto two_prod = [](double a, double b) noexcept -> Dd {
    const double p = a * b;
    return {p, std::fma(a, b, -p)};
  };
  const auto dd_add = [&](Dd a, Dd b) noexcept -> Dd {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    Dd s = two_sum(a.hi, b.hi);
    const Dd t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
  };
  const auto dd_sub = [&](Dd a, Dd b) noexcept -> Dd {
    return dd_add(a, {-b.hi, -b.lo});
  };
  const auto dd_mul = [&](Dd a, Dd b) noexcept -> Dd {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    Dd p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
  };

  // Degree-26 Chebyshev coefficients of 1 / Gamma(1 + t) on t in [-0.5, 0.5]
  // (max truncation error 1.73e-34); terms j >= 15 fit in a single double.
  static constexpr double kHi[27] = {
      0x1.d7ff6214c3e59p-1,   0x1.22b08844b5552p-2,    -0x1.3aca0b6087615p-4,
      -0x1.bf4c31e8cf957p-10, 0x1.4d6d95d1bdfa2p-10,   -0x1.4010ce76d2c0ep-14,
      -0x1.4da5c944199c1p-18, 0x1.d0e33f9cf278fp-21,   -0x1.1c8d1b949d5dbp-25,
      -0x1.dfb31050199c2p-30, 0x1.0a6c154682a64p-32,   -0x1.4252ba60b7496p-37,
      -0x1.7f57641246e2fp-43, 0x1.318411d09c3fep-45,   -0x1.aeb8ccfdec4bbp-50,
      0x1.4e69ce5be5443p-57,  0x1.5f9cea7ea10ffp-59,   -0x1.420d38f176227p-63,
      0x1.b6806236029afp-69,  0x1.292dd3fd85080p-74,   -0x1.0609bbfd94ec4p-77,
      0x1.1ab854fa9a858p-82,  -0x1.519f286f6af4cp-89,  -0x1.8e88317f9c669p-93,
      0x1.620d8a5236372p-97,  -0x1.0ad27529c9759p-102, 0x1.d7a8888e6f39cp-112,
  };
  static constexpr double kLo[15] = {
      -0x1.88537c4fb2ea7p-55, -0x1.411f7153a5e49p-57, 0x1.c5efc21de8981p-59,
      0x1.1ee613ec28db0p-64,  0x1.f9e2ec9e46671p-64,  0x1.e0e8a5a35b27fp-69,
      -0x1.b3a8b5db42a57p-72, -0x1.df66af84156d8p-75, 0x1.aefc9906ef53ep-81,
      0x1.dba0559c856d9p-84,  0x1.609989d872a74p-86,  -0x1.0168f5d5bc0edp-92,
      -0x1.00f431311a2e8p-99, 0x1.44797a8d3ddf5p-100, -0x1.6a09c1809ed20p-104,
  };
  const double t = -d;
  const double u2 = 4.0 * t;  // exact: 2 * (2t)
  Dd b1{0.0, 0.0};
  Dd b2{0.0, 0.0};
  for (int j = 26; j >= 1; --j) {
    const double clo = j < 15 ? kLo[j] : 0.0;
    const Dd b0 = dd_add(dd_sub(dd_mul({u2, 0.0}, b1), b2), {kHi[j], clo});
    b2 = b1;
    b1 = b0;
  }
  const Dd rg =
      dd_add(dd_sub(dd_mul({2.0 * t, 0.0}, b1), b2), {kHi[0], kLo[0]});
  Dd den = dd_mul(rg, {std::fabs(d), 0.0});
  const int n = static_cast<int>(rnd);
  for (int k = 1; k <= n; ++k) {
    den = dd_mul(den, two_sum(static_cast<double>(k), d));
  }
  if (std::fabs(den.hi - 1.0) < 0.5) {
    const Dd dm1 = dd_sub(den, {1.0, 0.0});
    return -(std::log1p(dm1.hi) + dm1.lo / den.hi);
  }
  return -(std::log(den.hi) + den.lo / den.hi);
}

// Pure-double, reentrant lgamma fallback for values outside [kLgammaLaneMin,
// kLgammaLaneMax) (subnormals, zero, negatives, huge, Inf, NaN). Uses exact
// Sterbenz std::round() reduction (zero int cast UB, zero signgam data race,
// zero Boost) and matches stan::math::lgamma's pole/-Inf convention per
// platform (NaN on MinGW/_BOOST_LGAMMA, +Inf on POSIX).
STANLI_BLOCK_NOINLINE inline double lgamma_fallback_scalar(double x) noexcept {
  constexpr double kPi = 3.1415926535897932384626433832795;
  if (std::isnan(x)) return x;
  if (x == 0.0 || x == std::numeric_limits<double>::infinity())
    return std::numeric_limits<double>::infinity();
  if (x == -std::numeric_limits<double>::infinity()) {
#if defined(__MINGW32__) || defined(_BOOST_LGAMMA)
    return std::numeric_limits<double>::quiet_NaN();
#else
    return std::numeric_limits<double>::infinity();
#endif
  }
  if (x > 0.0) return lgamma_pos_scalar(x);
  const double ax = -x;
  const double rnd = std::round(ax);
  const double d = ax - rnd;  // exact by Sterbenz in [-0.5, 0.5]
  if (d == 0.0) {
#if defined(__MINGW32__) || defined(_BOOST_LGAMMA)
    return std::numeric_limits<double>::quiet_NaN();
#else
    return std::numeric_limits<double>::infinity();
#endif
  }
  if (ax < 1e-16) return -std::log(ax);
  const double ad = std::fabs(d);
  const double s = ad > 0.25 ? std::cos(kPi * (0.5 - ad)) : std::sin(kPi * ad);
  const double b = lgamma_pos_scalar(1.0 + ax);
  const double res = std::log(kPi / s) - b;
  if (rnd >= 2.0 && rnd <= 24.0 && std::fabs(res) < 0.5 * b) {
    return lgamma_neg_root_scalar(rnd, d);
  }
  return res;
}

// Pure-double scalar lgamma(x): lgamma_lane for positive doubles in
// [kLgammaLaneMin, kLgammaLaneMax) (<= 2 ULP, exact 0 at 1 and 2) and
// lgamma_fallback_scalar outside. Skips the integer lookup table check to avoid
// trunc() overhead on every non-integer call.
STANLI_BLOCK_ALWAYS_INLINE double lgamma_scalar(double x) noexcept {
  if (x >= kLgammaLaneMin && x < kLgammaLaneMax) return lgamma_lane(x);
  return lgamma_fallback_scalar(x);
}

// ---------------------------------------------------------------------------
// digamma (psi)
//
// Two branch-free regions covering all positive finite doubles (<= 1 ULP):
//   small  0 < x < 2:   for x < 1 shift y = x + 1 and subtract 1/x; evaluate
//                       ((y - root_hi) - root_lo) * P_small(y-1) / Q_small(y-1)
//                       (exact root subtraction avoids cancellation near
//                       1.4616321449683623).
//   big    2 <= x:      log_normal_dd(x) - 0.5/x - z * P_big(z) / Q_big(z),
//                       where z = 1/x^2 in [0, 0.25]. Adding the low part of
//                       log(x) and the correction before hi keeps <= 1 ULP
//                       even for large x (~7e6 in epinow2_estimate_secondary).
// Negative non-integers use the reflection formula psi(x) = psi(1 - x) -
// pi * cot(pi * x); poles (0, -1, -2, ..., -inf) and NaN return NaN.
// ---------------------------------------------------------------------------

using veclift::math_tables::kDigammaBigD;
using veclift::math_tables::kDigammaBigN;
using veclift::math_tables::kDigammaPi;
using veclift::math_tables::kDigammaRootHi;
using veclift::math_tables::kDigammaRootLo;
using veclift::math_tables::kDigammaSmallC0Hi;
using veclift::math_tables::kDigammaSmallC0Lo;
using veclift::math_tables::kDigammaSmallD;
using veclift::math_tables::kDigammaSmallN;

STANLI_BLOCK_ALWAYS_INLINE double digamma_lane_small(double x) noexcept {
  const bool lt1 = x < 1.0;
  const double y = lt1 ? x + 1.0 : x;
  const double shift = lt1 ? -1.0 / x : 0.0;
  const double t = (y - kDigammaRootHi) - kDigammaRootLo;
  const double p =
      madd(t,
           madd(t,
                madd(t,
                     madd(t, madd(t, kDigammaSmallN[5], kDigammaSmallN[4]),
                          kDigammaSmallN[3]),
                     kDigammaSmallN[2]),
                kDigammaSmallN[1]),
           kDigammaSmallN[0]);
  const double q =
      madd(t,
           madd(t,
                madd(t,
                     madd(t, madd(t, kDigammaSmallD[4], kDigammaSmallD[3]),
                          kDigammaSmallD[2]),
                     kDigammaSmallD[1]),
                kDigammaSmallD[0]),
           1.0);
  const double val = kDigammaSmallC0Hi + (kDigammaSmallC0Lo + t * (p / q));
  return shift + t * val;
}

STANLI_BLOCK_ALWAYS_INLINE double digamma_lane_big(double x) noexcept {
  double hi, lo;
  log_normal_dd(x, hi, lo);
  const double inv_x = 1.0 / x;
  const double z = inv_x * inv_x;
  const double p =
      madd(z,
           madd(z,
                madd(z,
                     madd(z,
                          madd(z, madd(z, kDigammaBigN[6], kDigammaBigN[5]),
                               kDigammaBigN[4]),
                          kDigammaBigN[3]),
                     kDigammaBigN[2]),
                kDigammaBigN[1]),
           kDigammaBigN[0]);
  const double q =
      madd(z,
           madd(z,
                madd(z,
                     madd(z,
                          madd(z, madd(z, kDigammaBigD[5], kDigammaBigD[4]),
                               kDigammaBigD[3]),
                          kDigammaBigD[2]),
                     kDigammaBigD[1]),
                kDigammaBigD[0]),
           1.0);
  const double corr = -(0.5 * inv_x) - z * (p / q);
  return hi + (lo + corr);
}

// digamma(x) for finite x > 0.
STANLI_BLOCK_ALWAYS_INLINE double digamma_lane(double x) noexcept {
  return x < 2.0 ? digamma_lane_small(x) : digamma_lane_big(x);
}

// Cold reflection formula for negative finite x.
STANLI_BLOCK_NOINLINE inline double digamma_neg_scalar(double x) noexcept {
  const double ax = -x;
  const double rnd = std::round(ax);
  const double d = ax - rnd;  // exact by Sterbenz in [-0.5, 0.5]
  if (d == 0.0) return std::numeric_limits<double>::quiet_NaN();
  // psi(x) = psi(1 + ax) + pi * cot(pi * ax) = psi(1 + ax) + pi * cot(pi * d).
  const double ad = std::fabs(d);
  const double cot_ad =
      ad > 0.25 ? std::tan(kDigammaPi * (0.5 - ad))
                : std::cos(kDigammaPi * ad) / std::sin(kDigammaPi * ad);
  const double cot = d < 0.0 ? -cot_ad : cot_ad;
  const double pos = 1.0 + ax;
  const double psi_pos = std::isfinite(pos)
                             ? digamma_lane(pos)
                             : std::numeric_limits<double>::infinity();
  return psi_pos + kDigammaPi * cot;
}

// Pure-double digamma(x) over the full IEEE-754 double domain (matches
// Boost/Stan Math pole/inf/NaN semantics without Boost headers).
STANLI_BLOCK_ALWAYS_INLINE double digamma_scalar(double x) noexcept {
  if (x >= 2.0) {
    return std::isfinite(x) ? digamma_lane_big(x) : x;
  }
  if (x > 0.0) {
    return digamma_lane_small(x);
  }
  if (!(x <= 0.0)) return x;  // NaN
  if (x == 0.0 || !std::isfinite(x))
    return std::numeric_limits<double>::quiet_NaN();
  return digamma_neg_scalar(x);
}

// ---------------------------------------------------------------------------
// lbeta (pure-double, matching stan::math::lbeta's Stirling decomposition)
// ---------------------------------------------------------------------------

using veclift::math_tables::kLbetaHalfLogTwoPi;
using veclift::math_tables::kLbetaStirling;
using veclift::math_tables::kLbetaStirlingUseful;

STANLI_BLOCK_ALWAYS_INLINE double lbeta_stirling_diff(double x) noexcept {
  const double inv_x = 1.0 / x;
  const double z = inv_x * inv_x;
  const double p =
      madd(z,
           madd(z,
                madd(z,
                     madd(z, madd(z, kLbetaStirling[5], kLbetaStirling[4]),
                          kLbetaStirling[3]),
                     kLbetaStirling[2]),
                kLbetaStirling[1]),
           kLbetaStirling[0]);
  return inv_x * p;
}

// lbeta(a, b) for non-negative a, b (or NaN if either is NaN). Caller checks
// for negative inputs if domain errors should throw.
STANLI_BLOCK_ALWAYS_INLINE double lbeta_unchecked_scalar(double a,
                                                         double b) noexcept {
  if (std::isnan(a) || std::isnan(b))
    return std::numeric_limits<double>::quiet_NaN();
  const double x = a < b ? a : b;
  const double y = a < b ? b : a;
  if (x == 0.0) return std::numeric_limits<double>::infinity();
  if (!std::isfinite(y)) return -std::numeric_limits<double>::infinity();
  if (y < kLbetaStirlingUseful) {
    return lgamma_scalar(x) + lgamma_scalar(y) - lgamma_scalar(x + y);
  }
  const double xy = x + y;
  const double x_over_xy = x / xy;
  if (x < kLbetaStirlingUseful) {
    const double sdiff = lbeta_stirling_diff(y) - lbeta_stirling_diff(xy);
    const double stirling =
        (y - 0.5) * log1p_scalar(-x_over_xy) + x * (1.0 - log_scalar(xy));
    return stirling + lgamma_scalar(x) + sdiff;
  }
  const double sdiff =
      lbeta_stirling_diff(x) + lbeta_stirling_diff(y) - lbeta_stirling_diff(xy);
  const double stirling = (x - 0.5) * log_scalar(x_over_xy) +
                          y * log1p_scalar(-x_over_xy) + kLbetaHalfLogTwoPi -
                          0.5 * log_scalar(y);
  return stirling + sdiff;
}

// ---------------------------------------------------------------------------
// Phi and inv_Phi (pure-double, zero Boost headers)
// ---------------------------------------------------------------------------

using veclift::math_tables::kInvPhiA;
using veclift::math_tables::kInvPhiB;
using veclift::math_tables::kInvPhiBigInt;
using veclift::math_tables::kInvPhiC;
using veclift::math_tables::kInvPhiD;
using veclift::math_tables::kInvPhiE;
using veclift::math_tables::kInvPhiF;
using veclift::math_tables::kInvPhiMirrorMin;
using veclift::math_tables::kInvPhiTinyMin;
using veclift::math_tables::kPhiInvSqrtTwo;
using veclift::math_tables::kPhiInvSqrtTwoPi;
using veclift::math_tables::kPhiOverflowX;
using veclift::math_tables::kPhiUnderflowX;
using veclift::math_tables::kSqrtTwoPi;

// Standard normal CDF Phi(x) = 0.5 * erfc(-x / sqrt(2)) for non-NaN x.
STANLI_BLOCK_ALWAYS_INLINE double Phi_unchecked_scalar(double x) noexcept {
  if (x < kPhiUnderflowX) return 0.0;
  if (x > kPhiOverflowX) return 1.0;
  return 0.5 * erfc_scalar(-kPhiInvSqrtTwo * x);
}

// Wichura AS241 inverse standard normal CDF for p in [0, 1].
STANLI_BLOCK_ALWAYS_INLINE double inv_Phi_unchecked_scalar(double p) noexcept {
  double sign = 1.0;
  if (p >= kInvPhiMirrorMin) {
    p = (kInvPhiBigInt - kInvPhiBigInt * p) / kInvPhiBigInt;
    sign = -1.0;
  }
  if (p < kInvPhiTinyMin)
    return sign * (-std::numeric_limits<double>::infinity());
  if (p == 1.0) return sign * std::numeric_limits<double>::infinity();

  const double q = p - 0.5;
  double val;
  if (std::fabs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    const double num =
        q * (((((((kInvPhiA[7] * r + kInvPhiA[6]) * r + kInvPhiA[5]) * r +
                 kInvPhiA[4]) *
                    r +
                kInvPhiA[3]) *
                   r +
               kInvPhiA[2]) *
                  r +
              kInvPhiA[1]) *
                 r +
             kInvPhiA[0]);
    const double den =
        (((((((kInvPhiB[6] * r + kInvPhiB[5]) * r + kInvPhiB[4]) * r +
             kInvPhiB[3]) *
                r +
            kInvPhiB[2]) *
               r +
           kInvPhiB[1]) *
              r +
          kInvPhiB[0]) *
             r +
         1.0);
    return sign * (num / den);
  }
  double r = q < 0.0 ? p : 1.0 - p;
  if (r <= 0.0) return 0.0;
  r = std::sqrt(-log_scalar(r));
  if (r <= 5.0) {
    r += -1.6;
    const double num =
        (((((((kInvPhiC[7] * r + kInvPhiC[6]) * r + kInvPhiC[5]) * r +
             kInvPhiC[4]) *
                r +
            kInvPhiC[3]) *
               r +
           kInvPhiC[2]) *
              r +
          kInvPhiC[1]) *
             r +
         kInvPhiC[0]);
    const double den =
        (((((((kInvPhiD[6] * r + kInvPhiD[5]) * r + kInvPhiD[4]) * r +
             kInvPhiD[3]) *
                r +
            kInvPhiD[2]) *
               r +
           kInvPhiD[1]) *
              r +
          kInvPhiD[0]) *
             r +
         1.0);
    val = num / den;
  } else {
    r -= 5.0;
    const double num =
        (((((((kInvPhiE[7] * r + kInvPhiE[6]) * r + kInvPhiE[5]) * r +
             kInvPhiE[4]) *
                r +
            kInvPhiE[3]) *
               r +
           kInvPhiE[2]) *
              r +
          kInvPhiE[1]) *
             r +
         kInvPhiE[0]);
    const double den =
        (((((((kInvPhiF[6] * r + kInvPhiF[5]) * r + kInvPhiF[4]) * r +
             kInvPhiF[3]) *
                r +
            kInvPhiF[2]) *
               r +
           kInvPhiF[1]) *
              r +
          kInvPhiF[0]) *
             r +
         1.0);
    val = num / den;
  }
  return q < 0.0 ? -sign * val : sign * val;
}

}  // namespace block_math
}  // namespace stanli

#endif
