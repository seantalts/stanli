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

// erfc(x) for every double.
STANLI_BLOCK_ALWAYS_INLINE double erfc_lane(double x) noexcept {
  return std::fabs(x) < kErfcNearMax ? erfc_near(x) : erfc_far(x);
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

}  // namespace block_math
}  // namespace stanli

#endif
