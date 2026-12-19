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
  constexpr double kInvLn2N = 0x1.71547652b82fep+7;  // 128 / ln 2
  constexpr double kExpTabHi = 0x1.62e42fee00000p-8;
  constexpr double kExpTabLo = 0x1.a39ef35793c76p-40;
  const double z = (hi + lo) * kInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = (hi - kd * kExpTabHi) + (lo - kd * kExpTabLo);
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s =
      bits_double(e.sbits + (ki << 45) + (static_cast<uint64_t>(bias) << 52));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, 1.0 / 6.0, 0.5) +
                   (r2 * r2) * madd(r, 1.0 / 120.0, 1.0 / 24.0);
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

inline constexpr double kErfcNearMax = 1.25;
inline constexpr double kErfcR0Thresh = 0.84375;
inline constexpr double kErfcR2Thresh = 2.857142857142857;
inline constexpr double kErfcClamp = 27.5;
inline constexpr double kErfcErx = 8.45062911510467529297e-01;
inline constexpr double kErfcHiOff = 0.5625;
inline constexpr int kErfcExpBias = 600;
inline constexpr double kErfcExpUnscale = 0x1p-600;

inline constexpr double kErfcNearN0[7] = {1.28379167095512558561e-01,
                                          -3.25042107247001499370e-01,
                                          -2.84817495755985104766e-02,
                                          -5.77027029648944159157e-03,
                                          -2.37630166566501626084e-05,
                                          0.0,
                                          0.0};
inline constexpr double kErfcNearN1[7] = {
    -2.36211856075265944077e-03, 4.14856118683748331666e-01,
    -3.72207876035701323847e-01, 3.18346619901161753674e-01,
    -1.10894694282396677476e-01, 3.54783043256182359371e-02,
    -2.16637559486879084300e-03};
inline constexpr double kErfcNearD0[6] = {
    3.97917223959155352819e-01,  6.50222499887672944485e-02,
    5.08130628187576562776e-03,  1.32494738004321644526e-04,
    -3.96022827877536812320e-06, 0.0};
inline constexpr double kErfcNearD1[6] = {
    1.06420880400844228286e-01, 5.40397917702171048937e-01,
    7.18286544141962662868e-02, 1.26171219808761642112e-01,
    1.36370839120290507362e-02, 1.19844998467991074170e-02};

inline constexpr double kErfcFarN2[8] = {
    -9.86494403484714822705e-03, -6.93858572707181764372e-01,
    -1.05586262253232909814e+01, -6.23753324503260060396e+01,
    -1.62396669462573470355e+02, -1.84605092906711035994e+02,
    -8.12874355063065934246e+01, -9.81432934416914548592e+00};
inline constexpr double kErfcFarN3[8] = {
    -9.86494292470009928597e-03, -7.99283237680523006574e-01,
    -1.77579549177547519889e+01, -1.60636384855821916062e+02,
    -6.37566443368389627722e+02, -1.02509513161107724954e+03,
    -4.83519191608651397019e+02, 0.0};
inline constexpr double kErfcFarD2[8] = {
    1.96512716674392571292e+01, 1.37657754143519042600e+02,
    4.34565877475229228821e+02, 6.45387271733267880336e+02,
    4.29008140027567833386e+02, 1.08635005541779435134e+02,
    6.57024977031928170135e+00, -6.04244152148580987438e-02};
inline constexpr double kErfcFarD3[8] = {
    3.03380607434824582924e+01,  3.25792512996573918826e+02,
    1.53672958608443695994e+03,  3.19985821950859553908e+03,
    2.55305040643316442583e+03,  4.74528541206955367215e+02,
    -2.24409524465858183362e+01, 0.0};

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
inline constexpr double kLgammaLaneMin = 0x1p-1022;
inline constexpr double kLgammaLaneMax = 0x1p58;

STANLI_BLOCK_ALWAYS_INLINE uint32_t high_word(double x) noexcept {
  return static_cast<uint32_t>(double_bits(x) >> 32);
}

inline constexpr uint32_t kLgammaLoMaxHi = 0x3fecccccU;
inline constexpr uint32_t kLgammaLoI0Hi = 0x3FE76944U;
inline constexpr uint32_t kLgammaLoI1Hi = 0x3FCDA661U;
inline constexpr uint32_t kLgammaHiI0Hi = 0x3FFBB4C3U;
inline constexpr uint32_t kLgammaHiI1Hi = 0x3FF3B4C4U;

inline constexpr double kLgammaA[12] = {
    7.72156649015328655494e-02, 3.22467033424113591611e-01,
    6.73523010531292681824e-02, 2.05808084325167332806e-02,
    7.38555086081402883957e-03, 2.89051383673415629091e-03,
    1.19270763183362067845e-03, 5.10069792153511336608e-04,
    2.20862790713908385557e-04, 1.08011567247583939954e-04,
    2.52144565451257326939e-05, 4.48640949618915160150e-05};
inline constexpr double kLgammaTC = 1.46163214496836224576e+00;
inline constexpr double kLgammaTF = -1.21486290535849611461e-01;
inline constexpr double kLgammaTT = -3.63867699703950536541e-18;
inline constexpr double kLgammaT[15] = {
    4.83836122723810047042e-01, -1.47587722994593911752e-01,
    6.46249402391333854778e-02, -3.27885410759859649565e-02,
    1.79706750811820387126e-02, -1.03142241298341437450e-02,
    6.10053870246291332635e-03, -3.68452016781138256760e-03,
    2.25964780900612472250e-03, -1.40346469989232843813e-03,
    8.81081882437654011382e-04, -5.38595305356740546715e-04,
    3.15632070903625950361e-04, -3.12754168375120860518e-04,
    3.35529192635519073543e-04};
inline constexpr double kLgammaU[6] = {
    -7.72156649015328655494e-02, 6.32827064025093366517e-01,
    1.45492250137234768737e+00,  9.77717527963372745603e-01,
    2.28963728064692451092e-01,  1.33810918536787660377e-02};
inline constexpr double kLgammaV[5] = {
    2.45597793713041134822e+00, 2.12848976379893395361e+00,
    7.69285150456672783825e-01, 1.04222645593369134254e-01,
    3.21709242282423911810e-03};
inline constexpr double kLgammaS[7] = {
    -7.72156649015328655494e-02, 2.14982415960608852501e-01,
    3.25778796408930981787e-01,  1.46350472652464452805e-01,
    2.66422703033638609560e-02,  1.84028451407337715652e-03,
    3.19475326584100867617e-05};
inline constexpr double kLgammaR[6] = {
    1.39200533467621045958e+00, 7.21935547567138069525e-01,
    1.71933865632803078993e-01, 1.86459191715652901344e-02,
    7.77942496381893596434e-04, 7.32668430744625636189e-06};
inline constexpr double kLgammaW[7] = {
    4.18938533204672725052e-01,  8.33333333333329678849e-02,
    -2.77777777728775536470e-03, 7.93650558643019558500e-04,
    -5.95187557450339963135e-04, 8.36339918996282139126e-04,
    -1.63092934096575273989e-03};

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
