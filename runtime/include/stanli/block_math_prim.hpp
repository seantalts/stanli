// Lightweight stdlib-only primitives for 64-lane block math:
//   - CompensatedSum (overflow-safe Knuth TwoSum + 64-lane chunk reduction)
//   - Single 513-entry integer lgamma lookup table + lgamma_factorial
//   - Branch-free polynomial primitives (madd, exp_normal, log_normal,
//     log1p_unit) shared by WASM SIMD128 block helpers and fused_glm_math.hpp
//
// Zero Eigen, Boost, TBB, SUNDIALS, or Stan Math headers.
//
// The log_normal and log1p_unit algorithms/coefficients (from e_log.c and
// s_log1p.c) are derived from Sun Microsystems' FDLIBM. Verbatim notices:
//
// From FDLIBM s_log1p.c:
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
//
// From FDLIBM e_log.c:
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
#ifndef STANLI_BLOCK_MATH_PRIM_HPP
#define STANLI_BLOCK_MATH_PRIM_HPP

#include <cmath>
#if !defined(_WIN32) && !defined(__MINGW32__)
#include <math.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include <veclift/math_tables.hpp>

// Portable auto-vectorization hint for independent 64-lane block loops: the
// lanes are independent and the buffers do not overlap, which compilers cannot
// prove; clang's cost model also declines width-2 loops with selects that pay.
#ifndef STANLI_LANES
#if defined(__clang__)
#define STANLI_LANES _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define STANLI_LANES _Pragma("GCC ivdep")
#else
#define STANLI_LANES
#endif
#endif

// Portable function attributes (safe on GCC, Clang, Emscripten, and MSVC).
#ifndef STANLI_BLOCK_NOINLINE
#if defined(__clang__) || defined(__GNUC__)
#define STANLI_BLOCK_NOINLINE __attribute__((noinline))
#define STANLI_BLOCK_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define STANLI_BLOCK_NOINLINE __declspec(noinline)
#define STANLI_BLOCK_ALWAYS_INLINE __forceinline
#else
#define STANLI_BLOCK_NOINLINE
#define STANLI_BLOCK_ALWAYS_INLINE inline
#endif
#endif

namespace stanli {
namespace block_math {

// Canonical 64-lane block width shared across emitted density kernels,
// StanLIR-Core fallback emission, and FOR_BLOCK SIMD lowering.
inline constexpr int kB = 64;

// Canonical 64-lane 4xF64X2 interleaved plain fadd tree reduction, matching
// stanlir_interp.cpp::chunk_reduce_64_plain and the JIT bit for bit.
inline double chunk_reduce_64_plain(const double* buf) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  double s[8] = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
  for (int k = 0; k < kB; k += 8) {
    for (int j = 0; j < 8; ++j) s[j] += buf[k + j];
  }
  const double s02 = s[0] + s[2];
  const double s13 = s[1] + s[3];
  const double s46 = s[4] + s[6];
  const double s57 = s[5] + s[7];
  const double sl0 = s02 + s46;
  const double sl1 = s13 + s57;
  return sl0 + sl1;
}

// Knuth two-sum exact rounding error of s = fl(a + b), without Neumaier's
// comparison. Every compensated sum here is built on it.
STANLI_BLOCK_ALWAYS_INLINE double two_sum_error(double a, double b,
                                                double s) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double b_part = s - a;
  return (a - (s - b_part)) + (b - b_part);
}

// two_sum_error for a finite s. Near the top of the range, s - a can overflow
// although s is finite (a = -0x1.8p971, b = DBL_MAX), and the error comes out
// NaN. The halves of a, b and s are exact there and their error is exact up to
// a factor of 2, so the cold path recomputes it from them.
STANLI_BLOCK_ALWAYS_INLINE double two_sum_error_safe(double a, double b,
                                                     double s) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double err = two_sum_error(a, b, s);
  if (!std::isfinite(err)) [[unlikely]]
    return 2.0 * two_sum_error(0.5 * a, 0.5 * b, 0.5 * s);
  return err;
}

// sum = fl(sum + b), and error += the exact rounding error. Branchless so
// lanes vectorize: near overflow, `error` can become NaN even though `sum`
// stays finite. A caller checks the result after its loop and replays with
// two_sum_finite_into when it is not finite.
STANLI_BLOCK_ALWAYS_INLINE void two_sum_into(double& sum, double b,
                                             double& error) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double next = sum + b;
  error += two_sum_error(sum, b, next);
  sum = next;
}

// Same as two_sum_into, keeping `error` finite: exact when `sum + b` is finite
// (two_sum_error_safe), and unchanged when `sum + b` overflows to +-inf or
// becomes NaN, so that a later `sum + error` preserves +-inf.
STANLI_BLOCK_ALWAYS_INLINE void two_sum_finite_into(double& sum, double b,
                                                    double& error) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double next = sum + b;
  if (std::isfinite(next)) error += two_sum_error_safe(sum, b, next);
  sum = next;
}

// A sum with overflow-safe Knuth two-sum error term, added in order. The plain
// sum alongside it decides once a term is not finite; a sum of one term is
// that term, -0 and NaN payloads included. Includes cold scaled TwoSum error
// recovery when |sum + x| is finite but unscaled two_sum_error overflows
// (e.g. -0x1.8p971 + DBL_MAX), and 64-lane chunk-tree accumulation with cold
// !isfinite scalar-order replay.
struct CompensatedSum {
  double sum = 0.0;
  double error = 0.0;
  double plain = 0.0;
  int64_t n = 0;

  void add(double x) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    if (n++ == 0) {
      sum = plain = x;
      return;
    }
    const double s = sum + x;
    if (std::isfinite(s)) error += two_sum_error_safe(sum, x, s);
    sum = s;
    plain += x;
  }

  void add_chunk_64(const double* buf) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    const double cs = chunk_reduce_64_plain(buf);
    if (std::isfinite(cs)) {
      if (n == 0) {
        sum = plain = cs;
        n = 1;
        return;
      }
      const double ns = sum + cs;
      if (std::isfinite(ns)) {
        const double ne = error + two_sum_error_safe(sum, cs, ns);
        if (std::isfinite(ne)) {
          sum = ns;
          error = ne;
          plain += cs;
          ++n;
          return;
        }
      }
    }
    for (int i = 0; i < kB; ++i) add(buf[i]);
  }

  double value() const {
    if (n <= 1 || !std::isfinite(plain)) return plain;
    return std::isfinite(sum) ? (sum + error) : sum;
  }
};

// ---------------------------------------------------------------------------
// Shared branch-free polynomial primitives (WASM SIMD128 & portable scalar).
// ---------------------------------------------------------------------------

// A fused multiply-add where the hardware has one. Baseline x86-64 has none,
// and std::fma is then a library call; the unfused form costs at most about
// one more rounding in the polynomials.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
inline constexpr bool kBlockMathUseFma = true;
STANLI_BLOCK_ALWAYS_INLINE double madd(double a, double b, double c) noexcept {
#if defined(__clang__) && __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}
#else
inline constexpr bool kBlockMathUseFma = false;
STANLI_BLOCK_ALWAYS_INLINE double madd(double a, double b, double c) noexcept {
  return a * b + c;
}
#endif

// ---------------------------------------------------------------------------
// Double-double (Dd) arithmetic built on TwoSum and kBlockMathUseFma-guarded
// TwoProd (Veltkamp-Dekker fallback keeps baseline x86-64 free of FMA/libm).
// ---------------------------------------------------------------------------

inline constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215452;

struct Dd {
  double hi = 0.0;
  double lo = 0.0;
};

STANLI_BLOCK_ALWAYS_INLINE Dd quick_two_sum(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double s = a + b;
  return {s, b - (s - a)};
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_sum(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double s = a + b;
  return {s, two_sum_error(a, b, s)};
}

STANLI_BLOCK_ALWAYS_INLINE double two_prod_dekker_err(double a, double b,
                                                      double p) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  constexpr double kSplit = 134217729.0;  // 2^27 + 1
  const double ca = kSplit * a;
  const double ah = ca - (ca - a);
  const double al = a - ah;
  const double cb = kSplit * b;
  const double bh = cb - (cb - b);
  const double bl = b - bh;
  return ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// Cold scaled fallback when p = a * b is finite but Dekker splitting or
// ah * bh overflowed (e.g. |a| > 0x1p995 in two_prod(0x1p1000, 0x1p-1000)).
STANLI_BLOCK_NOINLINE inline double two_prod_dekker_safe_err(
    double a, double b, double p) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const bool scale_a = std::fabs(a) >= std::fabs(b);
  const double hi = scale_a ? a : b;
  const double lo = scale_a ? b : a;
  if (std::fabs(lo) < 0x1p-28) {
    return two_prod_dekker_err(hi * 0x1p-28, lo * 0x1p28, p);
  }
  return 0x1p28 * two_prod_dekker_err(hi * 0x1p-28, lo, p * 0x1p-28);
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_prod_dekker(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double p = a * b;
  double err = two_prod_dekker_err(a, b, p);
  if (std::isfinite(p) && !std::isfinite(err)) [[unlikely]]
    err = two_prod_dekker_safe_err(a, b, p);
  return {p, err};
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_prod(double a, double b) noexcept {
  if constexpr (kBlockMathUseFma) {
    const double p = a * b;
    return {p, madd(a, b, -p)};
  } else {
    return two_prod_dekker(a, b);
  }
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_add(Dd a, Dd b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  Dd s = two_sum(a.hi, b.hi);
  const Dd t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_sub(Dd a, Dd b) noexcept {
  return dd_add(a, {-b.hi, -b.lo});
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_mul(Dd a, Dd b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  Dd p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_div_scalar(double x, double y) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double q1 = x / y;
  const Dd p = two_prod(q1, y);
  const double r = (x - p.hi) - p.lo;
  return quick_two_sum(q1, r / y);
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_div(Dd a, Dd b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double q1 = a.hi / b.hi;
  const Dd r = dd_sub(a, dd_mul({q1, 0.0}, b));
  const double q2 = r.hi / b.hi;
  return quick_two_sum(q1, q2);
}

STANLI_BLOCK_ALWAYS_INLINE Dd dd_sqrt(Dd a) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double x = std::sqrt(a.hi);
  const Dd r = dd_sub(a, two_prod(x, x));
  return quick_two_sum(x, r.hi / (2.0 * x));
}

// Adding kRoundShift (1.5 * 2^52) to a double t with |t| < 2^51 rounds t to
// the nearest integer k, ties to even, as std::rint does in the default
// rounding mode. This assumes that default mode, IEEE 754 round to nearest
// with ties to even, which C++ programs start in and WebAssembly always
// uses. Under another mode (set with std::fesetround) the sum rounds t in
// that mode, so |t - k| can exceed 1/2 and the error bounds of exp_normal
// below do not hold. The sum's bits minus kRoundShift's bits are k as a
// two's-complement integer, and subtracting kRoundShift gives k as a double
// exactly. exp_normal and log_normal round and convert this way because SSE2
// has no packed rint, and neither SSE2 nor AVX2 has a packed conversion
// between int64 and double: with std::rint and casts, GCC leaves every lane
// scalar. The results are the same bits as with std::rint and casts (checked
// on 1.9e8 inputs, near-ties included, with -ffp-contract=off, which the
// build sets; contracting x * kInvLn2 + kRoundShift into an FMA would pick
// the other, equally accurate k at some ties).
inline constexpr double kRoundShift = veclift::math_tables::kRoundShift;

STANLI_BLOCK_ALWAYS_INLINE uint64_t double_bits(double x) noexcept {
  uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

STANLI_BLOCK_ALWAYS_INLINE double bits_double(uint64_t b) noexcept {
  double x;
  std::memcpy(&x, &b, sizeof x);
  return x;
}

inline constexpr double kMinNorm = 2.2250738585072014e-308;
inline constexpr double kMaxNorm = 1.7976931348623157e+308;
using veclift::math_tables::kExpNormalInvLn2;
using veclift::math_tables::kExpNormalLn2Hi;
using veclift::math_tables::kExpNormalLn2Lo;
using veclift::math_tables::kExpNormalMaxAbs;
using veclift::math_tables::kExpNormalP10;
using veclift::math_tables::kExpNormalP11;
using veclift::math_tables::kExpNormalP12;
using veclift::math_tables::kExpNormalP13;
using veclift::math_tables::kExpNormalP2;
using veclift::math_tables::kExpNormalP3;
using veclift::math_tables::kExpNormalP4;
using veclift::math_tables::kExpNormalP5;
using veclift::math_tables::kExpNormalP6;
using veclift::math_tables::kExpNormalP7;
using veclift::math_tables::kExpNormalP8;
using veclift::math_tables::kExpNormalP9;

// exp(x) for |x| <= 700: range reduction by ln(2) + degree-13 Taylor
// polynomial (truncation r^14 / 14! < 5e-18; <= 2 ULP total error with
// Estrin evaluation on WASM SIMD128 and <= 1 ULP with Horner + FMA).
STANLI_BLOCK_ALWAYS_INLINE double exp_normal(double x) noexcept {
  const double shifted = x * kExpNormalInvLn2 + kRoundShift;
  const double k = shifted - kRoundShift;
  const double r = (x - k * kExpNormalLn2Hi) - k * kExpNormalLn2Lo;
  // Estrin evaluation with madd reduces serial dependency depth from 13 to 4
  // (<= 2 ULP for exp, <= 3 ULP composed with log1p_unit; within k=20).
  const double r2 = r * r;
  const double r4 = r2 * r2;
  const double r8 = r4 * r4;
  const double p01 = 1.0 + r;
  const double p23 = madd(kExpNormalP3, r, kExpNormalP2);
  const double p45 = madd(kExpNormalP5, r, kExpNormalP4);
  const double p67 = madd(kExpNormalP7, r, kExpNormalP6);
  const double p89 = madd(kExpNormalP9, r, kExpNormalP8);
  const double p1011 = madd(kExpNormalP11, r, kExpNormalP10);
  const double p1213 = madd(kExpNormalP13, r, kExpNormalP12);
  const double q03 = madd(r2, p23, p01);
  const double q47 = madd(r2, p67, p45);
  const double q811 = madd(r2, p1011, p89);
  const double p = madd(r8, madd(r4, p1213, q811), madd(r4, q47, q03));
  const uint64_t ki = double_bits(shifted) - double_bits(kRoundShift);
  return p * bits_double((ki + 1023) << 52);
}

using veclift::math_tables::ExpTabEntry;
using veclift::math_tables::kExpC2;
using veclift::math_tables::kExpC3;
using veclift::math_tables::kExpC4;
using veclift::math_tables::kExpC5;
using veclift::math_tables::kExpInvLn2N;
using veclift::math_tables::kExpTab;
using veclift::math_tables::kExpTabHi;
using veclift::math_tables::kExpTabLo;
using veclift::math_tables::kExpTabMaxAbs;

// exp(x) for |x| <= 700, within 1 ULP: x = (128 q + i) ln2/128 + r with
// |r| <= ln2/256, exp(x) = 2^q 2^(i/128) exp(r), and exp(r) - 1 a degree-5
// Taylor polynomial (truncation r^6/720 < 6e-19). kExpTabHi has 32
// significant bits, so k * kExpTabHi is exact for |k| < 2^21, and so is
// x minus it. The table lookup is a gather, which the vectorizers emit as
// lane loads; the rest is the branch-free arithmetic of exp_normal. On 2e6
// points of [-700, 700] it differs from Apple's libm exp by at most 1 ULP,
// in 0.2% of them.
STANLI_BLOCK_ALWAYS_INLINE double exp_tab(double x) noexcept {
  const double z = x * kExpInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = (x - kd * kExpTabHi) - kd * kExpTabLo;
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s = bits_double(e.sbits + (ki << 45));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, kExpC3, kExpC2) +
                   (r2 * r2) * madd(r, kExpC5, kExpC4);
  return madd(s, p, s);
}

// exp(x) via exp_tab for |x| <= kExpTabMaxAbs (<= 1 ULP) and std::exp outside
// (overflow, underflow/subnormals, +-Inf, NaN). Shared by StanLIR scalar
// semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double exp_scalar(double x) noexcept {
  if (std::fabs(x) <= kExpTabMaxAbs) return exp_tab(x);
  return std::exp(x);
}

// inv_logit(x) for |x| <= 700 as one lane computes it: exp_normal and one
// division, <= 4 ULP. Outside that range, and for NaN, the caller uses Stan
// Math's inv_logit. block_inv_logit and the log1p_exp pullback both use
// this function, so the interpreter's scalar rule, the JIT's callout and
// its block path give the same bits.
STANLI_BLOCK_ALWAYS_INLINE double inv_logit_lane(double x) noexcept {
  const double a = std::fabs(x);
  const double u = exp_normal(a <= 700.0 ? -a : 0.0);
  return (x >= 0.0 ? 1.0 : u) / (1.0 + u);
}

using veclift::math_tables::kLn2Hi;
using veclift::math_tables::kLn2Lo;
using veclift::math_tables::kLog1pLp1;
using veclift::math_tables::kLog1pLp2;
using veclift::math_tables::kLog1pLp3;
using veclift::math_tables::kLog1pLp4;
using veclift::math_tables::kLog1pLp5;
using veclift::math_tables::kLog1pLp6;
using veclift::math_tables::kLog1pLp7;
using veclift::math_tables::kLog1pT10;
using veclift::math_tables::kLog1pT11;
using veclift::math_tables::kLog1pT12;
using veclift::math_tables::kLog1pT13;
using veclift::math_tables::kLog1pT2;
using veclift::math_tables::kLog1pT3;
using veclift::math_tables::kLog1pT4;
using veclift::math_tables::kLog1pT5;
using veclift::math_tables::kLog1pT6;
using veclift::math_tables::kLog1pT7;
using veclift::math_tables::kLog1pT8;
using veclift::math_tables::kLog1pT9;
using veclift::math_tables::kLog1pTinyMax;
using veclift::math_tables::kLogMagic;
using veclift::math_tables::kLogTab;
using veclift::math_tables::LogTabEntry;

// fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
STANLI_BLOCK_ALWAYS_INLINE double log_normal(double x) noexcept {
  const uint64_t ix = double_bits(x);
  // Reduce m to [sqrt(2)/2, sqrt(2)] without branches. The exponent k is a
  // two's-complement integer held in a uint64_t; kRoundShift converts it.
  const uint64_t k = ((ix + kLogMagic) >> 52) - 1023;
  const double m = bits_double(ix - (k << 52));
  const double f = m - 1.0;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * (kLog1pLp2 + w * (kLog1pLp4 + w * kLog1pLp6));
  const double t2 =
      z * (kLog1pLp1 + w * (kLog1pLp3 + w * (kLog1pLp5 + w * kLog1pLp7)));
  const double R = t2 + t1;
  const double hfsq = 0.5 * f * f;
  const double dk = bits_double(double_bits(kRoundShift) + k) - kRoundShift;
  return dk * kLn2Hi - ((hfsq - (s * (hfsq + R) + dk * kLn2Lo)) - f);
}

// High/low split of log_normal(x) for positive normal x >= 2 (hi is exact,
// |lo| <= 0.42, hi + lo preserves ~60 bits of accuracy without a table load).
STANLI_BLOCK_ALWAYS_INLINE void log_normal_dd(double x, double& hi,
                                              double& lo) noexcept {
  const uint64_t ix = double_bits(x);
  const uint64_t k = ((ix + kLogMagic) >> 52) - 1023;
  const double m = bits_double(ix - (k << 52));
  const double f = m - 1.0;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * (kLog1pLp2 + w * (kLog1pLp4 + w * kLog1pLp6));
  const double t2 =
      z * (kLog1pLp1 + w * (kLog1pLp3 + w * (kLog1pLp5 + w * kLog1pLp7)));
  const double R = t2 + t1;
  const double hfsq = 0.5 * f * f;
  const double dk = bits_double(double_bits(kRoundShift) + k) - kRoundShift;
  hi = dk * kLn2Hi;
  lo = f - (hfsq - (s * (hfsq + R) + dk * kLn2Lo));
}

using veclift::math_tables::kLog1pUnitCorrScale;
using veclift::math_tables::kLog1pUnitSqrt2;

// log1p(u) for u in [0, 1]. fdlibm's s_log1p.c minimax polynomial (<= 1 ULP):
// 1 + u is reduced to m * 2^k with m in [sqrt(2)/2, sqrt(2)), k in {0, 1}.
STANLI_BLOCK_ALWAYS_INLINE double log1p_unit(double u) noexcept {
  const double u1 = 1.0 + u;
  const bool big = u1 >= kLog1pUnitSqrt2;
  const double k = big ? 1.0 : 0.0;
  // u1 - 1 is exact (Sterbenz), and so is u - (u1 - 1): it is the rounding
  // error of 1 + u (<= 0.5 * 2^-52). Since u1 is in [sqrt(2), 2], scaling by
  // 0.6 matches / u1 within 0.22 ULP while avoiding a second vector fdiv.
  const double c = big ? (u - (u1 - 1.0)) * kLog1pUnitCorrScale : 0.0;
  const double f = big ? 0.5 * u1 - 1.0 : u;
  const double hfsq = 0.5 * f * f;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * madd(w, madd(w, kLog1pLp6, kLog1pLp4), kLog1pLp2);
  const double t2 =
      z * madd(w, madd(w, madd(w, kLog1pLp7, kLog1pLp5), kLog1pLp3), kLog1pLp1);
  const double R = t2 + t1;
  // With k = 0 and c = 0 this is fdlibm's f - (hfsq - s * (hfsq + R)).
  return k * kLn2Hi - ((hfsq - (s * (hfsq + R) + (k * kLn2Lo + c))) - f);
}

// Shared log1p_scalar / log_scalar tiny-argument degree-13 Estrin Taylor
// polynomial for |x| < kLog1pTinyMax (|x^14|/14 < 1e-18; preserves signed zero
// and subnormals with or without FMA).
STANLI_BLOCK_ALWAYS_INLINE double log1p_tiny(double x) noexcept {
  const double x2 = x * x;
  const double x4 = x2 * x2;
  const double p23 = madd(x, kLog1pT3, kLog1pT2);
  const double p45 = madd(x, kLog1pT5, kLog1pT4);
  const double p67 = madd(x, kLog1pT7, kLog1pT6);
  const double p89 = madd(x, kLog1pT9, kLog1pT8);
  const double p1011 = madd(x, kLog1pT11, kLog1pT10);
  const double p1213 = madd(x, kLog1pT13, kLog1pT12);
  const double q25 = madd(x2, p45, p23);
  const double q69 = madd(x2, p89, p67);
  const double q1013 = madd(x2, p1213, p1011);
  const double p = madd(x4, madd(x4, q1013, q69), q25);
  return madd(x2, p, x);
}

// Division-free log1p(x) for finite x > -1 (<= 1 ULP):
//   |x| < 1/16: log1p_tiny (Estrin degree-13 Taylor polynomial).
//   |x| >= 1/16: 128-entry kLogTab lookup with exact Sterbenz m - c_i
//                (|r| <= 1/256) and degree-6 Taylor polynomial.
// Falls back to std::log1p for x <= -1, +Inf, and NaN. Shared by StanLIR
// scalar semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double log1p_scalar(double x) noexcept {
  if (!(x > -1.0 && x < std::numeric_limits<double>::infinity()))
    return std::log1p(x);
  if (std::fabs(x) < kLog1pTinyMax) return log1p_tiny(x);
  const double u = 1.0 + x;
  const double c = (x > 1.0) ? (1.0 - (u - x)) : (x - (u - 1.0));
  const uint64_t ix = double_bits(u);
  const int64_t k = static_cast<int64_t>((ix >> 52) & 0x7ff) - 1023;
  const uint64_t mant = ix & 0x000fffffffffffffULL;
  const uint64_t idx = (mant >> 45) & 127;
  const double m = bits_double(mant | 0x3ff0000000000000ULL);
  const double ci =
      bits_double(0x3ff0000000000000ULL | (idx << 45) | (1ULL << 44));
  const LogTabEntry& e = kLogTab[idx];
  const double r = (m - ci) * e.inv_c;
  const double cu =
      (c * bits_double(static_cast<uint64_t>(1023 - k) << 52)) * e.inv_c;
  const double r2 = r * r;
  const double p = r2 * (madd(r, kLog1pT3, kLog1pT2) +
                         r2 * (madd(r, kLog1pT5, kLog1pT4) + r2 * kLog1pT6));
  const double dk = static_cast<double>(k);
  const double hi = dk * kLn2Hi + e.log_hi;
  const double lo = dk * kLn2Lo + e.log_lo + cu + r + p;
  return hi + lo;
}

// Division-free log(x) for positive normal finite x (<= 1 ULP):
//   |x - 1| < 1/16: exact Sterbenz t = x - 1 and log1p_tiny(t) (preserves
//                   log(1.0) == +0.0 and avoids cancellation near 1.0).
//   otherwise: 128-entry kLogTab lookup with exact Sterbenz m - c_i
//              (|r| <= 1/256) and degree-6 Taylor polynomial.
// Falls back to std::log for NaN, <= 0, subnormals, and +Inf. Shared by
// StanLIR scalar semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double log_scalar(double x) noexcept {
  if (!(x >= std::numeric_limits<double>::min() &&
        x < std::numeric_limits<double>::infinity()))
    return std::log(x);
  const double t = x - 1.0;
  if (std::fabs(t) < kLog1pTinyMax) return log1p_tiny(t);
  const uint64_t ix = double_bits(x);
  const int64_t k = static_cast<int64_t>((ix >> 52) & 0x7ff) - 1023;
  const uint64_t mant = ix & 0x000fffffffffffffULL;
  const uint64_t idx = (mant >> 45) & 127;
  const double m = bits_double(mant | 0x3ff0000000000000ULL);
  const double ci =
      bits_double(0x3ff0000000000000ULL | (idx << 45) | (1ULL << 44));
  const LogTabEntry& e = kLogTab[idx];
  const double r = (m - ci) * e.inv_c;
  const double r2 = r * r;
  const double p = r2 * (madd(r, kLog1pT3, kLog1pT2) +
                         r2 * (madd(r, kLog1pT5, kLog1pT4) + r2 * kLog1pT6));
  const double dk = static_cast<double>(k);
  const double hi = dk * kLn2Hi + e.log_hi;
  const double lo = dk * kLn2Lo + e.log_lo + r + p;
  return hi + lo;
}

using veclift::math_tables::kExpm1E10;
using veclift::math_tables::kExpm1E11;
using veclift::math_tables::kExpm1E6;
using veclift::math_tables::kExpm1E7;
using veclift::math_tables::kExpm1E8;
using veclift::math_tables::kExpm1E9;
using veclift::math_tables::kExpm1TinyMax;
using veclift::math_tables::kExpm1ZeroMax;

// Pure mathematical Taylor coefficients of tanh(x) around 0 (generated via
// 80-digit mpmath).
inline constexpr double kTanhZeroMax = 0x1.0p-28;
inline constexpr double kSinhZeroMax = 0x1.0p-28;
inline constexpr double kTanhT3 = -0x1.5555555555555p-2;
inline constexpr double kTanhT5 = 0x1.1111111111111p-3;
inline constexpr double kTanhT7 = -0x1.ba1ba1ba1ba1cp-5;
inline constexpr double kTanhT9 = 0x1.664f4882c10fap-6;
inline constexpr double kTanhT11 = -0x1.226e355e6c23dp-7;
inline constexpr double kTanhT13 = 0x1.d6d3d0e157de0p-9;

// expm1(x) for |x| < kExpm1TinyMax (1/16): Estrin degree-11 Taylor polynomial.
// Preserves +-0.0 and subnormals via kExpm1ZeroMax (2^-54).
STANLI_BLOCK_ALWAYS_INLINE double expm1_tiny_lane(double x) noexcept {
  const double x2 = x * x;
  const double x4 = x2 * x2;
  const double p23 = madd(x, kExpC3, kExpC2);
  const double p45 = madd(x, kExpC5, kExpC4);
  const double p67 = madd(x, kExpm1E7, kExpm1E6);
  const double p89 = madd(x, kExpm1E9, kExpm1E8);
  const double p1011 = madd(x, kExpm1E11, kExpm1E10);
  const double q25 = madd(x2, p45, p23);
  const double q69 = madd(x2, p89, p67);
  const double p = madd(x4, madd(x4, p1011, q69), q25);
  return std::fabs(x) < kExpm1ZeroMax ? x : madd(x2, p, x);
}

// expm1(x) for kExpm1TinyMax <= |x| <= kExpTabMaxAbs (<= 1 ULP): reuses
// kExpTab[128] with madd(s, p, s - 1.0).
STANLI_BLOCK_ALWAYS_INLINE double expm1_tab_lane(double x) noexcept {
  const double z = x * kExpInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = (x - kd * kExpTabHi) - kd * kExpTabLo;
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s = bits_double(e.sbits + (ki << 45));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, kExpC3, kExpC2) +
                   (r2 * r2) * madd(r, kExpC5, kExpC4);
  return madd(s, p, s - 1.0);
}

// expm1(x) for |x| <= kExpTabMaxAbs (<= 1 ULP):
//   |x| < 2^-54: returns x (preserves +-0.0 and subnormals).
//   |x| < 1/16: Estrin degree-11 Taylor polynomial (|x|^12/12! < 1e-23).
//   |x| >= 1/16: reuses kExpTab[128] with madd(s, p, s - 1.0).
// Falls back to std::expm1 for |x| > kExpTabMaxAbs, +-Inf, and NaN. Shared by
// StanLIR scalar semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double expm1_scalar(double x) noexcept {
  const double ax = std::fabs(x);
  if (!(ax <= kExpTabMaxAbs)) return std::expm1(x);
  if (ax < kExpm1TinyMax) return expm1_tiny_lane(x);
  return expm1_tab_lane(x);
}

// sinh(x) for |x| < kExpm1TinyMax (1/16): odd degree-11 Taylor polynomial
// reusing kExpC3/kExpC5/kExpm1E7/E9/E11 (|x|^13/13! < 4e-24; <= 1 ULP).
STANLI_BLOCK_ALWAYS_INLINE double sinh_tiny_lane(double x) noexcept {
  const double x2 = x * x;
  const double p = madd(
      x2, madd(x2, madd(x2, madd(x2, kExpm1E11, kExpm1E9), kExpm1E7), kExpC5),
      kExpC3);
  return std::fabs(x) < kSinhZeroMax ? x : madd(x * x2, p, x);
}

// sinh(x) for kExpm1TinyMax <= |x| <= kExpTabMaxAbs (<= 2 ULP):
// cancellation-free 0.5 * (t + t / (t + 1)) with t = expm1(|x|).
STANLI_BLOCK_ALWAYS_INLINE double sinh_tab_lane(double x) noexcept {
  const double t = expm1_tab_lane(std::fabs(x));
  return std::copysign(0.5 * (t + t / (t + 1.0)), x);
}

// cosh(x) for |x| <= kExpTabMaxAbs (<= 1 ULP): 0.5 * (e + 1 / e) with
// e = exp_tab(|x|). No cancellation anywhere.
STANLI_BLOCK_ALWAYS_INLINE double cosh_tab_lane(double x) noexcept {
  const double e = exp_tab(std::fabs(x));
  return 0.5 * (e + 1.0 / e);
}

// tanh(x) for |x| < kExpm1TinyMax (1/16): odd degree-13 Taylor polynomial
// (|x|^15 * |T15| < 4e-21; <= 1 ULP; preserves +-0.0 and subnormals).
STANLI_BLOCK_ALWAYS_INLINE double tanh_tiny_lane(double x) noexcept {
  const double x2 = x * x;
  const double p = madd(
      x2,
      madd(x2,
           madd(x2, madd(x2, madd(x2, kTanhT13, kTanhT11), kTanhT9), kTanhT7),
           kTanhT5),
      kTanhT3);
  return std::fabs(x) < kTanhZeroMax ? x : madd(x * x2, p, x);
}

// tanh(x) for finite |x| >= kExpm1TinyMax (and +-Inf): single kExpTab lookup
// at -2 * min(|x|, 20). Uses u / (2 - u) with u = -expm1(-2|x|) for |x| < 0.5
// and 1 - 2*em / (1 + em) for |x| >= 0.5 to avoid cancellation near 0 and 1.
// Returns +-1.0 for |x| >= 20.0 (including +-Inf).
STANLI_BLOCK_ALWAYS_INLINE double tanh_tab_lane(double x) noexcept {
  const double a = std::fabs(x);
  const double ax = a < 20.0 ? a : 20.0;
  const double mx = -2.0 * ax;
  const double z = mx * kExpInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = (mx - kd * kExpTabHi) - kd * kExpTabLo;
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s = bits_double(e.sbits + (ki << 45));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, kExpC3, kExpC2) +
                   (r2 * r2) * madd(r, kExpC5, kExpC4);
  const double u = -madd(s, p, s - 1.0);
  const double em = madd(s, p, s);
  const double r_lo = u / (2.0 - u);
  const double r_hi = 1.0 - (2.0 * em) / (1.0 + em);
  const double mag = a >= 20.0 ? 1.0 : (a >= 0.5 ? r_hi : r_lo);
  return std::copysign(mag, x);
}

// sech(x)^2 = 1 / cosh(x)^2 for |x| <= 350.0: computes r = 2e / (1 + e^2) with
// e = exp_tab(-|x|), avoiding overflow and premature 1 - tanh^2 cancellation
// on [19, 350].
STANLI_BLOCK_ALWAYS_INLINE double tanh_slope_lane(double x) noexcept {
  const double e = exp_tab(-std::fabs(x));
  const double r = (2.0 * e) / madd(e, e, 1.0);
  return r * r;
}

// Exact product r * ci where ci = 1 + (2*idx+1)/256 has at most 9 significant
// bits (uses hardware FMA when available, single-operand split otherwise).
STANLI_BLOCK_ALWAYS_INLINE Dd two_prod_ci(double r, double ci) noexcept {
  if constexpr (kBlockMathUseFma) {
    const double p = r * ci;
    return {p, madd(r, ci, -p)};
  } else {
    constexpr double kSplit = 134217729.0;  // 2^27 + 1
    const double cr = kSplit * r;
    const double rh = cr - (cr - r);
    const double rl = r - rh;
    const double p = r * ci;
    return {p, (rh * ci - p) + rl * ci};
  }
}

// Extended-precision log(x) (~85+ bits) for positive normal finite x with
// |x - 1| >= 1/128 using kLogTab[128]. Feeds pow(a, b) so |b * log(a)| <= 700
// stays within 1 ULP even for adversarial exponents.
STANLI_BLOCK_ALWAYS_INLINE Dd log_dd_pow_lane(double x) noexcept {
  const uint64_t ix = double_bits(x);
  const int64_t k = static_cast<int64_t>((ix >> 52) & 0x7ff) - 1023;
  const uint64_t mant = ix & 0x000fffffffffffffULL;
  const uint64_t idx = (mant >> 45) & 127;
  const double m = bits_double(mant | 0x3ff0000000000000ULL);
  const double ci =
      bits_double(0x3ff0000000000000ULL | (idx << 45) | (1ULL << 44));
  const LogTabEntry& e = kLogTab[idx];
  const double f = m - ci;  // exact Sterbenz
  const double r_hi = f * e.inv_c;
  const Dd rc = two_prod_ci(r_hi, ci);
  const double r_lo = ((f - rc.hi) - rc.lo) * e.inv_c;
  // Exact -0.5*r_hi^2 split + two_sum keeps cancellation near 1 + 1/128 tiny.
  const double r2 = r_hi * r_hi;
  const Dd h2 = two_prod(-0.5 * r_hi, r_hi);
  const double p_tail =
      (r2 * r_hi) *
      (kLog1pT3 +
       r_hi *
           (kLog1pT4 +
            r_hi * (kLog1pT5 +
                    r_hi * (kLog1pT6 + r_hi * (kLog1pT7 + r_hi * kLog1pT8)))));
  const double dk = static_cast<double>(k);
  const Dd l0 = two_sum(dk * kLn2Hi, e.log_hi);
  const Dd l1 = two_sum(l0.hi, r_hi);
  const Dd l2 = two_sum(l1.hi, h2.hi);
  const double lo =
      l0.lo + l1.lo + l2.lo + h2.lo + dk * kLn2Lo + e.log_lo + r_lo + p_tail;
  return quick_two_sum(l2.hi, lo);
}

// exp(hi + lo) for |hi| <= 700.0 reusing kExpTab[128].
STANLI_BLOCK_ALWAYS_INLINE double exp_dd_pow_lane(double hi,
                                                  double lo) noexcept {
  const double z = hi * kExpInvLn2N + kRoundShift;
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double r = ((hi - kd * kExpTabHi) - kd * kExpTabLo) + lo;
  const ExpTabEntry& e = kExpTab[ki & 127];
  const double s = bits_double(e.sbits + (ki << 45));
  const double r2 = r * r;
  const double p = e.tail + r + r2 * madd(r, kExpC3, kExpC2) +
                   (r2 * r2) * madd(r, kExpC5, kExpC4);
  return madd(s, p, s);
}

// Exponents handled inline by pow_scalar and veclift JIT constant-exponent pow.
inline constexpr bool is_fast_pow_exp(double y) noexcept {
  return y == 0.0 || y == 1.0 || y == 2.0 || y == -1.0 || y == -2.0 ||
         y == 3.0 || y == -3.0 || y == 4.0 || y == 0.5 || y == -0.5;
}

// Fast scalar pow(x, y) for common exact small integer and half-integer
// exponents; falls back to std::pow outside that set or near overflow,
// underflow, or negative bases for fractional exponents. Shared by StanLIR
// scalar semantics and mirrored op-for-op by veclift JIT for constant y.
STANLI_BLOCK_ALWAYS_INLINE double pow_scalar(double x, double y) noexcept {
  if (std::fabs(y) <= 4.0) {
    const double y2 = y + y;
    const int k = static_cast<int>(y2);
    if (static_cast<double>(k) == y2) {
      switch (k) {
        case 0:
          return 1.0;
        case 2:
          return x;
        case 4:
          return x * x;
        case -2:
          return 1.0 / x;
        case 6:
          return (x * x) * x;
        case 8: {
          const double x2 = x * x;
          return x2 * x2;
        }
        case -4: {
          const double t = x * x;
          if (t >= std::numeric_limits<double>::min() &&
              t < std::numeric_limits<double>::infinity())
            return 1.0 / t;
          break;
        }
        case -6: {
          const double t = (x * x) * x;
          const double at = std::fabs(t);
          if (at >= std::numeric_limits<double>::min() &&
              at < std::numeric_limits<double>::infinity())
            return 1.0 / t;
          break;
        }
        case 1:
          return x >= 0.0 ? std::sqrt(x + 0.0) : std::pow(x, y);
        case -1:
          return x >= 0.0 ? 1.0 / std::sqrt(x + 0.0) : std::pow(x, y);
        default:
          break;
      }
    }
  }
  return std::pow(x, y);
}

// ---------------------------------------------------------------------------
// Portable SIMD elementary math: sin, cos, tan, atan, atan2, asin, acos, erf.
// All polynomial and Lambert continued-fraction rational coefficients below
// are freshly generated from exact mathematical definitions via 100-digit
// mpmath (no third-party constants copied).
// ---------------------------------------------------------------------------

// Cody-Waite 3-part pi/2 constants (33 + 33 + 53 = 119 bits): kd * kPiO2_1 and
// kd * kPiO2_2 are exact for |kd| <= 2^19 (|x| <= kTrigFastMax = 2^19).
inline constexpr double kTrigFastMax = 0x1.0p19;
inline constexpr double kTrigNearZeroMax = 0x1.0p-27;
inline constexpr double kTrigCancelGuard = 0x1.0p-30;
inline constexpr double kTwoOverPi = 0x1.45f306dc9c883p-1;
inline constexpr double kPiO2_1 = 0x1.921fb54400000p+0;
inline constexpr double kPiO2_2 = 0x1.0b4611a600000p-34;
inline constexpr double kPiO2_3 = 0x1.3198a2e037073p-69;

inline constexpr double kPiHi = 0x1.921fb54442d18p+1;
inline constexpr double kPiLo = 0x1.1a62633145c07p-53;
inline constexpr double kPiO2Hi = 0x1.921fb54442d18p+0;
inline constexpr double kPiO2Lo = 0x1.1a62633145c07p-54;
inline constexpr double kTanPiO8 = 0x1.a827999fcef32p-2;
inline constexpr double kTan3PiO8 = 0x1.3504f333f9de6p+1;
inline constexpr double kTwoOverSqrtPiHi = 0x1.20dd750429b6dp+0;
inline constexpr double kTwoOverSqrtPiLo = 0x1.1ae3a914fed80p-56;

// Chebyshev minimax for (sin(r)/r - 1)/r^2 on [0, (pi/4)^2], max rel err 7e-21.
inline constexpr double kSinC1 = -0x1.5555555555555p-3;
inline constexpr double kSinC2 = 0x1.1111111111110p-7;
inline constexpr double kSinC3 = -0x1.a01a01a019938p-13;
inline constexpr double kSinC4 = 0x1.71de3a5460a17p-19;
inline constexpr double kSinC5 = -0x1.ae645412d7c83p-26;
inline constexpr double kSinC6 = 0x1.61217f18c2927p-33;
inline constexpr double kSinC7 = -0x1.ab17db2f2454bp-41;

// Chebyshev minimax for (cos(r) - 1 + 0.5*r^2)/r^4 on [0, (pi/4)^2],
// max abs err 4.9e-19.
inline constexpr double kCosC1 = 0x1.5555555555555p-5;
inline constexpr double kCosC2 = -0x1.6c16c16c16967p-10;
inline constexpr double kCosC3 = 0x1.a01a019f4ebc8p-16;
inline constexpr double kCosC4 = -0x1.27e4fa17e834bp-22;
inline constexpr double kCosC5 = 0x1.1eeb68f65afa5p-29;
inline constexpr double kCosC6 = -0x1.907dabea175ddp-37;

// Chebyshev minimax for (atan(t)/t - 1)/t^2 on [0, tan(pi/8)^2],
// max rel err 5.3e-18.
inline constexpr double kAtanC1 = -0x1.5555555555555p-2;
inline constexpr double kAtanC2 = 0x1.999999999937bp-3;
inline constexpr double kAtanC3 = -0x1.24924924384f6p-3;
inline constexpr double kAtanC4 = 0x1.c71c718681e47p-4;
inline constexpr double kAtanC5 = -0x1.745d0b587715cp-4;
inline constexpr double kAtanC6 = 0x1.3b126712f995bp-4;
inline constexpr double kAtanC7 = -0x1.10faad2c3c903p-4;
inline constexpr double kAtanC8 = 0x1.dfe9b40b7ab76p-5;
inline constexpr double kAtanC9 = -0x1.a0aa7efdfe697p-5;
inline constexpr double kAtanC10 = 0x1.4190f7be36a8cp-5;
inline constexpr double kAtanC11 = -0x1.3a9d3ecd55026p-6;

// Chebyshev minimax for (asin(s)/s - 1)/s^2 on [0, 0.25], max rel err 3.5e-18.
inline constexpr double kAsinC1 = 0x1.5555555555556p-3;
inline constexpr double kAsinC2 = 0x1.3333333332e87p-4;
inline constexpr double kAsinC3 = 0x1.6db6db6e3844bp-5;
inline constexpr double kAsinC4 = 0x1.f1c71c19f8d29p-6;
inline constexpr double kAsinC5 = 0x1.6e8bb25868b49p-6;
inline constexpr double kAsinC6 = 0x1.1c4d28ea04196p-6;
inline constexpr double kAsinC7 = 0x1.c9d07d4d03ddbp-7;
inline constexpr double kAsinC8 = 0x1.78186416c6a4ep-7;
inline constexpr double kAsinC9 = 0x1.529a9bba29802p-7;
inline constexpr double kAsinC10 = 0x1.62c22a53244ebp-8;
inline constexpr double kAsinC11 = 0x1.1f0750c0651fcp-6;
inline constexpr double kAsinC12 = -0x1.ec92eb603f636p-7;
inline constexpr double kAsinC13 = 0x1.d924a1e3b6e41p-6;

// Chebyshev minimax for (erf(x)/x - 2/sqrt(pi))/x^2 on [0, 1.25^2],
// max rel err 3.2e-18.
inline constexpr double kErfNearMax = 1.25;
inline constexpr double kErfOneMax = 6.0;
inline constexpr double kErfC1 = -0x1.812746b0379e7p-2;
inline constexpr double kErfC2 = 0x1.ce2f21a042bbep-4;
inline constexpr double kErfC3 = -0x1.b82ce31287709p-6;
inline constexpr double kErfC4 = 0x1.565bcd0e228a9p-8;
inline constexpr double kErfC5 = -0x1.c02db3efbc5f4p-11;
inline constexpr double kErfC6 = 0x1.f9a324b5fd75fp-14;
inline constexpr double kErfC7 = -0x1.f4d229216ac42p-17;
inline constexpr double kErfC8 = 0x1.b9e3c2cb34aafp-20;
inline constexpr double kErfC9 = -0x1.5f54a0f881c90p-23;
inline constexpr double kErfC10 = 0x1.fafed0670536ep-27;
inline constexpr double kErfC11 = -0x1.4918b05277817p-30;
inline constexpr double kErfC12 = 0x1.657be5274e4e8p-34;
inline constexpr double kErfC13 = -0x1.e610df07917fbp-39;

struct TrigRed {
  double r_hi;
  double r_lo;
  double p2_abs;
  uint64_t q;
};

// Fast Cody-Waite reduction x = k*(pi/2) + (r_hi + r_lo) with r in [-pi/4,
// pi/4], valid for |x| <= kTrigFastMax. Exact whenever |r_hi| >= |kd * kPiO2_2|
// (enforced by trig_fast_ok). Preserves exact +-0.0.
STANLI_BLOCK_ALWAYS_INLINE TrigRed trig_reduce(double x) noexcept {
  const double z = madd(x, kTwoOverPi, kRoundShift);
  const double kd = z - kRoundShift;
  const uint64_t ki = double_bits(z) - double_bits(kRoundShift);
  const double t1 = madd(-kd, kPiO2_1, x);
  const double p2 = kd * kPiO2_2;
  const double r_hi = t1 - p2;
  const double r_lo = madd(-kd, kPiO2_3, (t1 - r_hi) - p2);
  return {r_hi, r_lo, std::fabs(p2), ki};
}

inline constexpr double kTrigPiO4 = 0x1.921fb54442d18p-1;

STANLI_BLOCK_ALWAYS_INLINE double sin_estrin_lane(double r_hi, double r2,
                                                  double r4,
                                                  double r_lo) noexcept {
  const double p12 = madd(r2, kSinC2, kSinC1);
  const double p34 = madd(r2, kSinC4, kSinC3);
  const double p56 = madd(r2, kSinC6, kSinC5);
  const double p = madd(r4, madd(r4, madd(r4, kSinC7, p56), p34), p12);
  return r_hi + madd(r_hi * r2, p, madd(-0.5 * r2, r_lo, r_lo));
}

STANLI_BLOCK_ALWAYS_INLINE double cos_estrin_lane(double r_hi, double r2,
                                                  double r4,
                                                  double r_lo) noexcept {
  const double p12 = madd(r2, kCosC2, kCosC1);
  const double p34 = madd(r2, kCosC4, kCosC3);
  const double p56 = madd(r2, kCosC6, kCosC5);
  const double p = madd(r4, madd(r4, p56, p34), p12);
  const Dd w = quick_two_sum(1.0, -0.5 * r2);
  return w.hi + (w.lo + madd(r4, p, -(r_hi * r_lo)));
}

STANLI_BLOCK_ALWAYS_INLINE bool trig_fast_ok(double x,
                                             const TrigRed& t) noexcept {
  const double ax = std::fabs(x);
  return (ax <= kTrigFastMax) &
         !((ax > 1.0) & (std::fabs(t.r_hi) < kTrigCancelGuard + t.p2_abs));
}

// Fast sin(x) for |x| <= kTrigFastMax (and no extreme near-pi/2 cancellation).
// Preserves +-0.0 and subnormals.
STANLI_BLOCK_ALWAYS_INLINE double sin_fast_lane(double x,
                                                const TrigRed& t) noexcept {
  const double r2 = t.r_hi * t.r_hi;
  const double r4 = r2 * r2;
  const double sv = sin_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double cv = cos_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double mag = (t.q & 1u) ? cv : sv;
  const double signed_v = (t.q & 2u) ? -mag : mag;
  return std::fabs(x) < kTrigNearZeroMax ? x : signed_v;
}

// Fast cos(x) for |x| <= kTrigFastMax (and no extreme near-pi/2 cancellation).
STANLI_BLOCK_ALWAYS_INLINE double cos_fast_lane(const TrigRed& t) noexcept {
  const double r2 = t.r_hi * t.r_hi;
  const double r4 = r2 * r2;
  const double sv = sin_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double cv = cos_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double mag = (t.q & 1u) ? sv : cv;
  return ((t.q + 1u) & 2u) ? -mag : mag;
}

// Fast tan(x) reusing sin_estrin_lane / cos_estrin_lane (<= 1.7 ULP vs mpmath,
// zero extra constants).
STANLI_BLOCK_ALWAYS_INLINE double tan_fast_lane(double x,
                                                const TrigRed& t) noexcept {
  const double r2 = t.r_hi * t.r_hi;
  const double r4 = r2 * r2;
  const double s = sin_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double c = cos_estrin_lane(t.r_hi, r2, r4, t.r_lo);
  const double v = (t.q & 1u) ? (-c / s) : (s / c);
  return std::fabs(x) < kTrigNearZeroMax ? x : v;
}

// Odd degree-21 minimax polynomial atan(t) for |t| <= tan(pi/8).
STANLI_BLOCK_ALWAYS_INLINE double atan_core_lane(double t) noexcept {
  const double t2 = t * t;
  const double t4 = t2 * t2;
  const double p12 = madd(t2, kAtanC2, kAtanC1);
  const double p34 = madd(t2, kAtanC4, kAtanC3);
  const double p56 = madd(t2, kAtanC6, kAtanC5);
  const double p78 = madd(t2, kAtanC8, kAtanC7);
  const double p910 = madd(t2, kAtanC10, kAtanC9);
  const double q14 = madd(t4, p34, p12);
  const double q58 = madd(t4, p78, p56);
  const double q911 = madd(t4, kAtanC11, p910);
  const double p = madd(t4 * t4, madd(t4 * t4, q911, q58), q14);
  return madd(t * t2, p, t);
}

// Branch-free atan(x) for every double (including +-0.0, subnormals, +-Inf,
// NaN) via 3-region reduction onto [-tan(pi/8), tan(pi/8)]. Uses exact
// two_sum/two_prod residual for the (a - 1) / (a + 1) transform so accuracy
// stays <= 1 ULP everywhere (including near tan(pi/8)).
STANLI_BLOCK_ALWAYS_INLINE double atan_lane(double x) noexcept {
  const double a = std::fabs(x);
  const bool r0 = a <= kTanPiO8;
  const bool r2 = a > kTan3PiO8;
  const bool r1 = !r0 & !r2;
  const double num = r0 ? a : (r2 ? -1.0 : a - 1.0);
  const Dd den = r1 ? two_sum(a, 1.0) : Dd{r0 ? 1.0 : a, 0.0};
  const double inv_d = r0 ? 1.0 : (1.0 / den.hi);
  const double t = r0 ? a : (num * inv_d);
  const Dd tp = two_prod(-t, den.hi);
  const double t_lo = r1 ? (((tp.hi + num) + tp.lo) - t * den.lo) * inv_d : 0.0;
  const double off_hi = r0 ? 0.0 : (r2 ? kPiO2Hi : 0.5 * kPiO2Hi);
  const double off_lo = r0 ? 0.0 : (r2 ? kPiO2Lo : 0.5 * kPiO2Lo);
  const double tv = atan_core_lane(t);
  const double corr = t_lo * madd(-t, t, 1.0);
  const Dd s = quick_two_sum(off_hi, tv);
  const double mag = s.hi + (s.lo + (off_lo + corr));
  const double res = std::copysign(mag, x);
  return a == a ? (a < kTrigNearZeroMax ? x : res) : x;
}

// atan(r) for r in [0, 1] (used by atan2_fast_lane after swap so r <= 1).
STANLI_BLOCK_ALWAYS_INLINE double atan_unit_lane(double r) noexcept {
  const bool hi = r > kTanPiO8;
  const double num = hi ? r - 1.0 : r;
  const Dd den = hi ? two_sum(r, 1.0) : Dd{1.0, 0.0};
  const double inv_d = hi ? (1.0 / den.hi) : 1.0;
  const double t = hi ? (num * inv_d) : r;
  const Dd tp = two_prod(-t, den.hi);
  const double t_lo = hi ? (((tp.hi + num) + tp.lo) - t * den.lo) * inv_d : 0.0;
  const double off_hi = hi ? 0.5 * kPiO2Hi : 0.0;
  const double off_lo = hi ? 0.5 * kPiO2Lo : 0.0;
  const double tv = atan_core_lane(t);
  const double corr = t_lo * madd(-t, t, 1.0);
  const Dd s = quick_two_sum(off_hi, tv);
  return s.hi + (s.lo + (off_lo + corr));
}

// Fast branch-free atan2(y, x) for finite nonzero (y, x).
STANLI_BLOCK_ALWAYS_INLINE double atan2_fast_lane(double y, double x) noexcept {
  const double ay = std::fabs(y);
  const double ax = std::fabs(x);
  const bool swap = ay > ax;
  const double num = swap ? ax : ay;
  const double den = swap ? ay : ax;
  const double r = num / den;
  const double a = atan_unit_lane(r);
  const bool xneg = (double_bits(x) >> 63) != 0;
  const double mag =
      swap ? (xneg ? (kPiO2Hi + a) + kPiO2Lo : (kPiO2Hi - a) + kPiO2Lo)
           : (xneg ? (kPiHi - a) + kPiLo : a);
  return std::copysign(mag, y);
}

// asin(s) - s = s^3 * P(s^2) on s in [0, 0.5].
STANLI_BLOCK_ALWAYS_INLINE double asin_tail_lane(double s) noexcept {
  const double s2 = s * s;
  const double s4 = s2 * s2;
  const double s8 = s4 * s4;
  const double p12 = madd(s2, kAsinC2, kAsinC1);
  const double p34 = madd(s2, kAsinC4, kAsinC3);
  const double p56 = madd(s2, kAsinC6, kAsinC5);
  const double p78 = madd(s2, kAsinC8, kAsinC7);
  const double p910 = madd(s2, kAsinC10, kAsinC9);
  const double p1112 = madd(s2, kAsinC12, kAsinC11);
  const double q14 = madd(s4, p34, p12);
  const double q58 = madd(s4, p78, p56);
  const double q912 = madd(s4, p1112, p910);
  const double q = madd(s8, madd(s8, kAsinC13, q912), q58);
  return (s * s2) * madd(s8, q, q14);
}

// Branch-free asin(x) for |x| <= 1.0 (preserves +-0.0 and subnormals).
STANLI_BLOCK_ALWAYS_INLINE double asin_fast_lane(double x) noexcept {
  const double a = std::fabs(x);
  const bool hi = a > 0.5;
  const double s = hi ? std::sqrt(0.5 * (1.0 - a)) : a;
  const double tail = asin_tail_lane(s);
  const double lo_v = a + tail;
  const Dd w = two_sum(kPiO2Hi, -2.0 * s);
  const double hi_v = w.hi + (w.lo + (kPiO2Lo - 2.0 * tail));
  const double res = std::copysign(hi ? hi_v : lo_v, x);
  return a < kTrigNearZeroMax ? x : res;
}

// Branch-free acos(x) for |x| <= 1.0 (exact +0.0 at x = 1.0, full precision
// as x -> 1^- via half-angle sqrt((1 - x) / 2)).
STANLI_BLOCK_ALWAYS_INLINE double acos_fast_lane(double x) noexcept {
  const double a = std::fabs(x);
  const bool hi = a > 0.5;
  const double s = hi ? std::sqrt(0.5 * (1.0 - a)) : x;
  const double tail = asin_tail_lane(s);
  const Dd wl = two_sum(kPiO2Hi, -x);
  const double lo_v = wl.hi + (wl.lo + (kPiO2Lo - tail));
  const double pos_hi = 2.0 * (s + tail);
  const Dd wn = two_sum(kPiHi, -2.0 * s);
  const double neg_hi = wn.hi + (wn.lo + (kPiLo - 2.0 * tail));
  return hi ? (x >= 0.0 ? pos_hi : neg_hi) : lo_v;
}

// Odd degree-25 minimax polynomial for erf(x) on |x| < 1.25. Preserves +-0.0
// and subnormal linearity erf(x) ~ (2/sqrt(pi)) * x.
STANLI_BLOCK_ALWAYS_INLINE double erf_near_lane(double x) noexcept {
  const double x2 = x * x;
  const double x4 = x2 * x2;
  const double x8 = x4 * x4;
  const double p12 = madd(x2, kErfC2, kErfC1);
  const double p34 = madd(x2, kErfC4, kErfC3);
  const double p56 = madd(x2, kErfC6, kErfC5);
  const double p78 = madd(x2, kErfC8, kErfC7);
  const double p910 = madd(x2, kErfC10, kErfC9);
  const double p1112 = madd(x2, kErfC12, kErfC11);
  const double q14 = madd(x4, p34, p12);
  const double q58 = madd(x4, p78, p56);
  const double q912 = madd(x4, p1112, p910);
  const double p = madd(x8, madd(x8, kErfC13, q912), q58);
  const double q = madd(x8, p, q14);
  const Dd p0 = two_prod(x, kTwoOverSqrtPiHi);
  const double r = p0.hi + (p0.lo + madd(x * x2, q, x * kTwoOverSqrtPiLo));
  return std::fabs(x) < kTrigNearZeroMax ? x * kTwoOverSqrtPiHi : r;
}

// ---------------------------------------------------------------------------
// Single 513-entry integer lgamma lookup table: table[k] = lgamma(k) for
// k = 1..512, table[0] = +inf.
// ---------------------------------------------------------------------------

inline constexpr int kLgammaIntTableN = 513;

// Thread-safe lgamma helper: glibc's std::lgamma writes the global signgam,
// whereas POSIX lgamma_r stores the sign in a local variable. Windows/MinGW
// lacks lgamma_r, and ucrt std::lgamma has no signgam.
inline double lgamma_reentrant(double x) noexcept {
#if !defined(_WIN32) && !defined(__MINGW32__)
  int sign = 1;
  return ::lgamma_r(x, &sign);
#else
  return std::lgamma(x);
#endif
}

inline const double* lgamma_int_table() noexcept {
  struct Table {
    double v[kLgammaIntTableN];
  };
  static const Table kLgammaIntTable = []() {
    Table t{};
    t.v[0] = std::numeric_limits<double>::infinity();
    for (int k = 1; k < kLgammaIntTableN; ++k)
      t.v[k] = lgamma_reentrant(static_cast<double>(k));
    return t;
  }();
  return kLgammaIntTable.v;
}

// lgamma(y + 1) = log(y!) for non-negative integer y, backed by
// lgamma_int_table(). Checks bounds before adding 1 so INT_MAX cannot
// trigger signed integer overflow.
inline double lgamma_factorial(int y) noexcept {
  if (y >= 0 && y < kLgammaIntTableN - 1)
    return lgamma_int_table()[static_cast<size_t>(y + 1)];
  return lgamma_reentrant(static_cast<double>(y) + 1.0);
}

}  // namespace block_math
}  // namespace stanli

#endif
