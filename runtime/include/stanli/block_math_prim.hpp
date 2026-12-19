// Lightweight stdlib-only primitives for 64-lane block math:
//   - CompensatedSum (overflow-safe Knuth TwoSum + 64-lane chunk reduction)
//   - Single 513-entry integer lgamma lookup table + lgamma_factorial
//   - Branch-free polynomial primitives (madd, exp_normal, log_normal,
//     log1p_unit) shared by WASM SIMD128 block helpers and fused_glm_math.hpp
//
// Zero Eigen, Boost, TBB, SUNDIALS, or Stan Math headers.
#ifndef STANLI_BLOCK_MATH_PRIM_HPP
#define STANLI_BLOCK_MATH_PRIM_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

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

// Knuth two-sum exact rounding error of s = fl(a + b).
STANLI_BLOCK_ALWAYS_INLINE double two_sum_err(double a, double b,
                                              double s) noexcept {
  const double b_part = s - a;
  return (a - (s - b_part)) + (b - b_part);
}

// A sum with overflow-safe Knuth two-sum error term, added in order. The plain
// sum alongside it decides once a term is not finite; a sum of one term is
// that term, -0 and NaN payloads included. Includes cold scaled TwoSum error
// recovery when |sum + x| is finite but unscaled two_sum_err overflows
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
    if (std::isfinite(s)) {
      double err = two_sum_err(sum, x, s);
      if (!std::isfinite(err)) {
        err = 2.0 * two_sum_err(0.5 * sum, 0.5 * x, 0.5 * s);
      }
      error += err;
    }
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
        double err = two_sum_err(sum, cs, ns);
        if (!std::isfinite(err)) {
          err = 2.0 * two_sum_err(0.5 * sum, 0.5 * cs, 0.5 * ns);
        }
        const double ne = error + err;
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

  void add_block(const double* buf, int nb) {
    if (nb == kB) {
      add_chunk_64(buf);
      return;
    }
    for (int i = 0; i < nb; ++i) add(buf[i]);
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
  return std::fma(a, b, c);
}
#else
inline constexpr bool kBlockMathUseFma = false;
STANLI_BLOCK_ALWAYS_INLINE double madd(double a, double b, double c) noexcept {
  return a * b + c;
}
#endif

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
inline constexpr double kRoundShift = 6755399441055744.0;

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
inline constexpr double kExpNormalMaxAbs = 700.0;
inline constexpr double kExpNormalInvLn2 = 1.44269504088896338700e+00;
// fdlibm's split of ln 2: kLn2Hi has 32 trailing zero bits, so k * kLn2Hi
// is exact for |k| < 2^20.
inline constexpr double kExpNormalLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kExpNormalLn2Lo = 1.90821492927058770002e-10;
inline constexpr double kExpNormalP2 = 0.5;
inline constexpr double kExpNormalP3 = 1.0 / 6.0;
inline constexpr double kExpNormalP4 = 1.0 / 24.0;
inline constexpr double kExpNormalP5 = 1.0 / 120.0;
inline constexpr double kExpNormalP6 = 1.0 / 720.0;
inline constexpr double kExpNormalP7 = 1.0 / 5040.0;
inline constexpr double kExpNormalP8 = 1.0 / 40320.0;
inline constexpr double kExpNormalP9 = 1.0 / 362880.0;
inline constexpr double kExpNormalP10 = 1.0 / 3628800.0;
inline constexpr double kExpNormalP11 = 1.0 / 39916800.0;
inline constexpr double kExpNormalP12 = 1.0 / 479001600.0;
inline constexpr double kExpNormalP13 = 1.0 / 6227020800.0;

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

// 2^(i/128) for i = 0..127 as a double s (sbits: its bits minus i << 45)
// and the rounding error of s relative to it (tail).
struct ExpTabEntry {
  double tail;
  uint64_t sbits;
};
static_assert(sizeof(ExpTabEntry) == 16, "ExpTabEntry must be 16 bytes");
static_assert(offsetof(ExpTabEntry, tail) == 0,
              "ExpTabEntry::tail must be at offset 0");
static_assert(offsetof(ExpTabEntry, sbits) == 8,
              "ExpTabEntry::sbits must be at offset 8");
alignas(64) inline constexpr ExpTabEntry kExpTab[128] = {
#include <stanli/block_math_tables.inc>
};

// Shared exp_tab / exp_scalar constants (also consumed by the veclift JIT).
inline constexpr double kExpTabMaxAbs = 700.0;
inline constexpr double kExpInvLn2N = 0x1.71547652b82fep+7;  // 128 / ln 2
inline constexpr double kExpTabHi = 0x1.62e42fee00000p-8;
inline constexpr double kExpTabLo = 0x1.a39ef35793c76p-40;
inline constexpr double kExpC2 = 0.5;
inline constexpr double kExpC3 = 1.0 / 6.0;
inline constexpr double kExpC4 = 1.0 / 24.0;
inline constexpr double kExpC5 = 1.0 / 120.0;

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

// 128-entry log table for log1p_scalar: midpoint c_i = 1 + (i + 0.5)/128.
// inv_c = 1/c_i, (log_hi, log_lo) = log(c_i) to 106 bits.
struct LogTabEntry {
  double inv_c;
  double log_hi;
  double log_lo;
};
static_assert(sizeof(LogTabEntry) == 24, "LogTabEntry must be 24 bytes");
static_assert(offsetof(LogTabEntry, inv_c) == 0,
              "LogTabEntry::inv_c must be at offset 0");
static_assert(offsetof(LogTabEntry, log_hi) == 8,
              "LogTabEntry::log_hi must be at offset 8");
static_assert(offsetof(LogTabEntry, log_lo) == 16,
              "LogTabEntry::log_lo must be at offset 16");
alignas(64) inline constexpr LogTabEntry kLogTab[128] = {
#include <stanli/block_math_log_tables.inc>
};

// Shared log1p_scalar constants (also consumed by the veclift JIT).
inline constexpr double kLog1pTinyMax = 0.0625;
inline constexpr double kLog1pT2 = -0.5;
inline constexpr double kLog1pT3 = 1.0 / 3.0;
inline constexpr double kLog1pT4 = -0.25;
inline constexpr double kLog1pT5 = 1.0 / 5.0;
inline constexpr double kLog1pT6 = -1.0 / 6.0;
inline constexpr double kLog1pT7 = 1.0 / 7.0;
inline constexpr double kLog1pT8 = -1.0 / 8.0;
inline constexpr double kLog1pT9 = 1.0 / 9.0;
inline constexpr double kLog1pT10 = -1.0 / 10.0;
inline constexpr double kLog1pT11 = 1.0 / 11.0;
inline constexpr double kLog1pT12 = -1.0 / 12.0;
inline constexpr double kLog1pT13 = 1.0 / 13.0;

// Shared fdlibm split of ln 2 (kLn2Hi has 32 trailing zero bits) and
// e_log.c / s_log1p.c minimax coefficients (shared by log_normal, log1p_unit).
inline constexpr double kLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kLn2Lo = 1.90821492927058770002e-10;
inline constexpr uint64_t kLogMagic = 0x00095f619980c433ULL;
inline constexpr double kLog1pLp1 = 6.666666666666735130e-01;
inline constexpr double kLog1pLp2 = 3.999999999940941908e-01;
inline constexpr double kLog1pLp3 = 2.857142874366239149e-01;
inline constexpr double kLog1pLp4 = 2.222219843214978396e-01;
inline constexpr double kLog1pLp5 = 1.818357216161805012e-01;
inline constexpr double kLog1pLp6 = 1.531383769920937332e-01;
inline constexpr double kLog1pLp7 = 1.479819860511658591e-01;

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

inline constexpr double kLog1pUnitSqrt2 = 1.41421356237309514547e+00;
inline constexpr double kLog1pUnitCorrScale = 0.6;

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

// Division-free log1p(x) for finite x > -1 (<= 1 ULP):
//   |x| < 1/16: Estrin degree-13 Taylor polynomial (|x^14|/14 < 1e-18;
//               preserves signed zero and subnormals with or without FMA).
//   |x| >= 1/16: 128-entry kLogTab lookup with exact Sterbenz m - c_i
//                (|r| <= 1/256) and degree-6 Taylor polynomial.
// Falls back to std::log1p for x <= -1, +Inf, and NaN. Shared by StanLIR
// scalar semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double log1p_scalar(double x) noexcept {
  if (!(x > -1.0 && x < std::numeric_limits<double>::infinity()))
    return std::log1p(x);
  if (std::fabs(x) < kLog1pTinyMax) {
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

// ---------------------------------------------------------------------------
// Single 513-entry integer lgamma lookup table: table[k] = lgamma(k) for
// k = 1..512, table[0] = +inf.
// ---------------------------------------------------------------------------

inline constexpr int kLgammaIntTableN = 513;

inline const double* lgamma_int_table() noexcept {
  struct Table {
    double v[kLgammaIntTableN];
  };
  static const Table kLgammaIntTable = []() {
    Table t{};
    t.v[0] = std::numeric_limits<double>::infinity();
    for (int k = 1; k < kLgammaIntTableN; ++k)
      t.v[k] = std::lgamma(static_cast<double>(k));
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
  return std::lgamma(static_cast<double>(y) + 1.0);
}

}  // namespace block_math
}  // namespace stanli

#endif
