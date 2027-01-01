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
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#if !defined(_WIN32) && !defined(__MINGW32__)
#include <math.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include <stanli/block_math_formulas.hpp>
#include <stanli/avx2_dispatch.hpp>
#include <veclift/math_formulas.hpp>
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

// Canonical block-math operation families governed by BlockMathPolicy.
enum class BlockMathOp : uint8_t {
  Exp,
  Log,
  Log1p,
  Log1m,
  Other,
};

// Concrete evaluator selected by BlockMathPolicy::describe().
enum class BlockMathEval : uint8_t {
  Eigen,
  Poly,
  WasmPoly,
  ScalarLibm,
};

// Domain/exception contract paired with a block-math evaluator.
enum class BlockMathSpecial : uint8_t {
  NormalRange,
  UnitLog1p,
  Log1m,
};

struct BlockMathDescriptor {
  BlockMathEval eval;
  bool use_fma;
  BlockMathSpecial special;
};

// Single source of truth for concrete block-math evaluator selection, FMA
// usage, and special-value handling across block_math.cpp and veclift JIT.
struct BlockMathPolicy {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
  static constexpr bool kUseFma = true;
#else
  static constexpr bool kUseFma = false;
#endif
#if defined(__wasm_simd128__)
  static constexpr bool kIsWasm = true;
#else
  static constexpr bool kIsWasm = false;
#endif
#if defined(__wasm_simd128__) || (defined(__x86_64__) && !defined(__AVX2__))
  static constexpr bool kUsePolyAll = true;
#else
  static constexpr bool kUsePolyAll = false;
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
  static constexpr bool kIsArm64 = true;
#else
  static constexpr bool kIsArm64 = false;
#endif

  static constexpr BlockMathDescriptor describe(BlockMathOp op) noexcept {
    switch (op) {
      case BlockMathOp::Exp:
        return {(kUsePolyAll || kIsArm64) ? BlockMathEval::Poly
                                          : BlockMathEval::Eigen,
                kUseFma, BlockMathSpecial::NormalRange};
      case BlockMathOp::Log1p:
        return {(kUsePolyAll || kIsArm64) ? BlockMathEval::Poly
                                          : BlockMathEval::Eigen,
                kUseFma, BlockMathSpecial::UnitLog1p};
      case BlockMathOp::Log1m:
        return {kIsWasm ? BlockMathEval::WasmPoly
                        : (kUsePolyAll ? BlockMathEval::ScalarLibm
                                       : BlockMathEval::Eigen),
                kUseFma, BlockMathSpecial::Log1m};
      case BlockMathOp::Log:
      case BlockMathOp::Other:
        return {kUsePolyAll ? BlockMathEval::Poly : BlockMathEval::Eigen,
                kUseFma, BlockMathSpecial::NormalRange};
    }
    return {kUsePolyAll ? BlockMathEval::Poly : BlockMathEval::Eigen, kUseFma,
            BlockMathSpecial::NormalRange};
  }

  static constexpr bool use_fma(BlockMathOp op = BlockMathOp::Other) noexcept {
    return describe(op).use_fma;
  }

  static constexpr bool use_poly_all() noexcept { return kUsePolyAll; }

  static constexpr bool use_poly(BlockMathOp op) noexcept {
    const BlockMathEval ev = describe(op).eval;
    return ev != BlockMathEval::Eigen;
  }
};

// A fused multiply-add where the hardware has one. Baseline x86-64 has none,
// and std::fma is then a library call; the unfused form costs at most about
// one more rounding in the polynomials.
STANLI_BLOCK_ALWAYS_INLINE double madd(double a, double b, double c) noexcept {
  if constexpr (BlockMathPolicy::kUseFma) {
#if defined(__clang__) && __has_builtin(__builtin_elementwise_fma)
    return __builtin_elementwise_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
  } else {
    return a * b + c;
  }
}

// ---------------------------------------------------------------------------
// Double-double (Dd) arithmetic built on TwoSum and
// BlockMathPolicy::use_fma()-guarded TwoProd (Veltkamp-Dekker fallback keeps
// baseline x86-64 free of FMA/libm).
// ---------------------------------------------------------------------------

// kTwoOverSqrtPi lives in block_math_formulas.hpp.

struct Dd {
  double hi = 0.0;
  double lo = 0.0;
};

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

STANLI_BLOCK_ALWAYS_INLINE Dd quick_two_sum(double a, double b) noexcept;
STANLI_BLOCK_ALWAYS_INLINE Dd two_sum(double a, double b) noexcept;
STANLI_BLOCK_ALWAYS_INLINE Dd two_prod(double a, double b) noexcept;
STANLI_BLOCK_ALWAYS_INLINE Dd two_prod_dekker(double a, double b) noexcept;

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
using veclift::math_tables::kLogTab;
using veclift::math_tables::LogTabEntry;

// Minimal C++ Ops policy for veclift::math_formulas (single source of truth
// with veclift::math::MathEmitter).
namespace formulas {
struct CoreScalarOps {
  using F = double;
  using I = uint64_t;
  using M = bool;
  static constexpr bool kUseFma = BlockMathPolicy::use_fma();
  static constexpr bool kScalarShortCircuit = true;
  STANLI_BLOCK_ALWAYS_INLINE static constexpr bool has_fma() noexcept {
    return kUseFma;
  }

  STANLI_BLOCK_ALWAYS_INLINE static uint32_t high_word(double x) noexcept {
    return static_cast<uint32_t>(double_bits(x) >> 32);
  }
#define STANLI_BM_OP1(name, ret, arg, expr) \
  STANLI_BLOCK_ALWAYS_INLINE static ret name(arg a) noexcept { return expr; }
#define STANLI_BM_OP2(name, ret, t1, t2, expr)                      \
  STANLI_BLOCK_ALWAYS_INLINE static ret name(t1 a, t2 b) noexcept { \
    return expr;                                                    \
  }
  STANLI_BM_OP1(f, double, double, a)
  STANLI_BM_OP1(i, uint64_t, int64_t, static_cast<uint64_t>(a))
  STANLI_BM_OP2(add, double, double, double, a + b)
  STANLI_BM_OP2(sub, double, double, double, a - b)
  STANLI_BM_OP2(mul, double, double, double, a* b)
  STANLI_BM_OP2(div, double, double, double, a / b)
  STANLI_BM_OP1(neg, double, double, -a)
  STANLI_BM_OP1(abs, double, double, std::fabs(a))
  STANLI_BM_OP1(sqrt, double, double, std::sqrt(a))
  STANLI_BLOCK_ALWAYS_INLINE static double madd(double a, double b,
                                                double c) noexcept {
    return ::stanli::block_math::madd(a, b, c);
  }
  STANLI_BLOCK_ALWAYS_INLINE static double unfused_madd(double a, double b,
                                                        double c) noexcept {
    return a * b + c;
  }
  STANLI_BM_OP2(add_i, uint64_t, uint64_t, uint64_t, a + b)
  STANLI_BM_OP2(sub_i, uint64_t, uint64_t, uint64_t, a - b)
  STANLI_BM_OP2(band, uint64_t, uint64_t, uint64_t, a& b)
  STANLI_BM_OP2(bor, uint64_t, uint64_t, uint64_t, a | b)
  STANLI_BM_OP2(shl, uint64_t, uint64_t, int, a << b)
  STANLI_BM_OP2(lshr, uint64_t, uint64_t, int, a >> b)
  STANLI_BM_OP2(band_m, bool, bool, bool, a& b)
  STANLI_BM_OP2(bor_m, bool, bool, bool, a | b)
  STANLI_BM_OP1(lnot, bool, bool, !a)
  STANLI_BM_OP2(cmp_lt, bool, double, double, a < b)
  STANLI_BM_OP2(cmp_le, bool, double, double, a <= b)
  STANLI_BM_OP2(cmp_gt, bool, double, double, a > b)
  STANLI_BM_OP2(cmp_ge, bool, double, double, a >= b)
  STANLI_BM_OP2(cmp_eq, bool, double, double, a == b)
  STANLI_BM_OP2(cmp_ne_i, bool, uint64_t, uint64_t, a != b)
  STANLI_BLOCK_ALWAYS_INLINE static double sel(bool m, double a,
                                               double b) noexcept {
    return m ? a : b;
  }
  STANLI_BLOCK_ALWAYS_INLINE static bool sel_m(bool m, bool a,
                                               bool b) noexcept {
    return m ? a : b;
  }
  STANLI_BM_OP2(copysign, double, double, double, std::copysign(a, b))
  STANLI_BM_OP1(f_to_i, uint64_t, double, double_bits(a))
  STANLI_BM_OP1(i_to_f, double, uint64_t, bits_double(a))
  STANLI_BM_OP1(i64_to_f64, double, uint64_t,
                static_cast<double>(static_cast<int64_t>(a)))
#undef STANLI_BM_OP2
#undef STANLI_BM_OP1
  STANLI_BLOCK_ALWAYS_INLINE static void exp_tab_lookup(
      uint64_t idx, double& tail, uint64_t& sbits) noexcept {
    const ExpTabEntry& e = kExpTab[idx];
    tail = e.tail;
    sbits = e.sbits;
  }
  STANLI_BLOCK_ALWAYS_INLINE static void exp_tab_lookup_sbits(
      uint64_t idx, uint64_t& sbits) noexcept {
    sbits = kExpTab[idx].sbits;
  }
  STANLI_BLOCK_ALWAYS_INLINE static void log_tab_lookup(
      uint64_t idx, double& inv_c, double& log_hi, double& log_lo) noexcept {
    const LogTabEntry& e = kLogTab[idx];
    inv_c = e.inv_c;
    log_hi = e.log_hi;
    log_lo = e.log_lo;
  }
};
}  // namespace formulas

// exp(x) for |x| <= 700: delegates to veclift::math_formulas::exp_normal.
STANLI_BLOCK_ALWAYS_INLINE double exp_normal(double x) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::exp_normal(ops, x);
}

// Single-lookup exp(x) for |x| <= 700: delegates to
// veclift::math_formulas::exp_tab_no_tail (<= 1 ULP, matches JIT kernels).
STANLI_BLOCK_ALWAYS_INLINE double exp_tab_no_tail(double x) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::exp_tab_no_tail(ops, x);
}

// Shared kExpTab[128] reduction + degree-5 polynomial for exp(hi + lo) *
// 2^bias. Delegates to veclift::math_formulas.
template <int Bias = 0, bool AddLoToZ = false>
STANLI_BLOCK_ALWAYS_INLINE void exp_tab_parts_dd(double hi, double lo,
                                                 double& out_s,
                                                 double& out_p) noexcept {
  formulas::CoreScalarOps ops;
  veclift::math_formulas::exp_tab_parts_dd<AddLoToZ>(ops, hi, lo, Bias, out_s,
                                                     out_p);
}

// exp(x) for |x| <= 700, within 1 ULP: x = (128 q + i) ln2/128 + r with
// |r| <= ln2/256, exp(x) = 2^q 2^(i/128) exp(r), and exp(r) - 1 a degree-5
// Taylor polynomial (truncation r^6/720 < 6e-19). kExpTabHi has 32
// significant bits, so k * kExpTabHi is exact for |k| < 2^21, and so is
// x minus it. The table lookup is a gather, which the vectorizers emit as
// lane loads; the rest is the branch-free arithmetic of exp_normal. On 2e6
// points of [-700, 700] it differs from Apple's libm exp by at most 1 ULP,
// in 0.2% of them.
STANLI_BLOCK_ALWAYS_INLINE double exp_tab(double x) noexcept {
  double s, p;
  exp_tab_parts_dd(x, 0.0, s, p);
  return madd(s, p, s);
}

// exp(x) via exp_tab for |x| <= kExpTabMaxAbs (<= 1 ULP) and std::exp outside
// (overflow, underflow/subnormals, +-Inf, NaN). Shared by StanLIR scalar
// semantics and mirrored op-for-op by veclift JIT.
STANLI_BLOCK_ALWAYS_INLINE double exp_scalar(double x) noexcept {
  if (std::fabs(x) <= kExpTabMaxAbs) return exp_tab(x);
  return std::exp(x);
}

#if defined(__aarch64__) || defined(_M_ARM64)
namespace formulas {
// 2-lane NEON adapter for veclift::math_formulas::exp_tab (matching
// block_math::exp_tab bit-for-bit for |x| <= kExpTabMaxAbs).
struct NeonF64x2Ops {
  using F = float64x2_t;
  using I = uint64x2_t;

  STANLI_BLOCK_ALWAYS_INLINE static F f(double v) noexcept {
    return vdupq_n_f64(v);
  }
  STANLI_BLOCK_ALWAYS_INLINE static I i(int64_t v) noexcept {
    return vdupq_n_u64(static_cast<uint64_t>(v));
  }
  STANLI_BLOCK_ALWAYS_INLINE static F add(F a, F b) noexcept {
    return vaddq_f64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static F sub(F a, F b) noexcept {
    return vsubq_f64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static F mul(F a, F b) noexcept {
    return vmulq_f64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static F unfused_madd(F a, F b, F c) noexcept {
    return vaddq_f64(vmulq_f64(a, b), c);
  }
  STANLI_BLOCK_ALWAYS_INLINE static F madd(F a, F b, F c) noexcept {
    return vfmaq_f64(c, a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static I sub_i(I a, I b) noexcept {
    return vsubq_u64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static I add_i(I a, I b) noexcept {
    return vaddq_u64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static I band(I a, I b) noexcept {
    return vandq_u64(a, b);
  }
  STANLI_BLOCK_ALWAYS_INLINE static I shl(I a, int k) noexcept {
    return vshlq_u64(a, vdupq_n_s64(k));
  }
  STANLI_BLOCK_ALWAYS_INLINE static I f_to_i(F x) noexcept {
    return vreinterpretq_u64_f64(x);
  }
  STANLI_BLOCK_ALWAYS_INLINE static F i_to_f(I x) noexcept {
    return vreinterpretq_f64_u64(x);
  }
  STANLI_BLOCK_ALWAYS_INLINE static void exp_tab_lookup(I idx, F& tail,
                                                        I& sbits) noexcept {
    const auto* e0 = &kExpTab[vgetq_lane_u64(idx, 0)];
    const auto* e1 = &kExpTab[vgetq_lane_u64(idx, 1)];
    const float64x2_t row0 = vld1q_f64(reinterpret_cast<const double*>(e0));
    const float64x2_t row1 = vld1q_f64(reinterpret_cast<const double*>(e1));
    tail = vtrn1q_f64(row0, row1);
    sbits = vreinterpretq_u64_f64(vtrn2q_f64(row0, row1));
  }
};
}  // namespace formulas

// Canonical 2-lane NEON exp_tab delegating to veclift::math_formulas::exp_tab
// (shared by matrix_gp, matrix_ordered, and short_lse).
STANLI_BLOCK_ALWAYS_INLINE float64x2_t exp_tab_f64x2(float64x2_t x) noexcept {
  formulas::NeonF64x2Ops ops;
  return veclift::math_formulas::exp_tab(ops, x);
}

// Evaluate exp(d) on 2 lanes: exp_tab for |d| <= 700, 0.0 for d < -746, and
// clears all_ok if any lane needs std::exp (NaN, [-746, -700), or > 700).
STANLI_BLOCK_ALWAYS_INLINE float64x2_t
exp_tab_f64x2_checked(float64x2_t d, uint64x2_t& all_ok) noexcept {
  const float64x2_t max_abs = vdupq_n_f64(kExpTabMaxAbs);
  const float64x2_t zero_cut = vdupq_n_f64(-746.0);
  const float64x2_t zero = vdupq_n_f64(0.0);
  const uint64x2_t ok = vcaleq_f64(d, max_abs);
  const uint64x2_t is_zero = vcltq_f64(d, zero_cut);
  all_ok = vandq_u64(all_ok, vorrq_u64(ok, is_zero));
  const float64x2_t y = exp_tab_f64x2(vbslq_f64(ok, d, zero));
  return vbslq_f64(is_zero, zero, y);
}
#endif

// Vectorized table-driven exp_tab (<= 1 ULP, 99.8% bit-exact vs libm) with
// exact std::exp fallback for |x| > kExpTabMaxAbs, +-Inf, and NaN.
inline void exp_tab_vec(const double* __restrict in, double* __restrict out,
                        size_t n) noexcept {
  if (n == 0) return;
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
  if (n >= 16 && stanli::avx2::available()) {
    stanli::avx2::exp_tab_vec(in, out, n);
    return;
  }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
  const float64x2_t max_abs = vdupq_n_f64(kExpTabMaxAbs);
  const float64x2_t zero = vdupq_n_f64(0.0);
  uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const float64x2_t x0 = vld1q_f64(in + i);
    const float64x2_t x1 = vld1q_f64(in + i + 2);
    const uint64x2_t ok0 = vcaleq_f64(x0, max_abs);
    const uint64x2_t ok1 = vcaleq_f64(x1, max_abs);
    all_ok = vandq_u64(all_ok, vandq_u64(ok0, ok1));
    vst1q_f64(out + i, exp_tab_f64x2(vbslq_f64(ok0, x0, zero)));
    vst1q_f64(out + i + 2, exp_tab_f64x2(vbslq_f64(ok1, x1, zero)));
  }
  for (; i + 2 <= n; i += 2) {
    const float64x2_t x0 = vld1q_f64(in + i);
    const uint64x2_t ok0 = vcaleq_f64(x0, max_abs);
    all_ok = vandq_u64(all_ok, ok0);
    vst1q_f64(out + i, exp_tab_f64x2(vbslq_f64(ok0, x0, zero)));
  }
  if (i < n) out[i] = exp_scalar(in[i]);
  if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) == 0)
      [[unlikely]] {
    for (size_t j = 0; j < n; ++j)
      if (!(std::fabs(in[j]) <= kExpTabMaxAbs)) out[j] = std::exp(in[j]);
  }
#else
  uint32_t tail = 0;
  STANLI_LANES
  for (size_t i = 0; i < n; ++i) {
    const double x = in[i];
    const bool ok = std::fabs(x) <= kExpTabMaxAbs;
    tail |= ok ? 0u : 1u;
    out[i] = exp_tab(ok ? x : 0.0);
  }
  if (tail) [[unlikely]] {
    for (size_t i = 0; i < n; ++i)
      if (!(std::fabs(in[i]) <= kExpTabMaxAbs)) out[i] = std::exp(in[i]);
  }
#endif
}

// inv_logit(x) for |x| <= 700 as one lane computes it: exp_normal and one
// division, <= 4 ULP. Outside that range, and for NaN, the caller uses Stan
// Math's inv_logit. block_inv_logit and the log1p_exp pullback both use
// this function, so the interpreter's scalar rule, the JIT's callout and
// its block path give the same bits.
STANLI_BLOCK_ALWAYS_INLINE double inv_logit_lane(double x) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::inv_logit_lane(ops, x);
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

// fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
STANLI_BLOCK_ALWAYS_INLINE double log_normal(double x) noexcept;

using veclift::math_tables::kLog1pUnitCorrScale;
using veclift::math_tables::kLog1pUnitSqrt2;

// log1p(u) for u in [0, 1]. Delegates to veclift::math_formulas::log1p_unit.
STANLI_BLOCK_ALWAYS_INLINE double log1p_unit(double u) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::log1p_unit(ops, u);
}

// Shared log1p_scalar / log_scalar tiny-argument degree-13 Estrin Taylor
// polynomial for |x| < kLog1pTinyMax.
STANLI_BLOCK_ALWAYS_INLINE double log1p_tiny(double x) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::log1p_tiny(ops, x);
}

// ScalarOps policy for C++ block_math* helpers (shares formulas with Tier-1).
namespace formulas {
struct ScalarOpsBase : CoreScalarOps {
  static double log_normal(double x) noexcept {
    return ::stanli::block_math::log_normal(x);
  }
  static double log1p_unit(double u) noexcept {
    return ::stanli::block_math::log1p_unit(u);
  }
  static double log1p_tiny(double x) noexcept {
    return ::stanli::block_math::log1p_tiny(x);
  }
  static double exp_tab(double x) noexcept {
    return ::stanli::block_math::exp_tab(x);
  }
  static void exp_tab_parts(double x, double& out_s, double& out_p) noexcept {
    exp_tab_parts_dd(x, 0.0, out_s, out_p);
  }
};
struct DekkerScalarOps : ScalarOpsBase {
  static constexpr bool kUseFma = false;
  STANLI_BLOCK_ALWAYS_INLINE static constexpr bool has_fma() noexcept {
    return false;
  }
};
}  // namespace formulas

STANLI_BLOCK_ALWAYS_INLINE Dd quick_two_sum(double a, double b) noexcept {
  formulas::ScalarOpsBase ops;
  const auto r = formulas::quick_two_sum(ops, a, b);
  return {r.hi, r.lo};
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_sum(double a, double b) noexcept {
  formulas::ScalarOpsBase ops;
  const auto r = formulas::two_sum(ops, a, b);
  return {r.hi, r.lo};
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_prod_dekker(double a, double b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  formulas::DekkerScalarOps ops;
  const double p = a * b;
  double err = formulas::two_prod_err(ops, a, b, p);
  if (std::isfinite(p) && !std::isfinite(err)) [[unlikely]]
    err = two_prod_dekker_safe_err(a, b, p);
  return {p, err};
}

STANLI_BLOCK_ALWAYS_INLINE Dd two_prod(double a, double b) noexcept {
  if constexpr (BlockMathPolicy::use_fma()) {
    formulas::ScalarOpsBase ops;
    const auto r = formulas::two_prod(ops, a, b);
    return {r.hi, r.lo};
  } else {
    return two_prod_dekker(a, b);
  }
}

STANLI_BLOCK_ALWAYS_INLINE double log_normal(double x) noexcept {
  double hi, lo;
  formulas::ScalarOpsBase ops;
  formulas::log_normal_dd(ops, x, hi, lo);
  return hi + lo;
}

// High/low split of log_normal(x) for positive normal x >= 2.
STANLI_BLOCK_ALWAYS_INLINE void log_normal_dd(double x, double& hi,
                                              double& lo) noexcept {
  formulas::ScalarOpsBase ops;
  formulas::log_normal_dd(ops, x, hi, lo);
}

// Shared kLogTab[128] reduction + degree-6 Taylor polynomial for positive
// normal finite u (when HasCorr is true, folds scaled rounding error c).
template <bool HasCorr>
STANLI_BLOCK_ALWAYS_INLINE double log_tab_core(double u, double c) noexcept {
  formulas::CoreScalarOps ops;
  return veclift::math_formulas::log_tab_core<HasCorr>(ops, u, c);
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
  return log_tab_core<true>(u, c);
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
  return log_tab_core<false>(x, 0.0);
}

using veclift::math_tables::kExpm1E10;
using veclift::math_tables::kExpm1E11;
using veclift::math_tables::kExpm1E6;
using veclift::math_tables::kExpm1E7;
using veclift::math_tables::kExpm1E8;
using veclift::math_tables::kExpm1E9;
using veclift::math_tables::kExpm1TinyMax;
using veclift::math_tables::kExpm1ZeroMax;

#define STANLI_BM_FWD1(name, fn)                              \
  STANLI_BLOCK_ALWAYS_INLINE double name(double x) noexcept { \
    formulas::ScalarOpsBase ops;                              \
    return formulas::fn(ops, x);                              \
  }
// expm1(x) for |x| < kExpm1TinyMax (1/16): delegates to shared formula.
STANLI_BM_FWD1(expm1_tiny_lane, expm1_tiny)
// expm1(x) for kExpm1TinyMax <= |x| <= kExpTabMaxAbs (<= 1 ULP).
STANLI_BM_FWD1(expm1_tab_lane, expm1_tab)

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

// Hyperbolic lanes (sinh/cosh/tanh/sech^2) delegating to shared formulas.
STANLI_BM_FWD1(sinh_tiny_lane, sinh_tiny)
STANLI_BM_FWD1(sinh_tab_lane, sinh_tab)
STANLI_BM_FWD1(cosh_tab_lane, cosh_tab)
STANLI_BM_FWD1(tanh_tiny_lane, tanh_tiny)
STANLI_BM_FWD1(tanh_tab_lane, tanh_tab)
STANLI_BM_FWD1(tanh_slope_lane, tanh_slope)

// Exact product r * ci where ci = 1 + (2*idx+1)/256 has at most 9 significant
// bits (uses hardware FMA when available, single-operand split otherwise).
STANLI_BLOCK_ALWAYS_INLINE Dd two_prod_ci(double r, double ci) noexcept {
  formulas::ScalarOpsBase ops;
  const auto p = formulas::two_prod_ci(ops, r, ci);
  return {p.hi, p.lo};
}

// Extended-precision log(x) (~85+ bits) for positive normal finite x with
// |x - 1| >= 1/128 using kLogTab[128]. Feeds pow(a, b).
STANLI_BLOCK_ALWAYS_INLINE Dd log_dd_pow_lane(double x) noexcept {
  formulas::ScalarOpsBase ops;
  const auto r = formulas::log_dd_pow(ops, x);
  return {r.hi, r.lo};
}

// exp(hi + lo) for |hi| <= 700.0 reusing kExpTab[128].
STANLI_BLOCK_ALWAYS_INLINE double exp_dd_pow_lane(double hi,
                                                  double lo) noexcept {
  double s, p;
  exp_tab_parts_dd(hi, lo, s, p);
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
// Portable SIMD elementary math: delegates to block_math_formulas.hpp.
// ---------------------------------------------------------------------------

struct TrigRed {
  double r_hi;
  double r_lo;
  double p2_abs;
  uint64_t q;
};

STANLI_BLOCK_ALWAYS_INLINE TrigRed trig_reduce(double x) noexcept {
  formulas::ScalarOpsBase ops;
  const auto t = formulas::trig_reduce(ops, x);
  return {t.r_hi, t.r_lo, t.p2_abs, t.q};
}

STANLI_BLOCK_ALWAYS_INLINE double sin_estrin_lane(double r_hi, double r2,
                                                  double r4,
                                                  double r_lo) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::sin_estrin(ops, r_hi, r2, r4, r_lo);
}

STANLI_BLOCK_ALWAYS_INLINE double cos_estrin_lane(double r_hi, double r2,
                                                  double r4,
                                                  double r_lo) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::cos_estrin(ops, r_hi, r2, r4, r_lo);
}

STANLI_BLOCK_ALWAYS_INLINE formulas::TrigRed<formulas::ScalarOpsBase>
to_trig_red(const TrigRed& t) noexcept {
  return {t.r_hi, t.r_lo, t.p2_abs, t.q};
}

STANLI_BLOCK_ALWAYS_INLINE bool trig_fast_ok(double x,
                                             const TrigRed& t) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::trig_fast_ok(ops, x, to_trig_red(t));
}

STANLI_BLOCK_ALWAYS_INLINE double sin_fast_lane(double x,
                                                const TrigRed& t) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::sin_fast(ops, x, to_trig_red(t));
}

STANLI_BLOCK_ALWAYS_INLINE double cos_fast_lane(const TrigRed& t) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::cos_fast(ops, to_trig_red(t));
}

STANLI_BLOCK_ALWAYS_INLINE double tan_fast_lane(double x,
                                                const TrigRed& t) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::tan_fast(ops, x, to_trig_red(t));
}

STANLI_BM_FWD1(atan_lane, atan_full)
STANLI_BLOCK_ALWAYS_INLINE double atan2_fast_lane(double y, double x) noexcept {
  formulas::ScalarOpsBase ops;
  return formulas::atan2_fast(ops, y, x);
}
STANLI_BM_FWD1(asin_fast_lane, asin_fast)
STANLI_BM_FWD1(acos_fast_lane, acos_fast)
STANLI_BM_FWD1(erf_near_lane, erf_near)
#undef STANLI_BM_FWD1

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
