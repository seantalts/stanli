// Optional Layer 2: Ops-parameterized transcendental math formulas shared
// between veclift::math::MathEmitter (IR emission) and portable C++ lanes
// (scalar or auto-vectorized), backed by veclift/math_tables.hpp.
//
// Zero dependencies beyond <cstdint>, <cstring>, and veclift/math_tables.hpp.
// Every formula preserves exact IEEE-754 operation order (including unfused
// rounding steps at kRoundShift ties and non-FMA lgamma evaluation) and
// respects the caller's Ops::madd policy.
//
// The log/log1p, erfc, and lgamma formulas and coefficients (e_log.c,
// s_log1p.c, s_erf.c, and e_lgamma_r.c) are derived from Sun Microsystems'
// FDLIBM. Verbatim notices:
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
#ifndef VECLIFT_MATH_FORMULAS_HPP
#define VECLIFT_MATH_FORMULAS_HPP

#include <cstdint>
#include <cstring>

#include "veclift/math_tables.hpp"

#ifndef VECLIFT_MATH_ALWAYS_INLINE
#if defined(__clang__) || defined(__GNUC__)
#define VECLIFT_MATH_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define VECLIFT_MATH_ALWAYS_INLINE __forceinline
#else
#define VECLIFT_MATH_ALWAYS_INLINE inline
#endif
#endif

#ifndef VECLIFT_MATH_INLINE
#define VECLIFT_MATH_INLINE VECLIFT_MATH_ALWAYS_INLINE
#endif

namespace veclift {
namespace math_formulas {

namespace mt = ::veclift::math_tables;

VECLIFT_MATH_INLINE double bits_double(uint64_t u) noexcept {
  double x = 0.0;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

template <typename Ops, typename Fn>
VECLIFT_MATH_INLINE typename Ops::F horner_madd(Ops& o, typename Ops::F x,
                                                Fn&& coeff,
                                                int count) noexcept {
  auto acc = coeff(count - 1);
  for (int i = count - 2; i >= 0; --i) {
    acc = o.madd(x, acc, coeff(i));
  }
  return acc;
}

// Non-FMA Horner evaluation (preserves lgamma's exact rounding).
template <const double* C, int Start, int Step, int Count, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F horner_plain(Ops& o,
                                                 typename Ops::F x) noexcept {
  auto acc = o.f(C[Start + (Count - 1) * Step]);
  for (int i = Count - 2; i >= 0; --i) {
    acc = o.add(o.f(C[Start + i * Step]), o.mul(x, acc));
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Exponential family
// ---------------------------------------------------------------------------

// Pure-ALU exp(x) for |x| <= 700 using Estrin degree-13 Taylor polynomial.
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F exp_normal(Ops& o,
                                               typename Ops::F x) noexcept {
  const auto shift = o.f(mt::kRoundShift);
  const auto shift_bits = o.i(static_cast<int64_t>(mt::kRoundShiftBits));
  const auto shifted = o.unfused_madd(x, o.f(mt::kExpNormalInvLn2), shift);
  const auto k = o.sub(shifted, shift);
  const auto r = o.sub(o.sub(x, o.mul(k, o.f(mt::kExpNormalLn2Hi))),
                       o.mul(k, o.f(mt::kExpNormalLn2Lo)));
  const auto r2 = o.mul(r, r);
  const auto r4 = o.mul(r2, r2);
  const auto r8 = o.mul(r4, r4);
  const auto p01 = o.add(o.f(1.0), r);
  const auto p23 = o.madd(o.f(mt::kExpNormalP3), r, o.f(mt::kExpNormalP2));
  const auto p45 = o.madd(o.f(mt::kExpNormalP5), r, o.f(mt::kExpNormalP4));
  const auto p67 = o.madd(o.f(mt::kExpNormalP7), r, o.f(mt::kExpNormalP6));
  const auto p89 = o.madd(o.f(mt::kExpNormalP9), r, o.f(mt::kExpNormalP8));
  const auto p1011 = o.madd(o.f(mt::kExpNormalP11), r, o.f(mt::kExpNormalP10));
  const auto p1213 = o.madd(o.f(mt::kExpNormalP13), r, o.f(mt::kExpNormalP12));
  const auto q03 = o.madd(r2, p23, p01);
  const auto q47 = o.madd(r2, p67, p45);
  const auto q811 = o.madd(r2, p1011, p89);
  const auto p = o.madd(r8, o.madd(r4, p1213, q811), o.madd(r4, q47, q03));
  const auto ki = o.sub_i(o.f_to_i(shifted), shift_bits);
  const auto scale = o.i_to_f(o.shl(o.add_i(ki, o.i(1023)), 52));
  return o.mul(p, scale);
}

// Table-assisted exp(hi + lo) * 2^bias via kExpTab[128].
// Stores scale factor s = 2^q * 2^(i/128) * 2^bias in `out_s` and
// p = exp(r) - 1 + tail in `out_p`. When `AddLoToZ` is true, folds `lo` into
// index rounding and pairs (hi - kd * kExpTabHi) + (lo - kd * kExpTabLo)
// (matching exp_tab_dd); when `HasLo` is true and `AddLoToZ` is false, reduces
// `hi` and adds `lo` afterward.
template <bool AddLoToZ = false, bool HasLo = true, bool UseTail = true,
          typename Ops>
VECLIFT_MATH_INLINE void exp_tab_parts_dd(Ops& o, typename Ops::F hi,
                                          typename Ops::F lo, int bias,
                                          typename Ops::F& out_s,
                                          typename Ops::F& out_p) noexcept {
  const auto shift = o.f(mt::kRoundShift);
  const auto shift_bits = o.i(static_cast<int64_t>(mt::kRoundShiftBits));
  auto sum = hi;
  if constexpr (HasLo && AddLoToZ) sum = o.add(hi, lo);
  const auto z = o.unfused_madd(sum, o.f(mt::kExpInvLn2N), shift);
  const auto kd = o.sub(z, shift);
  const auto ki = o.sub_i(o.f_to_i(z), shift_bits);
  const auto r_hi = o.madd(kd, o.f(-mt::kExpTabHi), hi);
  typename Ops::F r;
  if constexpr (!HasLo) {
    r = o.madd(kd, o.f(-mt::kExpTabLo), r_hi);
  } else if constexpr (AddLoToZ) {
    r = o.add(r_hi, o.madd(kd, o.f(-mt::kExpTabLo), lo));
  } else {
    r = o.add(o.madd(kd, o.f(-mt::kExpTabLo), r_hi), lo);
  }
  const auto idx = o.band(ki, o.i(127));
  typename Ops::I sbits;
  const auto r2 = o.mul(r, r);
  const auto c23 = o.madd(r, o.f(mt::kExpC3), o.f(mt::kExpC2));
  const auto c45 = o.madd(r, o.f(mt::kExpC5), o.f(mt::kExpC4));
  if constexpr (UseTail) {
    typename Ops::F tail;
    o.exp_tab_lookup(idx, tail, sbits);
    out_p =
        o.add(o.add(o.add(tail, r), o.mul(r2, c23)), o.mul(o.mul(r2, r2), c45));
  } else {
    o.exp_tab_lookup_sbits(idx, sbits);
    out_p = o.add(r, o.madd(r2, c23, o.mul(o.mul(r2, r2), c45)));
  }
  auto sb = o.add_i(sbits, o.shl(ki, 45));
  if (bias != 0) sb = o.add_i(sb, o.i(static_cast<int64_t>(bias) << 52));
  out_s = o.i_to_f(sb);
}

// Single-input specialization of exp_tab_parts_dd (no lo term, bias == 0).
template <typename Ops>
VECLIFT_MATH_INLINE void exp_tab_parts(Ops& o, typename Ops::F x,
                                       typename Ops::F& out_s,
                                       typename Ops::F& out_p) noexcept {
  math_formulas::exp_tab_parts_dd<false, false, true>(o, x, x, 0, out_s, out_p);
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F exp_tab(Ops& o,
                                            typename Ops::F x) noexcept {
  typename Ops::F s, p;
  math_formulas::exp_tab_parts(o, x, s, p);
  return o.madd(s, p, s);
}

// Single-lookup exp(x) for |x| <= 700 (reads kExpTab::sbits only, <= 1 ULP).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F exp_tab_no_tail(
    Ops& o, typename Ops::F x) noexcept {
  typename Ops::F s, p;
  math_formulas::exp_tab_parts_dd<false, false, false>(o, x, x, 0, s, p);
  return o.madd(s, p, s);
}

template <bool AddLoToZ = true, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F exp_tab_dd(Ops& o, typename Ops::F hi,
                                               typename Ops::F lo,
                                               int bias) noexcept {
  typename Ops::F s, p;
  math_formulas::exp_tab_parts_dd<AddLoToZ>(o, hi, lo, bias, s, p);
  return o.madd(s, p, s);
}

// expm1(x) for |x| < kExpm1TinyMax (1/16), preserving +-0.0 and subnormals.
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F expm1_tiny(Ops& o,
                                               typename Ops::F x) noexcept {
  const auto x2 = o.mul(x, x);
  const auto x4 = o.mul(x2, x2);
  const auto p23 = o.madd(x, o.f(mt::kExpC3), o.f(mt::kExpC2));
  const auto p45 = o.madd(x, o.f(mt::kExpC5), o.f(mt::kExpC4));
  const auto p67 = o.madd(x, o.f(mt::kExpm1E7), o.f(mt::kExpm1E6));
  const auto p89 = o.madd(x, o.f(mt::kExpm1E9), o.f(mt::kExpm1E8));
  const auto p1011 = o.madd(x, o.f(mt::kExpm1E11), o.f(mt::kExpm1E10));
  const auto q25 = o.madd(x2, p45, p23);
  const auto q69 = o.madd(x2, p89, p67);
  const auto p = o.madd(x4, o.madd(x4, p1011, q69), q25);
  return o.sel(o.cmp_lt(o.abs(x), o.f(mt::kExpm1ZeroMax)), x, o.madd(x2, p, x));
}

// ---------------------------------------------------------------------------
// Logarithm family
// ---------------------------------------------------------------------------

template <bool Unfused, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F poly_madd(Ops& o, typename Ops::F a,
                                              typename Ops::F c,
                                              typename Ops::F d) noexcept {
  if constexpr (Unfused)
    return o.unfused_madd(a, c, d);
  else
    return o.madd(a, c, d);
}

// Shared fdlibm s_log1p.c minimax polynomial low term:
// f - (hfsq - (s * (hfsq + R) + kl_lo)).
template <bool Unfused, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log1p_fdlibm_poly_lo(
    Ops& o, typename Ops::F f, typename Ops::F s,
    typename Ops::F kl_lo) noexcept {
  const auto z = o.mul(s, s);
  const auto w = o.mul(z, z);
  const auto t1 =
      o.mul(w, math_formulas::poly_madd<Unfused>(
                   o, w,
                   math_formulas::poly_madd<Unfused>(o, w, o.f(mt::kLog1pLp6),
                                                     o.f(mt::kLog1pLp4)),
                   o.f(mt::kLog1pLp2)));
  const auto t2 =
      o.mul(z, math_formulas::poly_madd<Unfused>(
                   o, w,
                   math_formulas::poly_madd<Unfused>(
                       o, w,
                       math_formulas::poly_madd<Unfused>(
                           o, w, o.f(mt::kLog1pLp7), o.f(mt::kLog1pLp5)),
                       o.f(mt::kLog1pLp3)),
                   o.f(mt::kLog1pLp1)));
  const auto R = o.add(t2, t1);
  const auto hfsq = o.mul(o.mul(o.f(0.5), f), f);
  return o.sub(f, o.sub(hfsq, o.add(o.mul(s, o.add(hfsq, R)), kl_lo)));
}

// Shared fdlibm s_log1p.c minimax polynomial body.
template <bool Unfused, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log1p_fdlibm_poly_core(
    Ops& o, typename Ops::F f, typename Ops::F s, typename Ops::F k,
    typename Ops::F kl_lo) noexcept {
  return o.add(o.mul(k, o.f(mt::kLn2Hi)),
               math_formulas::log1p_fdlibm_poly_lo<Unfused>(o, f, s, kl_lo));
}

// High/low split of log_normal(x) for positive normal x (strictly unfused).
template <typename Ops>
VECLIFT_MATH_INLINE void log_normal_dd(Ops& o, typename Ops::F x,
                                       typename Ops::F& out_hi,
                                       typename Ops::F& out_lo) noexcept {
  const auto shift = o.f(mt::kRoundShift);
  const auto shift_bits = o.i(static_cast<int64_t>(mt::kRoundShiftBits));
  const auto ix = o.f_to_i(x);
  const auto k =
      o.sub_i(o.lshr(o.add_i(ix, o.i(static_cast<int64_t>(mt::kLogMagic))), 52),
              o.i(1023));
  const auto m = o.i_to_f(o.sub_i(ix, o.shl(k, 52)));
  const auto f = o.sub(m, o.f(1.0));
  const auto s = o.div(f, o.add(o.f(2.0), f));
  const auto dk = o.sub(o.i_to_f(o.add_i(shift_bits, k)), shift);
  out_hi = o.mul(dk, o.f(mt::kLn2Hi));
  out_lo = math_formulas::log1p_fdlibm_poly_lo<true>(
      o, f, s, o.mul(dk, o.f(mt::kLn2Lo)));
}

// fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log_normal(Ops& o,
                                               typename Ops::F x) noexcept {
  typename Ops::F hi, lo;
  math_formulas::log_normal_dd(o, x, hi, lo);
  return o.add(hi, lo);
}

// log1p(u) for u in [0, 1] (fdlibm s_log1p.c, <= 1 ULP).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log1p_unit(Ops& o,
                                               typename Ops::F u) noexcept {
  const auto one = o.f(1.0);
  const auto zero = o.f(0.0);
  const auto u1 = o.add(one, u);
  const auto big = o.cmp_ge(u1, o.f(mt::kLog1pUnitSqrt2));
  const auto k = o.sel(big, one, zero);
  const auto c = o.sel(
      big, o.mul(o.sub(u, o.sub(u1, one)), o.f(mt::kLog1pUnitCorrScale)), zero);
  const auto f = o.sel(big, o.sub(o.mul(o.f(0.5), u1), one), u);
  const auto s = o.div(f, o.add(o.f(2.0), f));
  return math_formulas::log1p_fdlibm_poly_core<false>(
      o, f, s, k, o.add(o.mul(k, o.f(mt::kLn2Lo)), c));
}

// Degree-13 Estrin Taylor polynomial for log1p(x), |x| < kLog1pTinyMax.
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log1p_tiny(Ops& o,
                                               typename Ops::F x) noexcept {
  const auto x2 = o.mul(x, x);
  const auto x4 = o.mul(x2, x2);
  const auto p23 = o.madd(x, o.f(mt::kLog1pT3), o.f(mt::kLog1pT2));
  const auto p45 = o.madd(x, o.f(mt::kLog1pT5), o.f(mt::kLog1pT4));
  const auto p67 = o.madd(x, o.f(mt::kLog1pT7), o.f(mt::kLog1pT6));
  const auto p89 = o.madd(x, o.f(mt::kLog1pT9), o.f(mt::kLog1pT8));
  const auto p1011 = o.madd(x, o.f(mt::kLog1pT11), o.f(mt::kLog1pT10));
  const auto p1213 = o.madd(x, o.f(mt::kLog1pT13), o.f(mt::kLog1pT12));
  const auto q25 = o.madd(x2, p45, p23);
  const auto q69 = o.madd(x2, p89, p67);
  const auto q1013 = o.madd(x2, p1213, p1011);
  const auto pt = o.madd(x4, o.madd(x4, q1013, q69), q25);
  return o.madd(x2, pt, x);
}

// Shared kLogTab[128] scalar log(u) evaluation with optional rounding tail c.
template <bool HasCorr, typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log_tab_core(Ops& o, typename Ops::F u,
                                                 typename Ops::F c) noexcept {
  const auto ix = o.f_to_i(u);
  const auto k = o.sub_i(o.band(o.lshr(ix, 52), o.i(0x7ff)), o.i(1023));
  const auto mant = o.band(ix, o.i(0x000fffffffffffffLL));
  const auto idx = o.band(o.lshr(mant, 45), o.i(127));
  const auto one_bits = o.i(0x3ff0000000000000LL);
  const auto m = o.i_to_f(o.bor(mant, one_bits));
  const auto ci_val =
      o.i_to_f(o.bor(o.bor(one_bits, o.shl(idx, 45)), o.i(1LL << 44)));
  typename Ops::F inv_c, log_hi, log_lo;
  o.log_tab_lookup(idx, inv_c, log_hi, log_lo);
  const auto r = o.mul(o.sub(m, ci_val), inv_c);
  const auto r2 = o.mul(r, r);
  const auto p = o.mul(
      r2, o.add(o.madd(r, o.f(mt::kLog1pT3), o.f(mt::kLog1pT2)),
                o.mul(r2, o.add(o.madd(r, o.f(mt::kLog1pT5), o.f(mt::kLog1pT4)),
                                o.mul(r2, o.f(mt::kLog1pT6))))));
  const auto dk = o.i64_to_f64(k);
  const auto hi = o.add(o.mul(dk, o.f(mt::kLn2Hi)), log_hi);
  auto lo = o.add(o.mul(dk, o.f(mt::kLn2Lo)), log_lo);
  if constexpr (HasCorr) {
    const auto inv2k = o.i_to_f(o.shl(o.sub_i(o.i(1023), k), 52));
    const auto cu = o.mul(o.mul(c, inv2k), inv_c);
    lo = o.add(lo, cu);
  }
  lo = o.add(o.add(lo, r), p);
  return o.add(hi, lo);
}

// ---------------------------------------------------------------------------
// Logistic / softplus helpers
// ---------------------------------------------------------------------------

// inv_logit(x) for |x| <= 700 (via exp_normal).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F inv_logit_lane(Ops& o,
                                                   typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto zero = o.f(0.0);
  const auto one = o.f(1.0);
  const auto clamped =
      o.sel(o.cmp_le(a, o.f(mt::kExpNormalMaxAbs)), o.neg(a), zero);
  const auto u = math_formulas::exp_normal(o, clamped);
  const auto num = o.sel(o.cmp_ge(x, zero), one, u);
  return o.div(num, o.add(one, u));
}

// log1p_exp(x) for |x| <= 700 (via exp_normal + log1p_unit).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F log1p_exp_lane(Ops& o,
                                                   typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto zero = o.f(0.0);
  const auto u = math_formulas::exp_normal(o, o.neg(a));
  const auto l = math_formulas::log1p_unit(o, u);
  return o.add(o.sel(o.cmp_gt(x, zero), x, zero), l);
}

// ---------------------------------------------------------------------------
// Special functions: erfc and lgamma (FDLIBM rational / Stirling)
// ---------------------------------------------------------------------------

// Estrin evaluation of c[0] + c[1]*x + ... + c[count-1]*x^(count-1) for
// count in {6, 7, 8}; cuts serial FMA latency roughly in half vs Horner.
template <typename Ops, typename Fn>
VECLIFT_MATH_INLINE typename Ops::F estrin_madd6(Ops& o, typename Ops::F x,
                                                 Fn&& coeff) noexcept {
  const auto x2 = o.mul(x, x);
  const auto p01 = o.madd(x, coeff(1), coeff(0));
  const auto p23 = o.madd(x, coeff(3), coeff(2));
  const auto p45 = o.madd(x, coeff(5), coeff(4));
  return o.madd(x2, o.madd(x2, p45, p23), p01);
}

template <typename Ops, typename Fn>
VECLIFT_MATH_INLINE typename Ops::F estrin_madd7(Ops& o, typename Ops::F x,
                                                 Fn&& coeff) noexcept {
  const auto x2 = o.mul(x, x);
  const auto x4 = o.mul(x2, x2);
  const auto p01 = o.madd(x, coeff(1), coeff(0));
  const auto p23 = o.madd(x, coeff(3), coeff(2));
  const auto p45 = o.madd(x, coeff(5), coeff(4));
  return o.madd(x4, o.madd(x2, coeff(6), p45), o.madd(x2, p23, p01));
}

template <typename Ops, typename Fn>
VECLIFT_MATH_INLINE typename Ops::F estrin_madd8(Ops& o, typename Ops::F x,
                                                 Fn&& coeff) noexcept {
  const auto x2 = o.mul(x, x);
  const auto x4 = o.mul(x2, x2);
  const auto p01 = o.madd(x, coeff(1), coeff(0));
  const auto p23 = o.madd(x, coeff(3), coeff(2));
  const auto p45 = o.madd(x, coeff(5), coeff(4));
  const auto p67 = o.madd(x, coeff(7), coeff(6));
  return o.madd(x4, o.madd(x2, p67, p45), o.madd(x2, p23, p01));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F erfc_near(Ops& o,
                                              typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  if constexpr (Ops::kScalarShortCircuit) {
    if (a < mt::kErfcR0Thresh) {
      const auto v = o.mul(x, x);
      const auto p = math_formulas::estrin_madd7(
          o, v, [&](int k) { return mt::kErfcNearN0[k]; });
      const auto q =
          o.madd(v,
                 math_formulas::estrin_madd6(
                     o, v, [&](int k) { return mt::kErfcNearD0[k]; }),
                 1.0);
      const auto xy = o.mul(x, o.div(p, q));
      return x < 0.25 ? 1.0 - (x + xy) : 0.5 - ((x - 0.5) + xy);
    }
    const auto v = a - 1.0;
    const auto p = math_formulas::estrin_madd7(
        o, v, [&](int k) { return mt::kErfcNearN1[k]; });
    const auto q = o.madd(v,
                          math_formulas::estrin_madd6(
                              o, v, [&](int k) { return mt::kErfcNearD1[k]; }),
                          1.0);
    const auto y = o.div(p, q);
    return x > 0.0 ? (1.0 - mt::kErfcErx) - y : 1.0 + (mt::kErfcErx + y);
  }
  const auto r0 = o.cmp_lt(a, o.f(mt::kErfcR0Thresh));
  const auto v = o.sel(r0, o.mul(x, x), o.sub(a, o.f(1.0)));
  auto sel_n = [&](int k) {
    return o.sel(r0, o.f(mt::kErfcNearN0[k]), o.f(mt::kErfcNearN1[k]));
  };
  auto sel_d = [&](int k) {
    return o.sel(r0, o.f(mt::kErfcNearD0[k]), o.f(mt::kErfcNearD1[k]));
  };
  const auto p = math_formulas::estrin_madd7(o, v, sel_n);
  const auto q = o.madd(v, math_formulas::estrin_madd6(o, v, sel_d), o.f(1.0));
  const auto y = o.div(p, q);
  const auto xy = o.mul(x, y);
  const auto e0 = o.sel(o.cmp_lt(x, o.f(0.25)), o.sub(o.f(1.0), o.add(x, xy)),
                        o.sub(o.f(0.5), o.add(o.sub(x, o.f(0.5)), xy)));
  const auto e1 =
      o.sel(o.cmp_gt(x, o.f(0.0)), o.sub(o.f(1.0 - mt::kErfcErx), y),
            o.add(o.f(1.0), o.add(o.f(mt::kErfcErx), y)));
  return o.sel(r0, e0, e1);
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F erfc_far(Ops& o,
                                             typename Ops::F x) noexcept {
  const auto a0 = o.abs(x);
  const auto clamp = o.f(mt::kErfcClamp);
  const auto a = o.sel(o.cmp_lt(a0, clamp), a0, clamp);
  const auto inv_a = o.div(o.f(1.0), a);
  const auto s = o.mul(inv_a, inv_a);
  typename Ops::F r, q;
  if constexpr (Ops::kScalarShortCircuit) {
    if (a < mt::kErfcR2Thresh) {
      r = math_formulas::estrin_madd8(o, s,
                                      [&](int k) { return mt::kErfcFarN2[k]; });
      q = o.madd(s,
                 math_formulas::estrin_madd8(
                     o, s, [&](int k) { return mt::kErfcFarD2[k]; }),
                 1.0);
    } else {
      r = math_formulas::estrin_madd8(o, s,
                                      [&](int k) { return mt::kErfcFarN3[k]; });
      q = o.madd(s,
                 math_formulas::estrin_madd8(
                     o, s, [&](int k) { return mt::kErfcFarD3[k]; }),
                 1.0);
    }
  } else {
    const auto r2 = o.cmp_lt(a, o.f(mt::kErfcR2Thresh));
    auto sel_n = [&](int k) {
      return o.sel(r2, o.f(mt::kErfcFarN2[k]), o.f(mt::kErfcFarN3[k]));
    };
    auto sel_d = [&](int k) {
      return o.sel(r2, o.f(mt::kErfcFarD2[k]), o.f(mt::kErfcFarD3[k]));
    };
    r = math_formulas::estrin_madd8(o, s, sel_n);
    q = o.madd(s, math_formulas::estrin_madd8(o, s, sel_d), o.f(1.0));
  }
  const auto z = o.i_to_f(
      o.band(o.f_to_i(a), o.i(static_cast<int64_t>(0xFFFFFFFF00000000ULL))));
  const auto hi = o.sub(o.neg(o.mul(z, z)), o.f(mt::kErfcHiOff));
  const auto lo = o.add(o.mul(o.sub(z, a), o.add(z, a)), o.div(r, q));
  const auto e =
      o.mul(o.mul(math_formulas::exp_tab_dd<true>(o, hi, lo, mt::kErfcExpBias),
                  inv_a),
            o.f(mt::kErfcExpUnscale));
  const auto y = o.sel(o.cmp_gt(x, o.f(0.0)), e, o.sub(o.f(2.0), e));
  return o.sel(o.cmp_eq(x, x), y, x);
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F erfc(Ops& o, typename Ops::F x) noexcept {
  if constexpr (Ops::kScalarShortCircuit) {
    return o.abs(x) < mt::kErfcNearMax ? math_formulas::erfc_near(o, x)
                                       : math_formulas::erfc_far(o, x);
  }
  return o.sel(o.cmp_lt(o.abs(x), o.f(mt::kErfcNearMax)),
               math_formulas::erfc_near(o, x), math_formulas::erfc_far(o, x));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::M hi_ge(Ops& o, typename Ops::F x,
                                          uint32_t hw) noexcept {
  return o.cmp_ge(x, o.f(math_formulas::bits_double(uint64_t{hw} << 32)));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::M hi_le(Ops& o, typename Ops::F x,
                                          uint32_t hw) noexcept {
  return o.cmp_lt(x, o.f(math_formulas::bits_double(uint64_t{hw + 1} << 32)));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_small_a(Ops& o, typename Ops::F y,
                                                   typename Ops::F z) noexcept {
  const auto pa1 = math_formulas::horner_plain<mt::kLgammaA, 0, 2, 6>(o, z);
  const auto pa2 =
      o.mul(z, math_formulas::horner_plain<mt::kLgammaA, 1, 2, 6>(o, z));
  return o.sub(o.add(o.mul(y, pa1), pa2), o.mul(o.f(0.5), y));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_small_t(Ops& o, typename Ops::F y,
                                                   typename Ops::F z) noexcept {
  const auto w = o.mul(z, y);
  const auto pt1 = math_formulas::horner_plain<mt::kLgammaT, 0, 3, 5>(o, w);
  const auto pt2 = math_formulas::horner_plain<mt::kLgammaT, 1, 3, 5>(o, w);
  const auto pt3 = math_formulas::horner_plain<mt::kLgammaT, 2, 3, 5>(o, w);
  return o.add(
      o.f(mt::kLgammaTF),
      o.sub(o.mul(z, pt1),
            o.sub(o.f(mt::kLgammaTT), o.mul(w, o.add(pt2, o.mul(y, pt3))))));
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_small_u(Ops& o,
                                                   typename Ops::F y) noexcept {
  const auto pu =
      o.mul(y, math_formulas::horner_plain<mt::kLgammaU, 0, 1, 6>(o, y));
  const auto pv =
      o.add(o.f(1.0),
            o.mul(y, math_formulas::horner_plain<mt::kLgammaV, 0, 1, 5>(o, y)));
  return o.add(o.mul(o.f(-0.5), y), o.div(pu, pv));
}

// lgamma(x) for [min_norm, 2) using plain ops (matches C++ bit-for-bit).
// When Ops::kScalarShortCircuit is true (scalar C++), uses integer high-word
// comparisons and short-circuits log_normal for x >= 0.9 to match branchy
// scalar codegen.
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_small(Ops& o,
                                                 typename Ops::F x) noexcept {
  typename Ops::M lo, i0, i1;
  typename Ops::F y, r0;
  if constexpr (Ops::kScalarShortCircuit) {
    const uint32_t ix = o.high_word(x);
    lo = ix <= mt::kLgammaLoMaxHi;
    i0 = lo ? ix >= mt::kLgammaLoI0Hi : ix >= mt::kLgammaHiI0Hi;
    i1 = !i0 && (lo ? ix >= mt::kLgammaLoI1Hi : ix >= mt::kLgammaHiI1Hi);
    y = lo ? (i0   ? 1.0 - x
              : i1 ? x - (mt::kLgammaTC - 1.0)
                   : x)
           : (i0   ? 2.0 - x
              : i1 ? x - mt::kLgammaTC
                   : x - 1.0);
    r0 = lo ? -math_formulas::log_normal(o, x) : 0.0;
  } else {
    lo = math_formulas::hi_le(o, x, mt::kLgammaLoMaxHi);
    i0 = o.sel_m(lo, math_formulas::hi_ge(o, x, mt::kLgammaLoI0Hi),
                 math_formulas::hi_ge(o, x, mt::kLgammaHiI0Hi));
    const auto i1_raw =
        o.sel_m(lo, math_formulas::hi_ge(o, x, mt::kLgammaLoI1Hi),
                math_formulas::hi_ge(o, x, mt::kLgammaHiI1Hi));
    i1 = o.band_m(o.lnot(i0), i1_raw);
    const auto y_lo = o.sel(i0, o.sub(o.f(1.0), x),
                            o.sel(i1, o.sub(x, o.f(mt::kLgammaTC - 1.0)), x));
    const auto y_hi =
        o.sel(i0, o.sub(o.f(2.0), x),
              o.sel(i1, o.sub(x, o.f(mt::kLgammaTC)), o.sub(x, o.f(1.0))));
    y = o.sel(lo, y_lo, y_hi);
    const auto x_safe = o.sel(lo, x, o.f(1.0));
    r0 = o.sel(lo, o.neg(math_formulas::log_normal(o, x_safe)), o.f(0.0));
  }
  if constexpr (Ops::kScalarShortCircuit) {
    if (i0) return o.add(r0, math_formulas::lgamma_small_a(o, y, o.mul(y, y)));
    if (i1) return o.add(r0, math_formulas::lgamma_small_t(o, y, o.mul(y, y)));
    return o.add(r0, math_formulas::lgamma_small_u(o, y));
  }
  const auto z = o.mul(y, y);
  const auto ra = math_formulas::lgamma_small_a(o, y, z);
  const auto rt = math_formulas::lgamma_small_t(o, y, z);
  const auto ru = math_formulas::lgamma_small_u(o, y);
  return o.add(r0, o.sel(i0, ra, o.sel(i1, rt, ru)));
}

// lgamma(x) for [2, 8).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_mid(Ops& o,
                                               typename Ops::F x) noexcept {
  const auto shift = o.f(mt::kRoundShift);
  const auto t = o.sub(o.add(x, shift), shift);
  const auto k = o.sel(o.cmp_gt(t, x), o.sub(t, o.f(1.0)), t);
  const auto y = o.sub(x, k);
  const auto p =
      o.mul(y, math_formulas::horner_plain<mt::kLgammaS, 0, 1, 7>(o, y));
  const auto q =
      o.add(o.f(1.0),
            o.mul(y, math_formulas::horner_plain<mt::kLgammaR, 0, 1, 6>(o, y)));
  const auto r = o.add(o.mul(o.f(0.5), y), o.div(p, q));
  auto z = o.sel(o.cmp_ge(k, o.f(7.0)), o.add(y, o.f(6.0)), o.f(1.0));
  for (int step = 6; step >= 3; --step) {
    z = o.mul(z, o.sel(o.cmp_ge(k, o.f(static_cast<double>(step))),
                       o.add(y, o.f(static_cast<double>(step - 1))), o.f(1.0)));
  }
  return o.add(r, math_formulas::log_normal(o, z));
}

// lgamma(x) for [8, 2^58).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F lgamma_big(Ops& o,
                                               typename Ops::F x) noexcept {
  const auto t = math_formulas::log_normal(o, x);
  const auto z = o.div(o.f(1.0), x);
  const auto y = o.mul(z, z);
  const auto w =
      o.add(o.f(mt::kLgammaW[0]),
            o.mul(z, math_formulas::horner_plain<mt::kLgammaW, 1, 1, 6>(o, y)));
  return o.add(o.mul(o.sub(x, o.f(0.5)), o.sub(t, o.f(1.0))), w);
}

// ---------------------------------------------------------------------------
// Double-double arithmetic, extended-precision log/pow, and digamma
// ---------------------------------------------------------------------------

template <typename Ops>
struct Dd {
  typename Ops::F hi;
  typename Ops::F lo;
};

template <typename Ops>
VECLIFT_MATH_INLINE Dd<Ops> quick_two_sum(Ops& o, typename Ops::F a,
                                          typename Ops::F b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const auto s = o.add(a, b);
  return {s, o.sub(b, o.sub(s, a))};
}

template <typename Ops>
VECLIFT_MATH_INLINE Dd<Ops> two_sum(Ops& o, typename Ops::F a,
                                    typename Ops::F b) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const auto s = o.add(a, b);
  const auto v = o.sub(s, a);
  return {s, o.add(o.sub(a, o.sub(s, v)), o.sub(b, v))};
}

template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F two_prod_err(Ops& o, typename Ops::F a,
                                                 typename Ops::F b,
                                                 typename Ops::F p) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  if (o.has_fma()) {
    return o.madd(a, b, o.neg(p));
  }
  const auto ks = o.f(134217729.0);
  const auto ca = o.mul(ks, a);
  const auto ah = o.sub(ca, o.sub(ca, a));
  const auto al = o.sub(a, ah);
  const auto cb = o.mul(ks, b);
  const auto bh = o.sub(cb, o.sub(cb, b));
  const auto bl = o.sub(b, bh);
  return o.add(
      o.add(o.add(o.sub(o.mul(ah, bh), p), o.mul(ah, bl)), o.mul(al, bh)),
      o.mul(al, bl));
}

template <typename Ops>
VECLIFT_MATH_INLINE Dd<Ops> two_prod(Ops& o, typename Ops::F a,
                                     typename Ops::F b) noexcept {
  const auto p = o.mul(a, b);
  return {p, math_formulas::two_prod_err(o, a, b, p)};
}

template <typename Ops>
VECLIFT_MATH_INLINE Dd<Ops> two_prod_ci(Ops& o, typename Ops::F r,
                                        typename Ops::F ci) noexcept {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const auto p = o.mul(r, ci);
  if (o.has_fma()) {
    return {p, o.madd(r, ci, o.neg(p))};
  }
  const auto ks = o.f(134217729.0);
  const auto cr = o.mul(ks, r);
  const auto rh = o.sub(cr, o.sub(cr, r));
  const auto rl = o.sub(r, rh);
  return {p, o.add(o.sub(o.mul(rh, ci), p), o.mul(rl, ci))};
}

// Extended-precision log(x) (~85+ bits) for positive normal finite x with
// |x - 1| >= 1/128 using kLogTab[128]. Feeds pow_fast(x, y).
template <typename Ops>
VECLIFT_MATH_INLINE Dd<Ops> log_dd_pow(Ops& o, typename Ops::F x) noexcept {
  const auto ix = o.f_to_i(x);
  const auto k = o.sub_i(o.band(o.lshr(ix, 52), o.i(0x7ff)), o.i(1023));
  const auto mant = o.band(ix, o.i(0x000fffffffffffffLL));
  const auto idx = o.band(o.lshr(mant, 45), o.i(127));
  const auto one_bits = o.i(0x3ff0000000000000LL);
  const auto m = o.i_to_f(o.bor(mant, one_bits));
  const auto ci =
      o.i_to_f(o.bor(o.bor(one_bits, o.shl(idx, 45)), o.i(1LL << 44)));
  typename Ops::F inv_c, log_hi, log_lo;
  o.log_tab_lookup(idx, inv_c, log_hi, log_lo);
  const auto f = o.sub(m, ci);
  const auto r_hi = o.mul(f, inv_c);
  const auto rc = math_formulas::two_prod_ci(o, r_hi, ci);
  const auto r_lo = o.mul(o.sub(o.sub(f, rc.hi), rc.lo), inv_c);
  const auto r2 = o.mul(r_hi, r_hi);
  const auto h2 = math_formulas::two_prod(o, o.mul(o.f(-0.5), r_hi), r_hi);
  const auto p_tail = o.mul(
      o.mul(r2, r_hi),
      o.add(
          o.f(mt::kLog1pT3),
          o.mul(
              r_hi,
              o.add(
                  o.f(mt::kLog1pT4),
                  o.mul(
                      r_hi,
                      o.add(
                          o.f(mt::kLog1pT5),
                          o.mul(
                              r_hi,
                              o.add(
                                  o.f(mt::kLog1pT6),
                                  o.mul(
                                      r_hi,
                                      o.add(o.f(mt::kLog1pT7),
                                            o.mul(r_hi,
                                                  o.f(mt::kLog1pT8))))))))))));
  const auto dk = o.i64_to_f64(k);
  const auto l0 = math_formulas::two_sum(o, o.mul(dk, o.f(mt::kLn2Hi)), log_hi);
  const auto l1 = math_formulas::two_sum(o, l0.hi, r_hi);
  const auto l2 = math_formulas::two_sum(o, l1.hi, h2.hi);
  const auto lo =
      o.add(o.add(o.add(o.add(o.add(o.add(o.add(l0.lo, l1.lo), l2.lo), h2.lo),
                              o.mul(dk, o.f(mt::kLn2Lo))),
                        log_lo),
                  r_lo),
            p_tail);
  return math_formulas::quick_two_sum(o, l2.hi, lo);
}

// pow(x, y) via exp_tab_dd(y * log_dd_pow(x)); sets out_ok for lanes inside
// the fast domain (exact x == 1, or normal positive x with |x - 1| >= 2^-7 and
// |y log x| <= 700).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F pow_fast(Ops& o, typename Ops::F x,
                                             typename Ops::F y,
                                             typename Ops::M& out_ok) noexcept {
  const auto is_one = o.cmp_eq(x, o.f(1.0));
  const auto x_ok = o.band_m(
      o.band_m(o.cmp_ge(x, o.f(mt::kMinNorm)), o.cmp_le(x, o.f(mt::kMaxNorm))),
      o.cmp_ge(o.abs(o.sub(x, o.f(1.0))), o.f(mt::kPowOneDelta)));
  const auto ax = o.sel(x_ok, x, o.f(2.0));
  const auto la = math_formulas::log_dd_pow(o, ax);
  auto prod = math_formulas::two_prod(o, y, la.hi);
  prod.lo = o.add(prod.lo, o.mul(y, la.lo));
  prod = math_formulas::quick_two_sum(o, prod.hi, prod.lo);
  const auto fast_ok =
      o.band_m(x_ok, o.cmp_le(o.abs(prod.hi), o.f(mt::kPowMaxAbsLog)));
  out_ok = o.bor_m(fast_ok, is_one);
  const auto ph = o.sel(fast_ok, prod.hi, o.f(0.0));
  const auto pl = o.sel(fast_ok, prod.lo, o.f(0.0));
  return o.sel(is_one, o.f(1.0), math_formulas::exp_tab_dd<true>(o, ph, pl, 0));
}

// digamma(x) for finite 0 < x < 2 (<= 1 ULP).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F digamma_small(Ops& o,
                                                  typename Ops::F x) noexcept {
  const auto one = o.f(1.0);
  const auto lt1 = o.cmp_lt(x, one);
  const auto y = o.sel(lt1, o.add(x, one), x);
  const auto shift = o.sel(lt1, o.div(o.f(-1.0), x), o.f(0.0));
  const auto t =
      o.sub(o.sub(y, o.f(mt::kDigammaRootHi)), o.f(mt::kDigammaRootLo));
  const auto p =
      o.madd(t,
             o.madd(t,
                    o.madd(t,
                           o.madd(t,
                                  o.madd(t, o.f(mt::kDigammaSmallN[5]),
                                         o.f(mt::kDigammaSmallN[4])),
                                  o.f(mt::kDigammaSmallN[3])),
                           o.f(mt::kDigammaSmallN[2])),
                    o.f(mt::kDigammaSmallN[1])),
             o.f(mt::kDigammaSmallN[0]));
  const auto q =
      o.madd(t,
             o.madd(t,
                    o.madd(t,
                           o.madd(t,
                                  o.madd(t, o.f(mt::kDigammaSmallD[4]),
                                         o.f(mt::kDigammaSmallD[3])),
                                  o.f(mt::kDigammaSmallD[2])),
                           o.f(mt::kDigammaSmallD[1])),
                    o.f(mt::kDigammaSmallD[0])),
             one);
  const auto val =
      o.add(o.f(mt::kDigammaSmallC0Hi),
            o.add(o.f(mt::kDigammaSmallC0Lo), o.mul(t, o.div(p, q))));
  return o.add(shift, o.mul(t, val));
}

// digamma(x) for finite x >= 2 (<= 1 ULP).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F digamma_big(Ops& o,
                                                typename Ops::F x) noexcept {
  typename Ops::F hi, lo;
  math_formulas::log_normal_dd(o, x, hi, lo);
  const auto inv_x = o.div(o.f(1.0), x);
  const auto z = o.mul(inv_x, inv_x);
  const auto p =
      o.madd(z,
             o.madd(z,
                    o.madd(z,
                           o.madd(z,
                                  o.madd(z,
                                         o.madd(z, o.f(mt::kDigammaBigN[6]),
                                                o.f(mt::kDigammaBigN[5])),
                                         o.f(mt::kDigammaBigN[4])),
                                  o.f(mt::kDigammaBigN[3])),
                           o.f(mt::kDigammaBigN[2])),
                    o.f(mt::kDigammaBigN[1])),
             o.f(mt::kDigammaBigN[0]));
  const auto q =
      o.madd(z,
             o.madd(z,
                    o.madd(z,
                           o.madd(z,
                                  o.madd(z,
                                         o.madd(z, o.f(mt::kDigammaBigD[5]),
                                                o.f(mt::kDigammaBigD[4])),
                                         o.f(mt::kDigammaBigD[3])),
                                  o.f(mt::kDigammaBigD[2])),
                           o.f(mt::kDigammaBigD[1])),
                    o.f(mt::kDigammaBigD[0])),
             o.f(1.0));
  const auto corr = o.sub(o.neg(o.mul(o.f(0.5), inv_x)), o.mul(z, o.div(p, q)));
  return o.add(hi, o.add(lo, corr));
}

// Branch-free digamma(x) for positive finite x (selects small vs big lane).
template <typename Ops>
VECLIFT_MATH_INLINE typename Ops::F digamma_pos(Ops& o,
                                                typename Ops::F x) noexcept {
  const auto is_small = o.cmp_lt(x, o.f(2.0));
  const auto xs = o.sel(is_small, x, o.f(1.5));
  const auto xb = o.sel(is_small, o.f(4.0), x);
  return o.sel(is_small, math_formulas::digamma_small(o, xs),
               math_formulas::digamma_big(o, xb));
}

}  // namespace math_formulas
}  // namespace veclift

#endif
