// Single source of truth for numeric transcendental constants and formulas
// shared between C++ block_math* helpers (ScalarOps) and veclift Tier-1 JIT
// emitters (VecliftOps). Parameterized on a lightweight `Ops` policy so both
// paths execute the exact same operation order, constants, and range handling.
//
// Zero Eigen, Boost, Stan Math, or veclift IR headers.
#ifndef STANLI_BLOCK_MATH_FORMULAS_HPP
#define STANLI_BLOCK_MATH_FORMULAS_HPP

#include <veclift/math_formulas.hpp>
#include <veclift/math_tables.hpp>

#include <cstdint>

#ifndef STANLI_BLOCK_ALWAYS_INLINE
#if defined(__clang__) || defined(__GNUC__)
#define STANLI_BLOCK_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define STANLI_BLOCK_ALWAYS_INLINE __forceinline
#else
#define STANLI_BLOCK_ALWAYS_INLINE inline
#endif
#endif

namespace stanli {
namespace block_math {

// ---------------------------------------------------------------------------
// Shared mathematical constants (single source of truth)
// ---------------------------------------------------------------------------

inline constexpr double kTanhZeroMax = 0x1.0p-28;
inline constexpr double kSinhZeroMax = 0x1.0p-28;
inline constexpr double kTanhT3 = -0x1.5555555555555p-2;
inline constexpr double kTanhT5 = 0x1.1111111111111p-3;
inline constexpr double kTanhT7 = -0x1.ba1ba1ba1ba1cp-5;
inline constexpr double kTanhT9 = 0x1.664f4882c10fap-6;
inline constexpr double kTanhT11 = -0x1.226e355e6c23dp-7;
inline constexpr double kTanhT13 = 0x1.d6d3d0e157de0p-9;

// Cody-Waite 3-part pi/2 constants (33 + 33 + 53 = 119 bits): kd * kPiO2_1 and
// kd * kPiO2_2 are exact for |kd| <= 2^19 (|x| <= kTrigFastMax = 2^19).
inline constexpr double kTrigFastMax = 0x1.0p19;
inline constexpr double kTrigNearZeroMax = 0x1.0p-27;
inline constexpr double kTrigCancelGuard = 0x1.0p-30;
inline constexpr double kTrigPiO4 = 0x1.921fb54442d18p-1;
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
inline constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215452;
inline constexpr double kTwoOverSqrtPiHi = 0x1.20dd750429b6dp+0;
inline constexpr double kTwoOverSqrtPiLo = 0x1.1ae3a914fed80p-56;

// Chebyshev minimax for (sin(r)/r - 1)/r^2 on [0, (pi/4)^2].
inline constexpr double kSinC1 = -0x1.5555555555555p-3;
inline constexpr double kSinC2 = 0x1.1111111111110p-7;
inline constexpr double kSinC3 = -0x1.a01a01a019938p-13;
inline constexpr double kSinC4 = 0x1.71de3a5460a17p-19;
inline constexpr double kSinC5 = -0x1.ae645412d7c83p-26;
inline constexpr double kSinC6 = 0x1.61217f18c2927p-33;
inline constexpr double kSinC7 = -0x1.ab17db2f2454bp-41;

// Chebyshev minimax for (cos(r) - 1 + 0.5*r^2)/r^4 on [0, (pi/4)^2].
inline constexpr double kCosC1 = 0x1.5555555555555p-5;
inline constexpr double kCosC2 = -0x1.6c16c16c16967p-10;
inline constexpr double kCosC3 = 0x1.a01a019f4ebc8p-16;
inline constexpr double kCosC4 = -0x1.27e4fa17e834bp-22;
inline constexpr double kCosC5 = 0x1.1eeb68f65afa5p-29;
inline constexpr double kCosC6 = -0x1.907dabea175ddp-37;

// Chebyshev minimax for (atan(t)/t - 1)/t^2 on [0, tan(pi/8)^2].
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

// Chebyshev minimax for (asin(s)/s - 1)/s^2 on [0, 0.25].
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

// Chebyshev minimax for (erf(x)/x - 2/sqrt(pi))/x^2 on [0, 1.25^2].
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

// Digamma rational constants (re-exported from veclift/math_tables.hpp).
using veclift::math_tables::kDigammaBigD;
using veclift::math_tables::kDigammaBigN;
using veclift::math_tables::kDigammaPi;
using veclift::math_tables::kDigammaRootHi;
using veclift::math_tables::kDigammaRootLo;
using veclift::math_tables::kDigammaSmallC0Hi;
using veclift::math_tables::kDigammaSmallC0Lo;
using veclift::math_tables::kDigammaSmallD;
using veclift::math_tables::kDigammaSmallN;

// Stirling difference constants (DLMF 5.11.1, matches Stan Math's cutoff
// x >= 10.0 with B_14 included for < 0.1 ULP truncation error).
inline constexpr double kLbetaStirlingUseful = 10.0;
inline constexpr double kLbetaHalfLogTwoPi = 0.9189385332046727417803297364056;
inline constexpr double kLbetaStirling[7] = {
    0.0833333333333333333333333,   -0.00277777777777777777777778,
    0.000793650793650793650793651, -0.000595238095238095238095238,
    0.000841750841750841750841751, -0.00191752691752691752691753,
    0.00641025641025641025641026};

namespace formulas {

namespace mt = ::veclift::math_tables;

template <typename Ops>
struct Dd {
  typename Ops::F hi;
  typename Ops::F lo;
};

template <typename Ops>
struct TrigRed {
  typename Ops::F r_hi;
  typename Ops::F r_lo;
  typename Ops::F p2_abs;
  typename Ops::I q;
};

// ---------------------------------------------------------------------------
// Double-double arithmetic (delegated to veclift/math_formulas.hpp)
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> quick_two_sum(Ops& o, typename Ops::F a,
                                                 typename Ops::F b) noexcept {
  const auto r = ::veclift::math_formulas::quick_two_sum(o, a, b);
  return {r.hi, r.lo};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_sum(Ops& o, typename Ops::F a,
                                           typename Ops::F b) noexcept {
  const auto r = ::veclift::math_formulas::two_sum(o, a, b);
  return {r.hi, r.lo};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F two_prod_err(
    Ops& o, typename Ops::F a, typename Ops::F b, typename Ops::F p) noexcept {
  return ::veclift::math_formulas::two_prod_err(o, a, b, p);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_prod(Ops& o, typename Ops::F a,
                                            typename Ops::F b) noexcept {
  const auto r = ::veclift::math_formulas::two_prod(o, a, b);
  return {r.hi, r.lo};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_prod_ci(Ops& o, typename Ops::F r,
                                               typename Ops::F ci) noexcept {
  const auto res = ::veclift::math_formulas::two_prod_ci(o, r, ci);
  return {res.hi, res.lo};
}

// ---------------------------------------------------------------------------
// Logarithm helpers
// ---------------------------------------------------------------------------

// High/low split of log_normal(x) for positive normal x (strictly unfused).
template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE void log_normal_dd(
    Ops& o, typename Ops::F x, typename Ops::F& out_hi,
    typename Ops::F& out_lo) noexcept {
  ::veclift::math_formulas::log_normal_dd(o, x, out_hi, out_lo);
}

// Accurate log1p(u) for u in [-0.5, 0] (zero cancellation near 0).
template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F log1p_neg_half(
    Ops& o, typename Ops::F u) noexcept {
  const auto is_tiny = o.cmp_lt(o.abs(u), o.f(mt::kLog1pTinyMax));
  const auto ut = o.sel(is_tiny, u, o.f(0.0));
  const auto ul = o.sel(is_tiny, o.f(1.0), o.add(o.f(1.0), u));
  return o.sel(is_tiny, o.log1p_tiny(ut), o.log_normal(ul));
}

// log1m(x) for x in [-1, 1) (preserves signed zero: +0 -> -0, -0 -> +0).
template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F log1m_fast(
    Ops& o, typename Ops::F xs) noexcept {
  const auto zero = o.f(0.0);
  const auto one = o.f(1.0);
  const auto use_log = o.cmp_gt(xs, o.f(0.25));
  const auto r_small = o.log1p_unit(o.sel(use_log, zero, o.neg(xs)));
  const auto u1 = o.sel(use_log, o.sub(one, xs), one);
  const auto c = o.sel(use_log, o.sub(o.sub(one, u1), xs), zero);
  const auto r_large = o.add(o.log_normal(u1), o.div(c, u1));
  const auto r = o.sel(use_log, r_large, r_small);
  return o.sel(o.cmp_eq(xs, zero), o.neg(xs), r);
}

// Extended-precision log(x) (~85+ bits) for positive normal finite x with
// |x - 1| >= 1/128 using kLogTab[128]. Feeds pow(a, b).
template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> log_dd_pow(Ops& o,
                                              typename Ops::F x) noexcept {
  const auto r = ::veclift::math_formulas::log_dd_pow(o, x);
  return {r.hi, r.lo};
}

// ---------------------------------------------------------------------------
// Error functions (erfc_slope, erf_near, erf_slope)
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F erfc_slope(
    Ops& o, typename Ops::F x) noexcept {
  const auto a0 = o.abs(x);
  const auto clamp = o.f(mt::kErfcClamp);
  const auto big = o.lnot(o.cmp_le(a0, clamp));
  const auto a = o.sel(big, clamp, a0);
  const auto hi = o.mul(a, a);
  const auto lo = two_prod_err(o, a, a, hi);
  const auto e = o.template exp_tab_dd<mt::kErfcExpBias>(o.neg(hi), o.neg(lo));
  const auto y =
      o.mul(o.mul(o.f(-kTwoOverSqrtPi), e), o.f(mt::kErfcExpUnscale));
  const auto big_val = o.sel(o.cmp_eq(x, x), o.f(-0.0), x);
  return o.sel(big, big_val, y);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F erf_slope(
    Ops& o, typename Ops::F x) noexcept {
  return o.neg(erfc_slope(o, x));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F erf_near(
    Ops& o, typename Ops::F x) noexcept {
  const auto x2 = o.mul(x, x);
  const auto x4 = o.mul(x2, x2);
  const auto x8 = o.mul(x4, x4);
  const auto p12 = o.madd(x2, o.f(kErfC2), o.f(kErfC1));
  const auto p34 = o.madd(x2, o.f(kErfC4), o.f(kErfC3));
  const auto p56 = o.madd(x2, o.f(kErfC6), o.f(kErfC5));
  const auto p78 = o.madd(x2, o.f(kErfC8), o.f(kErfC7));
  const auto p910 = o.madd(x2, o.f(kErfC10), o.f(kErfC9));
  const auto p1112 = o.madd(x2, o.f(kErfC12), o.f(kErfC11));
  const auto q14 = o.madd(x4, p34, p12);
  const auto q58 = o.madd(x4, p78, p56);
  const auto q912 = o.madd(x4, p1112, p910);
  const auto p = o.madd(x8, o.madd(x8, o.f(kErfC13), q912), q58);
  const auto q = o.madd(x8, p, q14);
  const auto p0 = two_prod(o, x, o.f(kTwoOverSqrtPiHi));
  const auto r = o.add(
      p0.hi,
      o.add(p0.lo, o.madd(o.mul(x, x2), q, o.mul(x, o.f(kTwoOverSqrtPiLo)))));
  return o.sel(o.cmp_lt(o.abs(x), o.f(kTrigNearZeroMax)), p0.hi, r);
}

// ---------------------------------------------------------------------------
// Digamma & lbeta
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F digamma_small(
    Ops& o, typename Ops::F x) noexcept {
  return ::veclift::math_formulas::digamma_small(o, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F digamma_big(
    Ops& o, typename Ops::F x) noexcept {
  return ::veclift::math_formulas::digamma_big(o, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lbeta_stirling_diff(
    Ops& o, typename Ops::F x) noexcept {
  const auto inv_x = o.div(o.f(1.0), x);
  const auto z = o.mul(inv_x, inv_x);
  const auto p =
      o.madd(z,
             o.madd(z,
                    o.madd(z,
                           o.madd(z,
                                  o.madd(z,
                                         o.madd(z, o.f(kLbetaStirling[6]),
                                                o.f(kLbetaStirling[5])),
                                         o.f(kLbetaStirling[4])),
                                  o.f(kLbetaStirling[3])),
                           o.f(kLbetaStirling[2])),
                    o.f(kLbetaStirling[1])),
             o.f(kLbetaStirling[0]));
  return o.mul(inv_x, p);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lbeta_both_big(
    Ops& o, typename Ops::F xs, typename Ops::F ys) noexcept {
  const auto xys = o.add(xs, ys);
  const auto r = o.div(xs, xys);
  const auto sdiff =
      o.sub(o.add(lbeta_stirling_diff(o, xs), lbeta_stirling_diff(o, ys)),
            lbeta_stirling_diff(o, xys));
  const auto stir =
      o.sub(o.add(o.add(o.mul(o.sub(xs, o.f(0.5)), o.log_normal(r)),
                        o.mul(ys, log1p_neg_half(o, o.neg(r)))),
                  o.f(kLbetaHalfLogTwoPi)),
            o.mul(o.f(0.5), o.log_normal(ys)));
  return o.add(stir, sdiff);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lbeta_small_y(
    Ops& o, typename Ops::F xs, typename Ops::F ys) noexcept {
  return o.sub(o.add(o.lgamma_pos(xs), o.lgamma_pos(ys)),
               o.lgamma_pos(o.add(xs, ys)));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lbeta_mixed(
    Ops& o, typename Ops::F xs, typename Ops::F ys) noexcept {
  const auto xys = o.add(xs, ys);
  const auto r = o.div(xs, xys);
  const auto sdiff =
      o.sub(lbeta_stirling_diff(o, ys), lbeta_stirling_diff(o, xys));
  const auto stir =
      o.add(o.mul(o.sub(ys, o.f(0.5)), log1p_neg_half(o, o.neg(r))),
            o.mul(xs, o.sub(o.f(1.0), o.log_normal(xys))));
  return o.add(o.add(stir, o.lgamma_pos(xs)), sdiff);
}

// ---------------------------------------------------------------------------
// Exponential & hyperbolic formulas
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F expm1_tiny(
    Ops& o, typename Ops::F x) noexcept {
  return ::veclift::math_formulas::expm1_tiny(o, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F expm1_tab(
    Ops& o, typename Ops::F x) noexcept {
  typename Ops::F s, p;
  o.exp_tab_parts(x, s, p);
  return o.madd(s, p, o.sub(s, o.f(1.0)));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F sinh_tiny(
    Ops& o, typename Ops::F x) noexcept {
  const auto x2 = o.mul(x, x);
  const auto p = o.madd(
      x2,
      o.madd(x2,
             o.madd(x2, o.madd(x2, o.f(mt::kExpm1E11), o.f(mt::kExpm1E9)),
                    o.f(mt::kExpm1E7)),
             o.f(mt::kExpC5)),
      o.f(mt::kExpC3));
  return o.sel(o.cmp_lt(o.abs(x), o.f(kSinhZeroMax)), x,
               o.madd(o.mul(x, x2), p, x));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F sinh_tab(
    Ops& o, typename Ops::F x) noexcept {
  const auto t = expm1_tab(o, o.abs(x));
  const auto mag = o.mul(o.f(0.5), o.add(t, o.div(t, o.add(t, o.f(1.0)))));
  return o.copysign(mag, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F cosh_tab(
    Ops& o, typename Ops::F x) noexcept {
  const auto e = o.exp_tab(o.abs(x));
  return o.mul(o.f(0.5), o.add(e, o.div(o.f(1.0), e)));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F tanh_tiny(
    Ops& o, typename Ops::F x) noexcept {
  const auto x2 = o.mul(x, x);
  const auto p =
      o.madd(x2,
             o.madd(x2,
                    o.madd(x2,
                           o.madd(x2, o.madd(x2, o.f(kTanhT13), o.f(kTanhT11)),
                                  o.f(kTanhT9)),
                           o.f(kTanhT7)),
                    o.f(kTanhT5)),
             o.f(kTanhT3));
  return o.sel(o.cmp_lt(o.abs(x), o.f(kTanhZeroMax)), x,
               o.madd(o.mul(x, x2), p, x));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F tanh_tab(
    Ops& o, typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto twenty = o.f(20.0);
  const auto one = o.f(1.0);
  const auto two = o.f(2.0);
  const auto ax = o.sel(o.cmp_lt(a, twenty), a, twenty);
  const auto mx = o.mul(o.f(-2.0), ax);
  typename Ops::F s, p;
  o.exp_tab_parts(mx, s, p);
  const auto u = o.neg(o.madd(s, p, o.sub(s, one)));
  const auto em = o.madd(s, p, s);
  const auto r_lo = o.div(u, o.sub(two, u));
  const auto r_hi = o.sub(one, o.div(o.mul(two, em), o.add(one, em)));
  const auto mag =
      o.sel(o.cmp_ge(a, twenty), one, o.sel(o.cmp_ge(a, o.f(0.5)), r_hi, r_lo));
  return o.copysign(mag, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F tanh_slope(
    Ops& o, typename Ops::F x) noexcept {
  const auto e = o.exp_tab(o.neg(o.abs(x)));
  const auto r = o.div(o.mul(o.f(2.0), e), o.madd(e, e, o.f(1.0)));
  return o.mul(r, r);
}

// ---------------------------------------------------------------------------
// Trigonometric & inverse-trigonometric formulas
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE TrigRed<Ops> trig_reduce(
    Ops& o, typename Ops::F x) noexcept {
  const auto shift = o.f(mt::kRoundShift);
  const auto shift_bits = o.i(static_cast<int64_t>(mt::kRoundShiftBits));
  const auto z = o.madd(x, o.f(kTwoOverPi), shift);
  const auto kd = o.sub(z, shift);
  const auto ki = o.sub_i(o.f_to_i(z), shift_bits);
  const auto t1 = o.madd(o.neg(kd), o.f(kPiO2_1), x);
  const auto p2 = o.mul(kd, o.f(kPiO2_2));
  const auto r_hi0 = o.sub(t1, p2);
  const auto r_lo0 =
      o.madd(o.neg(kd), o.f(kPiO2_3), o.sub(o.sub(t1, r_hi0), p2));
  const auto rn = quick_two_sum(o, r_hi0, r_lo0);
  return {rn.hi, rn.lo, o.abs(p2), ki};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F sin_estrin(
    Ops& o, typename Ops::F r_hi, typename Ops::F r2, typename Ops::F r4,
    typename Ops::F r_lo) noexcept {
  const auto p12 = o.madd(r2, o.f(kSinC2), o.f(kSinC1));
  const auto p34 = o.madd(r2, o.f(kSinC4), o.f(kSinC3));
  const auto p56 = o.madd(r2, o.f(kSinC6), o.f(kSinC5));
  const auto p = o.madd(r4, o.madd(r4, o.madd(r4, o.f(kSinC7), p56), p34), p12);
  return o.add(r_hi, o.madd(o.mul(r_hi, r2), p,
                            o.madd(o.mul(o.f(-0.5), r2), r_lo, r_lo)));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F cos_estrin(
    Ops& o, typename Ops::F r_hi, typename Ops::F r2, typename Ops::F r4,
    typename Ops::F r_lo) noexcept {
  const auto p12 = o.madd(r2, o.f(kCosC2), o.f(kCosC1));
  const auto p34 = o.madd(r2, o.f(kCosC4), o.f(kCosC3));
  const auto p56 = o.madd(r2, o.f(kCosC6), o.f(kCosC5));
  const auto p = o.madd(r4, o.madd(r4, p56, p34), p12);
  const auto r2_lo = two_prod_err(o, r_hi, r_hi, r2);
  const auto w = quick_two_sum(o, o.f(1.0), o.mul(o.f(-0.5), r2));
  return o.add(
      w.hi,
      o.add(w.lo,
            o.madd(r4, p, o.madd(o.f(-0.5), r2_lo, o.neg(o.mul(r_hi, r_lo))))));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::M trig_fast_ok(
    Ops& o, typename Ops::F x, const TrigRed<Ops>& t) noexcept {
  const auto ax = o.abs(x);
  const auto bad_cancel =
      o.band_m(o.cmp_gt(ax, o.f(1.0)),
               o.cmp_lt(o.abs(t.r_hi), o.add(o.f(kTrigCancelGuard), t.p2_abs)));
  return o.band_m(o.cmp_le(ax, o.f(kTrigFastMax)), o.lnot(bad_cancel));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F sin_fast(
    Ops& o, typename Ops::F x, const TrigRed<Ops>& t) noexcept {
  const auto r2 = o.mul(t.r_hi, t.r_hi);
  const auto r4 = o.mul(r2, r2);
  const auto sv = sin_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto cv = cos_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto q1 = o.cmp_ne_i(o.band(t.q, o.i(1)), o.i(0));
  const auto q2 = o.cmp_ne_i(o.band(t.q, o.i(2)), o.i(0));
  const auto mag = o.sel(q1, cv, sv);
  const auto signed_v = o.sel(q2, o.neg(mag), mag);
  return o.sel(o.cmp_lt(o.abs(x), o.f(kTrigNearZeroMax)), x, signed_v);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F cos_fast(
    Ops& o, const TrigRed<Ops>& t) noexcept {
  const auto r2 = o.mul(t.r_hi, t.r_hi);
  const auto r4 = o.mul(r2, r2);
  const auto sv = sin_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto cv = cos_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto q1 = o.cmp_ne_i(o.band(t.q, o.i(1)), o.i(0));
  const auto q2 = o.cmp_ne_i(o.band(o.add_i(t.q, o.i(1)), o.i(2)), o.i(0));
  const auto mag = o.sel(q1, sv, cv);
  return o.sel(q2, o.neg(mag), mag);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F tan_fast(
    Ops& o, typename Ops::F x, const TrigRed<Ops>& t) noexcept {
  const auto r2 = o.mul(t.r_hi, t.r_hi);
  const auto r4 = o.mul(r2, r2);
  const auto s = sin_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto c = cos_estrin(o, t.r_hi, r2, r4, t.r_lo);
  const auto q1 = o.cmp_ne_i(o.band(t.q, o.i(1)), o.i(0));
  const auto v = o.sel(q1, o.div(o.neg(c), s), o.div(s, c));
  return o.sel(o.cmp_lt(o.abs(x), o.f(kTrigNearZeroMax)), x, v);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F atan_core(
    Ops& o, typename Ops::F t) noexcept {
  const auto t2 = o.mul(t, t);
  const auto t4 = o.mul(t2, t2);
  const auto t8 = o.mul(t4, t4);
  const auto p12 = o.madd(t2, o.f(kAtanC2), o.f(kAtanC1));
  const auto p34 = o.madd(t2, o.f(kAtanC4), o.f(kAtanC3));
  const auto p56 = o.madd(t2, o.f(kAtanC6), o.f(kAtanC5));
  const auto p78 = o.madd(t2, o.f(kAtanC8), o.f(kAtanC7));
  const auto p910 = o.madd(t2, o.f(kAtanC10), o.f(kAtanC9));
  const auto q14 = o.madd(t4, p34, p12);
  const auto q58 = o.madd(t4, p78, p56);
  const auto q911 = o.madd(t4, o.f(kAtanC11), p910);
  const auto p = o.madd(t8, o.madd(t8, q911, q58), q14);
  return o.madd(o.mul(t, t2), p, t);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F atan_full(
    Ops& o, typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto zero = o.f(0.0);
  const auto one = o.f(1.0);
  const auto r0 = o.cmp_le(a, o.f(kTanPiO8));
  const auto r2 = o.cmp_gt(a, o.f(kTan3PiO8));
  const auto r1 = o.band_m(o.lnot(r0), o.lnot(r2));
  const auto num = o.sel(r0, a, o.sel(r2, o.f(-1.0), o.sub(a, one)));
  const auto den_ts = two_sum(o, a, one);
  const auto den_hi = o.sel(r1, den_ts.hi, o.sel(r0, one, a));
  const auto den_lo = o.sel(r1, den_ts.lo, zero);
  const auto inv_d = o.sel(r0, one, o.div(one, den_hi));
  const auto t = o.sel(r0, a, o.mul(num, inv_d));
  const auto tp = two_prod(o, o.neg(t), den_hi);
  const auto t_lo = o.sel(
      r1,
      o.mul(o.sub(o.add(o.add(tp.hi, num), tp.lo), o.mul(t, den_lo)), inv_d),
      zero);
  const auto off_hi =
      o.sel(r0, zero, o.sel(r2, o.f(kPiO2Hi), o.f(0.5 * kPiO2Hi)));
  const auto off_lo =
      o.sel(r0, zero, o.sel(r2, o.f(kPiO2Lo), o.f(0.5 * kPiO2Lo)));
  const auto tv = atan_core(o, t);
  const auto corr = o.mul(t_lo, o.madd(o.neg(t), t, one));
  const auto s = quick_two_sum(o, off_hi, tv);
  const auto mag = o.add(s.hi, o.add(s.lo, o.add(off_lo, corr)));
  const auto res = o.copysign(mag, x);
  const auto body = o.sel(o.cmp_lt(a, o.f(kTrigNearZeroMax)), x, res);
  return o.sel(o.cmp_eq(a, a), body, x);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F atan_unit(
    Ops& o, typename Ops::F r) noexcept {
  const auto zero = o.f(0.0);
  const auto one = o.f(1.0);
  const auto hi = o.cmp_gt(r, o.f(kTanPiO8));
  const auto num = o.sel(hi, o.sub(r, one), r);
  const auto den_ts = two_sum(o, r, one);
  const auto den_hi = o.sel(hi, den_ts.hi, one);
  const auto den_lo = o.sel(hi, den_ts.lo, zero);
  const auto inv_d = o.sel(hi, o.div(one, den_hi), one);
  const auto t = o.sel(hi, o.mul(num, inv_d), r);
  const auto tp = two_prod(o, o.neg(t), den_hi);
  const auto t_lo = o.sel(
      hi,
      o.mul(o.sub(o.add(o.add(tp.hi, num), tp.lo), o.mul(t, den_lo)), inv_d),
      zero);
  const auto off_hi = o.sel(hi, o.f(0.5 * kPiO2Hi), zero);
  const auto off_lo = o.sel(hi, o.f(0.5 * kPiO2Lo), zero);
  const auto tv = atan_core(o, t);
  const auto corr = o.mul(t_lo, o.madd(o.neg(t), t, one));
  const auto s = quick_two_sum(o, off_hi, tv);
  return o.add(s.hi, o.add(s.lo, o.add(off_lo, corr)));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F atan2_fast(
    Ops& o, typename Ops::F y, typename Ops::F x) noexcept {
  const auto ay = o.abs(y);
  const auto ax = o.abs(x);
  const auto swap = o.cmp_gt(ay, ax);
  const auto num = o.sel(swap, ax, ay);
  const auto den = o.sel(swap, ay, ax);
  const auto a = atan_unit(o, o.div(num, den));
  const auto xneg = o.cmp_ne_i(o.lshr(o.f_to_i(x), 63), o.i(0));
  const auto mag =
      o.sel(swap,
            o.sel(xneg, o.add(o.add(o.f(kPiO2Hi), a), o.f(kPiO2Lo)),
                  o.add(o.sub(o.f(kPiO2Hi), a), o.f(kPiO2Lo))),
            o.sel(xneg, o.add(o.sub(o.f(kPiHi), a), o.f(kPiLo)), a));
  return o.copysign(mag, y);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F asin_tail(
    Ops& o, typename Ops::F s) noexcept {
  const auto s2 = o.mul(s, s);
  const auto s4 = o.mul(s2, s2);
  const auto s8 = o.mul(s4, s4);
  const auto p12 = o.madd(s2, o.f(kAsinC2), o.f(kAsinC1));
  const auto p34 = o.madd(s2, o.f(kAsinC4), o.f(kAsinC3));
  const auto p56 = o.madd(s2, o.f(kAsinC6), o.f(kAsinC5));
  const auto p78 = o.madd(s2, o.f(kAsinC8), o.f(kAsinC7));
  const auto p910 = o.madd(s2, o.f(kAsinC10), o.f(kAsinC9));
  const auto p1112 = o.madd(s2, o.f(kAsinC12), o.f(kAsinC11));
  const auto q14 = o.madd(s4, p34, p12);
  const auto q58 = o.madd(s4, p78, p56);
  const auto q912 = o.madd(s4, p1112, p910);
  const auto q = o.madd(s8, o.madd(s8, o.f(kAsinC13), q912), q58);
  return o.mul(o.mul(s, s2), o.madd(s8, q, q14));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F asin_fast(
    Ops& o, typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto hi = o.cmp_gt(a, o.f(0.5));
  const auto s = o.sel(hi, o.sqrt(o.mul(o.f(0.5), o.sub(o.f(1.0), a))), a);
  const auto tail = asin_tail(o, s);
  const auto lo_v = o.add(a, tail);
  const auto w = two_sum(o, o.f(kPiO2Hi), o.mul(o.f(-2.0), s));
  const auto hi_v =
      o.add(w.hi, o.add(w.lo, o.sub(o.f(kPiO2Lo), o.mul(o.f(2.0), tail))));
  const auto res = o.copysign(o.sel(hi, hi_v, lo_v), x);
  return o.sel(o.cmp_lt(a, o.f(kTrigNearZeroMax)), x, res);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F acos_fast(
    Ops& o, typename Ops::F x) noexcept {
  const auto a = o.abs(x);
  const auto hi = o.cmp_gt(a, o.f(0.5));
  const auto s = o.sel(hi, o.sqrt(o.mul(o.f(0.5), o.sub(o.f(1.0), a))), x);
  const auto tail = asin_tail(o, s);
  const auto wl = two_sum(o, o.f(kPiO2Hi), o.neg(x));
  const auto lo_v = o.add(wl.hi, o.add(wl.lo, o.sub(o.f(kPiO2Lo), tail)));
  const auto pos_hi = o.mul(o.f(2.0), o.add(s, tail));
  const auto wn = two_sum(o, o.f(kPiHi), o.mul(o.f(-2.0), s));
  const auto neg_hi =
      o.add(wn.hi, o.add(wn.lo, o.sub(o.f(kPiLo), o.mul(o.f(2.0), tail))));
  return o.sel(hi, o.sel(o.cmp_ge(x, o.f(0.0)), pos_hi, neg_hi), lo_v);
}

}  // namespace formulas
}  // namespace block_math
}  // namespace stanli

#endif  // STANLI_BLOCK_MATH_FORMULAS_HPP
