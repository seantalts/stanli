// Single source of truth for numeric transcendental constants and formulas
// shared between C++ block_math* helpers (ScalarOps) and veclift Tier-1 JIT
// emitters (VecliftOps). Parameterized on a lightweight `Ops` policy so both
// paths execute the exact same operation order, constants, and range handling.
//
// Zero Eigen, Boost, Stan Math, or veclift IR headers.
#ifndef STANLI_BLOCK_MATH_FORMULAS_HPP
#define STANLI_BLOCK_MATH_FORMULAS_HPP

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

// Digamma rational constants.
inline constexpr double kDigammaPi = 3.1415926535897932384626433832795;
inline constexpr double kDigammaRootHi = 0x1.762d86356be3fp+0;
inline constexpr double kDigammaRootLo = 0x1.b86a722197829p-54;
inline constexpr double kDigammaSmallC0Hi = 0x1.ef72bc8ee38acp-1;
inline constexpr double kDigammaSmallC0Lo = -0x1.3879eb97bf58dp-55;
inline constexpr double kDigammaSmallN[6] = {
    -0x1.c563b54aa1a35p-2, -0x1.d0eb8aa2829bfp-2,  -0x1.40664d4f9cf48p-3,
    -0x1.56d72d91a8516p-6, -0x1.ca1a182330137p-11, -0x1.f8fc6b23a1fb2p-23};
inline constexpr double kDigammaSmallD[5] = {
    0x1.9bf8caddbbf75p+0, 0x1.d86022aecc276p-1, 0x1.de59eec9704d4p-3,
    0x1.a2aebc3a46dddp-6, 0x1.e4c15516af2f9p-11};
inline constexpr double kDigammaBigN[7] = {
    0x1.5555555555555p-4, 0x1.a5f30a5e162fcp+0, 0x1.4e5b279711ee1p+3,
    0x1.9ea933536435bp+4, 0x1.8822007acf3a3p+4, 0x1.c7d5159cfd883p+2,
    0x1.27b16d53117fap-2};
inline constexpr double kDigammaBigD[6] = {
    0x1.3e0fe1602a3b7p+4, 0x1.fd4b912c058bfp+6, 0x1.42d4db47ed9b8p+8,
    0x1.413906c26ae8ep+8, 0x1.ac1ebd618fa9ep+6, 0x1.de288aee4a22bp+2};

// Stirling difference constants (DLMF 5.11.1, matches Stan Math).
inline constexpr double kLbetaStirlingUseful = 10.0;
inline constexpr double kLbetaHalfLogTwoPi = 0.9189385332046727417803297364056;
inline constexpr double kLbetaStirling[6] = {
    0.0833333333333333333333333,   -0.00277777777777777777777778,
    0.000793650793650793650793651, -0.000595238095238095238095238,
    0.000841750841750841750841751, -0.00191752691752691752691753};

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
// Double-double arithmetic
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> quick_two_sum(Ops& o, typename Ops::F a,
                                                 typename Ops::F b) noexcept {
  const auto s = o.add(a, b);
  return {s, o.sub(b, o.sub(s, a))};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_sum(Ops& o, typename Ops::F a,
                                           typename Ops::F b) noexcept {
  const auto s = o.add(a, b);
  const auto v = o.sub(s, a);
  return {s, o.add(o.sub(a, o.sub(s, v)), o.sub(b, v))};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F two_prod_err(
    Ops& o, typename Ops::F a, typename Ops::F b, typename Ops::F p) noexcept {
  if constexpr (Ops::kUseFma) {
    return o.madd(a, b, o.neg(p));
  } else {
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
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_prod(Ops& o, typename Ops::F a,
                                            typename Ops::F b) noexcept {
  const auto p = o.mul(a, b);
  return {p, two_prod_err(o, a, b, p)};
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE Dd<Ops> two_prod_ci(Ops& o, typename Ops::F r,
                                               typename Ops::F ci) noexcept {
  const auto p = o.mul(r, ci);
  if constexpr (Ops::kUseFma) {
    return {p, o.madd(r, ci, o.neg(p))};
  } else {
    const auto ks = o.f(134217729.0);
    const auto cr = o.mul(ks, r);
    const auto rh = o.sub(cr, o.sub(cr, r));
    const auto rl = o.sub(r, rh);
    return {p, o.add(o.sub(o.mul(rh, ci), p), o.mul(rl, ci))};
  }
}

// ---------------------------------------------------------------------------
// Logarithm helpers
// ---------------------------------------------------------------------------

// High/low split of log_normal(x) for positive normal x (strictly unfused).
template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE void log_normal_dd(
    Ops& o, typename Ops::F x, typename Ops::F& out_hi,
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
  const auto z = o.mul(s, s);
  const auto w = o.mul(z, z);
  const auto t1 =
      o.mul(w, o.unfused_madd(
                   w, o.unfused_madd(w, o.f(mt::kLog1pLp6), o.f(mt::kLog1pLp4)),
                   o.f(mt::kLog1pLp2)));
  const auto t2 = o.mul(
      z, o.unfused_madd(
             w,
             o.unfused_madd(
                 w, o.unfused_madd(w, o.f(mt::kLog1pLp7), o.f(mt::kLog1pLp5)),
                 o.f(mt::kLog1pLp3)),
             o.f(mt::kLog1pLp1)));
  const auto R = o.add(t2, t1);
  const auto hfsq = o.mul(o.mul(o.f(0.5), f), f);
  const auto dk = o.sub(o.i_to_f(o.add_i(shift_bits, k)), shift);
  out_hi = o.mul(dk, o.f(mt::kLn2Hi));
  out_lo = o.sub(f, o.sub(hfsq, o.add(o.mul(s, o.add(hfsq, R)),
                                      o.mul(dk, o.f(mt::kLn2Lo)))));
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
  const auto rc = two_prod_ci(o, r_hi, ci);
  const auto r_lo = o.mul(o.sub(o.sub(f, rc.hi), rc.lo), inv_c);
  const auto r2 = o.mul(r_hi, r_hi);
  const auto h2 = two_prod(o, o.mul(o.f(-0.5), r_hi), r_hi);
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
  const auto l0 = two_sum(o, o.mul(dk, o.f(mt::kLn2Hi)), log_hi);
  const auto l1 = two_sum(o, l0.hi, r_hi);
  const auto l2 = two_sum(o, l1.hi, h2.hi);
  const auto lo =
      o.add(o.add(o.add(o.add(o.add(o.add(o.add(l0.lo, l1.lo), l2.lo), h2.lo),
                              o.mul(dk, o.f(mt::kLn2Lo))),
                        log_lo),
                  r_lo),
            p_tail);
  return quick_two_sum(o, l2.hi, lo);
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
  const auto one = o.f(1.0);
  const auto lt1 = o.cmp_lt(x, one);
  const auto y = o.sel(lt1, o.add(x, one), x);
  const auto shift = o.sel(lt1, o.div(o.f(-1.0), x), o.f(0.0));
  const auto t = o.sub(o.sub(y, o.f(kDigammaRootHi)), o.f(kDigammaRootLo));
  const auto p = o.madd(t,
                        o.madd(t,
                               o.madd(t,
                                      o.madd(t,
                                             o.madd(t, o.f(kDigammaSmallN[5]),
                                                    o.f(kDigammaSmallN[4])),
                                             o.f(kDigammaSmallN[3])),
                                      o.f(kDigammaSmallN[2])),
                               o.f(kDigammaSmallN[1])),
                        o.f(kDigammaSmallN[0]));
  const auto q = o.madd(t,
                        o.madd(t,
                               o.madd(t,
                                      o.madd(t,
                                             o.madd(t, o.f(kDigammaSmallD[4]),
                                                    o.f(kDigammaSmallD[3])),
                                             o.f(kDigammaSmallD[2])),
                                      o.f(kDigammaSmallD[1])),
                               o.f(kDigammaSmallD[0])),
                        one);
  const auto val = o.add(o.f(kDigammaSmallC0Hi),
                         o.add(o.f(kDigammaSmallC0Lo), o.mul(t, o.div(p, q))));
  return o.add(shift, o.mul(t, val));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F digamma_big(
    Ops& o, typename Ops::F x) noexcept {
  typename Ops::F hi, lo;
  log_normal_dd(o, x, hi, lo);
  const auto inv_x = o.div(o.f(1.0), x);
  const auto z = o.mul(inv_x, inv_x);
  const auto p =
      o.madd(z,
             o.madd(z,
                    o.madd(z,
                           o.madd(z,
                                  o.madd(z,
                                         o.madd(z, o.f(kDigammaBigN[6]),
                                                o.f(kDigammaBigN[5])),
                                         o.f(kDigammaBigN[4])),
                                  o.f(kDigammaBigN[3])),
                           o.f(kDigammaBigN[2])),
                    o.f(kDigammaBigN[1])),
             o.f(kDigammaBigN[0]));
  const auto q =
      o.madd(z,
             o.madd(z,
                    o.madd(z,
                           o.madd(z,
                                  o.madd(z,
                                         o.madd(z, o.f(kDigammaBigD[5]),
                                                o.f(kDigammaBigD[4])),
                                         o.f(kDigammaBigD[3])),
                                  o.f(kDigammaBigD[2])),
                           o.f(kDigammaBigD[1])),
                    o.f(kDigammaBigD[0])),
             o.f(1.0));
  const auto corr = o.sub(o.neg(o.mul(o.f(0.5), inv_x)), o.mul(z, o.div(p, q)));
  return o.add(hi, o.add(lo, corr));
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lbeta_stirling_diff(
    Ops& o, typename Ops::F x) noexcept {
  const auto inv_x = o.div(o.f(1.0), x);
  const auto z = o.mul(inv_x, inv_x);
  const auto p = o.madd(z,
                        o.madd(z,
                               o.madd(z,
                                      o.madd(z,
                                             o.madd(z, o.f(kLbetaStirling[5]),
                                                    o.f(kLbetaStirling[4])),
                                             o.f(kLbetaStirling[3])),
                                      o.f(kLbetaStirling[2])),
                               o.f(kLbetaStirling[1])),
                        o.f(kLbetaStirling[0]));
  return o.mul(inv_x, p);
}

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F lgamma_select(
    Ops& o, typename Ops::F x) noexcept {
  const auto is_small = o.cmp_lt(x, o.f(2.0));
  const auto is_mid = o.band_m(o.cmp_ge(x, o.f(2.0)), o.cmp_lt(x, o.f(8.0)));
  const auto xs = o.sel(is_small, x, o.f(1.5));
  const auto xm = o.sel(is_mid, x, o.f(4.5));
  const auto xb = o.sel(o.cmp_ge(x, o.f(8.0)), x, o.f(16.0));
  const auto ys = o.lgamma_small(xs);
  const auto ym = o.lgamma_mid(xm);
  const auto yb = o.lgamma_big(xb);
  return o.sel(is_small, ys, o.sel(is_mid, ym, yb));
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
  return o.sub(o.add(lgamma_select(o, xs), lgamma_select(o, ys)),
               lgamma_select(o, o.add(xs, ys)));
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
  return o.add(o.add(stir, lgamma_select(o, xs)), sdiff);
}

// ---------------------------------------------------------------------------
// Exponential & hyperbolic formulas
// ---------------------------------------------------------------------------

template <typename Ops>
STANLI_BLOCK_ALWAYS_INLINE typename Ops::F expm1_tiny(
    Ops& o, typename Ops::F x) noexcept {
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
  const auto r_hi = o.sub(t1, p2);
  const auto r_lo = o.madd(o.neg(kd), o.f(kPiO2_3), o.sub(o.sub(t1, r_hi), p2));
  return {r_hi, r_lo, o.abs(p2), ki};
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
  const auto w = quick_two_sum(o, o.f(1.0), o.mul(o.f(-0.5), r2));
  return o.add(w.hi, o.add(w.lo, o.madd(r4, p, o.neg(o.mul(r_hi, r_lo)))));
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
