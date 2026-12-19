// Optional Layer 2: canonical polymorphic F64 and F64V transcendental math
// emitters over veclift::Builder, sharing ONE constexpr table/constant header
// (veclift/math_tables.hpp).
//
// Zero external dependencies beyond <cstdint> and veclift Layer 1/math_tables.
// Every emitter preserves exact IEEE-754 operation order (including unfused
// rounding steps at kRoundShift ties) and respects the caller's `use_fma` flag
// so interpreter, AOT lane helpers, scalar JIT, and SIMD kernels stay
// bit-for-bit aligned when configured with the same FMA policy.
#ifndef VECLIFT_MATH_HPP
#define VECLIFT_MATH_HPP

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "veclift/ir.hpp"
#include "veclift/math_tables.hpp"

namespace veclift {
namespace math {

namespace mt = ::veclift::math_tables;

inline uint64_t double_bits(double x) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
inline double bits_double(uint64_t u) noexcept {
  double x = 0.0;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

inline constexpr MemTag kDefaultConstTag{0, /*readonly=*/true,
                                         /*movable=*/false};

// Polymorphic emitter for Type::F64 (`is_vec == false`) and Type::F64V
// (`is_vec == true`, vector width `lanes`).
struct MathEmitter {
  Builder& b;
  int lanes;
  bool use_fma;
  bool is_vec;

  MathEmitter(Builder& builder, int w, bool fma, bool vec) noexcept
      : b(builder), lanes(w), use_fma(fma), is_vec(vec) {}

  static MathEmitter scalar(Builder& builder, bool fma) noexcept {
    return MathEmitter(builder, 1, fma, false);
  }
  static MathEmitter vec(Builder& builder, int w, bool fma) noexcept {
    return MathEmitter(builder, w, fma, true);
  }

  Type fty() const noexcept { return is_vec ? Type::F64V : Type::F64; }
  Type ity() const noexcept { return is_vec ? Type::I64V : Type::I64; }

  Value fconst(double v) const {
    return is_vec ? b.splat(b.cf64(v)) : b.cf64(v);
  }
  Value iconst(int64_t v) const {
    return is_vec ? b.splat(b.ci64(v)) : b.ci64(v);
  }
  Value ptr(const void* p) const {
    return b.ci64(static_cast<int64_t>(reinterpret_cast<uintptr_t>(p)));
  }

  Value madd(Value a, Value c, Value d) const {
    return use_fma ? b.fma(a, c, d, FmaKind::MulAdd) : b.add(b.mul(a, c), d);
  }
  // Exact IEEE mul+add even when use_fma is true (e.g. kRoundShift ties).
  Value unfused_madd(Value a, Value c, Value d) const {
    return b.add(b.mul(a, c), d);
  }
  Value sel(Value cond, Value t, Value f) const {
    return is_vec ? b.vselect(cond, t, f) : b.select(cond, t, f);
  }
  Value f_to_i(Value v) const { return b.bitcast(v, ity()); }
  Value i_to_f(Value v) const { return b.bitcast(v, fty()); }

  // -------------------------------------------------------------------------
  // Exponential family
  // -------------------------------------------------------------------------

  // Pure-ALU exp(x) for |x| <= 700 using Estrin degree-13 Taylor polynomial.
  Value exp_normal(Value x) const {
    const Value shift = fconst(mt::kRoundShift);
    const Value shift_bits = iconst(static_cast<int64_t>(mt::kRoundShiftBits));
    const Value shifted = unfused_madd(x, fconst(mt::kExpNormalInvLn2), shift);
    const Value k = b.sub(shifted, shift);
    const Value r = b.sub(b.sub(x, b.mul(k, fconst(mt::kExpNormalLn2Hi))),
                          b.mul(k, fconst(mt::kExpNormalLn2Lo)));
    const Value r2 = b.mul(r, r);
    const Value r4 = b.mul(r2, r2);
    const Value r8 = b.mul(r4, r4);
    const Value p01 = b.add(fconst(1.0), r);
    const Value p23 =
        madd(fconst(mt::kExpNormalP3), r, fconst(mt::kExpNormalP2));
    const Value p45 =
        madd(fconst(mt::kExpNormalP5), r, fconst(mt::kExpNormalP4));
    const Value p67 =
        madd(fconst(mt::kExpNormalP7), r, fconst(mt::kExpNormalP6));
    const Value p89 =
        madd(fconst(mt::kExpNormalP9), r, fconst(mt::kExpNormalP8));
    const Value p1011 =
        madd(fconst(mt::kExpNormalP11), r, fconst(mt::kExpNormalP10));
    const Value p1213 =
        madd(fconst(mt::kExpNormalP13), r, fconst(mt::kExpNormalP12));
    const Value q03 = madd(r2, p23, p01);
    const Value q47 = madd(r2, p67, p45);
    const Value q811 = madd(r2, p1011, p89);
    const Value p = madd(r8, madd(r4, p1213, q811), madd(r4, q47, q03));
    const Value ki = b.sub(f_to_i(shifted), shift_bits);
    const Value scale = i_to_f(b.shl(b.add(ki, iconst(1023)), b.ci64(52)));
    return b.mul(p, scale);
  }

  // Table-assisted exp(x) for |x| <= 700 (<= 1 ULP).
  // `tab_ptr` points to mt::kExpTab (passed as an IR arg or materialized ptr).
  // When `out_s` is non-null, stores the scale factor s = 2^q * 2^(i/128) and
  // when `out_p` is non-null, stores p = exp(r) - 1 + tail (used by expm1).
  Value exp_tab_parts(Value x, Value tab_ptr, MemTag tab_tag, Value& out_s,
                      Value& out_p) const {
    const Value shift = fconst(mt::kRoundShift);
    const Value shift_bits = iconst(static_cast<int64_t>(mt::kRoundShiftBits));
    const Value z = unfused_madd(x, fconst(mt::kExpInvLn2N), shift);
    const Value kd = b.sub(z, shift);
    const Value ki = b.sub(f_to_i(z), shift_bits);
    const Value r = b.sub(b.sub(x, b.mul(kd, fconst(mt::kExpTabHi))),
                          b.mul(kd, fconst(mt::kExpTabLo)));
    const Value idx = b.band(ki, iconst(127));
    const Value off = b.shl(idx, b.ci64(4));

    Value tail, sbits;
    if (!is_vec) {
      const Value entry = b.add(tab_ptr, off);
      tail = b.load(Type::F64, entry, 0, tab_tag);
      sbits = b.load(Type::I64, entry, 8, tab_tag);
    } else {
      tail = fconst(0.0);
      sbits = iconst(0);
      for (int l = 0; l < lanes; ++l) {
        const Value off_l = b.extract(off, l);
        const Value p_l = b.add(tab_ptr, off_l);
        const Value t_l = b.load(Type::F64, p_l, 0, tab_tag);
        const Value sb_l = b.load(Type::I64, p_l, 8, tab_tag);
        if (l == 0) {
          tail = b.splat(t_l);
          sbits = b.splat(sb_l);
        } else {
          tail = b.insert(tail, t_l, l);
          sbits = b.insert(sbits, sb_l, l);
        }
      }
    }

    out_s = i_to_f(b.add(sbits, b.shl(ki, b.ci64(45))));
    const Value r2 = b.mul(r, r);
    const Value c23 = madd(r, fconst(mt::kExpC3), fconst(mt::kExpC2));
    const Value c45 = madd(r, fconst(mt::kExpC5), fconst(mt::kExpC4));
    out_p =
        b.add(b.add(b.add(tail, r), b.mul(r2, c23)), b.mul(b.mul(r2, r2), c45));
    return out_s;
  }

  Value exp_tab(Value x, Value tab_ptr, MemTag tab_tag) const {
    Value s, p;
    exp_tab_parts(x, tab_ptr, tab_tag, s, p);
    return madd(s, p, s);
  }

  Value exp_tab(Value x, MemTag tab_tag = kDefaultConstTag) const {
    return exp_tab(x, ptr(mt::kExpTab), tab_tag);
  }

  // exp(hi + lo) * 2^bias via kExpTab (used by erfc_far).
  Value exp_tab_dd(Value hi, Value lo, int bias, Value tab_ptr,
                   MemTag tab_tag) const {
    const Value shift = fconst(mt::kRoundShift);
    const Value shift_bits = iconst(static_cast<int64_t>(mt::kRoundShiftBits));
    const Value z = unfused_madd(b.add(hi, lo), fconst(mt::kExpInvLn2N), shift);
    const Value kd = b.sub(z, shift);
    const Value ki = b.sub(f_to_i(z), shift_bits);
    const Value r = b.add(b.sub(hi, b.mul(kd, fconst(mt::kExpTabHi))),
                          b.sub(lo, b.mul(kd, fconst(mt::kExpTabLo))));
    const Value idx = b.band(ki, iconst(127));
    const Value off = b.shl(idx, b.ci64(4));

    Value tail, sbits;
    if (!is_vec) {
      const Value entry = b.add(tab_ptr, off);
      tail = b.load(Type::F64, entry, 0, tab_tag);
      sbits = b.load(Type::I64, entry, 8, tab_tag);
    } else {
      tail = fconst(0.0);
      sbits = iconst(0);
      for (int l = 0; l < lanes; ++l) {
        const Value off_l = b.extract(off, l);
        const Value p_l = b.add(tab_ptr, off_l);
        const Value t_l = b.load(Type::F64, p_l, 0, tab_tag);
        const Value sb_l = b.load(Type::I64, p_l, 8, tab_tag);
        if (l == 0) {
          tail = b.splat(t_l);
          sbits = b.splat(sb_l);
        } else {
          tail = b.insert(tail, t_l, l);
          sbits = b.insert(sbits, sb_l, l);
        }
      }
    }

    const Value bias_bits = iconst(static_cast<int64_t>(bias) << 52);
    const Value s =
        i_to_f(b.add(b.add(sbits, b.shl(ki, b.ci64(45))), bias_bits));
    const Value r2 = b.mul(r, r);
    const Value c23 = madd(r, fconst(mt::kExpC3), fconst(mt::kExpC2));
    const Value c45 = madd(r, fconst(mt::kExpC5), fconst(mt::kExpC4));
    const Value p =
        b.add(b.add(b.add(tail, r), b.mul(r2, c23)), b.mul(b.mul(r2, r2), c45));
    return madd(s, p, s);
  }

  Value exp_tab_dd(Value hi, Value lo, int bias,
                   MemTag tab_tag = kDefaultConstTag) const {
    return exp_tab_dd(hi, lo, bias, ptr(mt::kExpTab), tab_tag);
  }

  // Vector lse_exp: returns 0 where d < -746, exp_tab where |d| <= 700,
  // placeholder elsewhere, and sets `special_mask` where !( |d|<=700 ) &&
  // !( d < -746 ).
  Value lse_exp(Value d, Value tab_ptr, MemTag tab_tag,
                Value& special_mask) const {
    const Value c700 = fconst(mt::kExpTabMaxAbs);
    const Value cn746 = fconst(-746.0);
    const Value zero = fconst(0.0);
    const Value in = b.cmp(Cond::Le, b.abs(d), c700);
    const Value is_zero = b.cmp(Cond::Lt, d, cn746);
    const Value all_ones =
        is_vec ? b.bitcast(b.splat(b.ci64(-1)), Type::MV) : b.ci32(1);
    special_mask = b.bxor(b.bor(in, is_zero), all_ones);
    const Value d_safe = sel(in, d, zero);
    const Value y = exp_tab(d_safe, tab_ptr, tab_tag);
    return sel(is_zero, zero, y);
  }

  // Full scalar exp(x) with cold fallback for |x| > 700 / NaN / Inf.
  Value exp_scalar(Value x, const void* cold_fn,
                   MemTag tab_tag = kDefaultConstTag) const {
    const Sig sig{Type::F64, {Type::F64}, 0};
    const Value ok = b.cmp(Cond::Le, b.abs(x), b.cf64(mt::kExpTabMaxAbs));
    const Block cold = b.block();
    const Block hot = b.block();
    const Block done = b.block({Type::F64});
    b.set_cold(cold);
    b.br_cond(ok, hot, {}, cold, {});

    b.set_block(cold);
    const Value r_cold = b.call(cold_fn, sig, {x}, /*nomem=*/true);
    b.br(done, {r_cold});

    b.set_block(hot);
    const Value r_hot = exp_tab(x, ptr(mt::kExpTab), tab_tag);
    b.br(done, {r_hot});

    b.set_block(done);
    return b.param(done, 0);
  }

  // -------------------------------------------------------------------------
  // Logarithm family
  // -------------------------------------------------------------------------

  // fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
  Value log_normal(Value x) const {
    const Value shift = fconst(mt::kRoundShift);
    const Value shift_bits = iconst(static_cast<int64_t>(mt::kRoundShiftBits));
    const Value ix = f_to_i(x);
    const Value k =
        b.sub(b.lshr(b.add(ix, iconst(static_cast<int64_t>(mt::kLogMagic))),
                     b.ci64(52)),
              iconst(1023));
    const Value m = i_to_f(b.sub(ix, b.shl(k, b.ci64(52))));
    const Value f = b.sub(m, fconst(1.0));
    const Value s = b.div(f, b.add(fconst(2.0), f));
    const Value z = b.mul(s, s);
    const Value w = b.mul(z, z);
    const Value t1 =
        b.mul(w, madd(w, madd(w, fconst(mt::kLog1pLp6), fconst(mt::kLog1pLp4)),
                      fconst(mt::kLog1pLp2)));
    const Value t2 = b.mul(
        z, madd(w,
                madd(w, madd(w, fconst(mt::kLog1pLp7), fconst(mt::kLog1pLp5)),
                     fconst(mt::kLog1pLp3)),
                fconst(mt::kLog1pLp1)));
    const Value R = b.add(t2, t1);
    const Value hfsq = b.mul(b.mul(fconst(0.5), f), f);
    const Value dk = b.sub(i_to_f(b.add(shift_bits, k)), shift);
    return b.sub(b.mul(dk, fconst(mt::kLn2Hi)),
                 b.sub(b.sub(hfsq, b.add(b.mul(s, b.add(hfsq, R)),
                                         b.mul(dk, fconst(mt::kLn2Lo)))),
                       f));
  }

  // log1p(u) for u in [0, 1] (fdlibm s_log1p.c, <= 1 ULP).
  Value log1p_unit(Value u) const {
    const Value one = fconst(1.0);
    const Value zero = fconst(0.0);
    const Value u1 = b.add(one, u);
    const Value big = b.cmp(Cond::Ge, u1, fconst(mt::kLog1pUnitSqrt2));
    const Value k = sel(big, one, zero);
    const Value c = sel(
        big, b.mul(b.sub(u, b.sub(u1, one)), fconst(mt::kLog1pUnitCorrScale)),
        zero);
    const Value f = sel(big, b.sub(b.mul(fconst(0.5), u1), one), u);
    const Value hfsq = b.mul(b.mul(fconst(0.5), f), f);
    const Value s = b.div(f, b.add(fconst(2.0), f));
    const Value z = b.mul(s, s);
    const Value w = b.mul(z, z);
    const Value t1 =
        b.mul(w, madd(w, madd(w, fconst(mt::kLog1pLp6), fconst(mt::kLog1pLp4)),
                      fconst(mt::kLog1pLp2)));
    const Value t2 = b.mul(
        z, madd(w,
                madd(w, madd(w, fconst(mt::kLog1pLp7), fconst(mt::kLog1pLp5)),
                     fconst(mt::kLog1pLp3)),
                fconst(mt::kLog1pLp1)));
    const Value R = b.add(t2, t1);
    return b.sub(
        b.mul(k, fconst(mt::kLn2Hi)),
        b.sub(b.sub(hfsq, b.add(b.mul(s, b.add(hfsq, R)),
                                b.add(b.mul(k, fconst(mt::kLn2Lo)), c))),
              f));
  }

  // Degree-13 Estrin Taylor polynomial for log1p(x), |x| < 1/16.
  Value log1p_tiny(Value x) const {
    const Value x2 = b.mul(x, x);
    const Value x4 = b.mul(x2, x2);
    const Value p23 = madd(x, fconst(mt::kLog1pT3), fconst(mt::kLog1pT2));
    const Value p45 = madd(x, fconst(mt::kLog1pT5), fconst(mt::kLog1pT4));
    const Value p67 = madd(x, fconst(mt::kLog1pT7), fconst(mt::kLog1pT6));
    const Value p89 = madd(x, fconst(mt::kLog1pT9), fconst(mt::kLog1pT8));
    const Value p1011 = madd(x, fconst(mt::kLog1pT11), fconst(mt::kLog1pT10));
    const Value p1213 = madd(x, fconst(mt::kLog1pT13), fconst(mt::kLog1pT12));
    const Value q25 = madd(x2, p45, p23);
    const Value q69 = madd(x2, p89, p67);
    const Value q1013 = madd(x2, p1213, p1011);
    const Value pt = madd(x4, madd(x4, q1013, q69), q25);
    return madd(x2, pt, x);
  }

  // Division-free scalar log1p(x) using kLogTab[128] with cold fallback.
  Value log1p_scalar(Value x, const void* cold_fn,
                     MemTag tab_tag = kDefaultConstTag) const {
    const Sig sig{Type::F64, {Type::F64}, 0};
    const double kInf = std::numeric_limits<double>::infinity();
    const Value in_dom = b.band(b.cmp(Cond::Gt, x, b.cf64(-1.0)),
                                b.cmp(Cond::Lt, x, b.cf64(kInf)));
    const Block cold = b.block();
    const Block fast = b.block();
    const Block tiny = b.block();
    const Block tab = b.block();
    const Block done = b.block({Type::F64});
    b.set_cold(cold);
    b.br_cond(in_dom, fast, {}, cold, {});

    b.set_block(cold);
    b.br(done, {b.call(cold_fn, sig, {x}, /*nomem=*/true)});

    b.set_block(fast);
    const Value is_tiny = b.cmp(Cond::Lt, b.abs(x), b.cf64(mt::kLog1pTinyMax));
    b.br_cond(is_tiny, tiny, {}, tab, {});

    b.set_block(tiny);
    b.br(done, {log1p_tiny(x)});

    b.set_block(tab);
    const Value one = b.cf64(1.0);
    const Value u = b.add(one, x);
    const Value c_gt = b.sub(one, b.sub(u, x));
    const Value c_le = b.sub(x, b.sub(u, one));
    const Value c = b.select(b.cmp(Cond::Gt, x, one), c_gt, c_le);
    const Value ix = b.bitcast(u, Type::I64);
    const Value k =
        b.sub(b.band(b.lshr(ix, b.ci64(52)), b.ci64(0x7ff)), b.ci64(1023));
    const Value mant = b.band(ix, b.ci64(0x000fffffffffffffLL));
    const Value idx = b.band(b.lshr(mant, b.ci64(45)), b.ci64(127));
    const Value one_bits = b.ci64(0x3ff0000000000000LL);
    const Value m = b.bitcast(b.bor(mant, one_bits), Type::F64);
    const Value ci_val = b.bitcast(
        b.bor(b.bor(one_bits, b.shl(idx, b.ci64(45))), b.ci64(1LL << 44)),
        Type::F64);
    const Value off = b.shl(b.add(idx, b.shl(idx, b.ci64(1))), b.ci64(3));
    const Value entry = b.add(ptr(mt::kLogTab), off);
    const Value inv_c = b.load(Type::F64, entry, 0, tab_tag);
    const Value log_hi = b.load(Type::F64, entry, 8, tab_tag);
    const Value log_lo = b.load(Type::F64, entry, 16, tab_tag);
    const Value r = b.mul(b.sub(m, ci_val), inv_c);
    const Value inv2k =
        b.bitcast(b.shl(b.sub(b.ci64(1023), k), b.ci64(52)), Type::F64);
    const Value cu = b.mul(b.mul(c, inv2k), inv_c);
    const Value r2 = b.mul(r, r);
    const Value p =
        b.mul(r2, b.add(madd(r, b.cf64(mt::kLog1pT3), b.cf64(mt::kLog1pT2)),
                        b.mul(r2, b.add(madd(r, b.cf64(mt::kLog1pT5),
                                             b.cf64(mt::kLog1pT4)),
                                        b.mul(r2, b.cf64(mt::kLog1pT6))))));
    const Value dk = b.i64_to_f64(k);
    const Value hi = b.add(b.mul(dk, b.cf64(mt::kLn2Hi)), log_hi);
    const Value lo = b.add(
        b.add(b.add(b.add(b.mul(dk, b.cf64(mt::kLn2Lo)), log_lo), cu), r), p);
    b.br(done, {b.add(hi, lo)});

    b.set_block(done);
    return b.param(done, 0);
  }

  // Division-free scalar log(x) using kLogTab[128] with cold fallback.
  Value log_scalar(Value x, const void* cold_fn,
                   MemTag tab_tag = kDefaultConstTag) const {
    const Sig sig{Type::F64, {Type::F64}, 0};
    constexpr double kMin = std::numeric_limits<double>::min();
    const double kInf = std::numeric_limits<double>::infinity();
    const Value in_dom = b.band(b.cmp(Cond::Ge, x, b.cf64(kMin)),
                                b.cmp(Cond::Lt, x, b.cf64(kInf)));
    const Block cold = b.block();
    const Block fast = b.block();
    const Block tiny = b.block();
    const Block tab = b.block();
    const Block done = b.block({Type::F64});
    b.set_cold(cold);
    b.br_cond(in_dom, fast, {}, cold, {});

    b.set_block(cold);
    b.br(done, {b.call(cold_fn, sig, {x}, /*nomem=*/true)});

    b.set_block(fast);
    const Value t = b.sub(x, b.cf64(1.0));
    const Value is_tiny = b.cmp(Cond::Lt, b.abs(t), b.cf64(mt::kLog1pTinyMax));
    b.br_cond(is_tiny, tiny, {}, tab, {});

    b.set_block(tiny);
    b.br(done, {log1p_tiny(t)});

    b.set_block(tab);
    const Value ix = b.bitcast(x, Type::I64);
    const Value k =
        b.sub(b.band(b.lshr(ix, b.ci64(52)), b.ci64(0x7ff)), b.ci64(1023));
    const Value mant = b.band(ix, b.ci64(0x000fffffffffffffLL));
    const Value idx = b.band(b.lshr(mant, b.ci64(45)), b.ci64(127));
    const Value one_bits = b.ci64(0x3ff0000000000000LL);
    const Value m = b.bitcast(b.bor(mant, one_bits), Type::F64);
    const Value ci_val = b.bitcast(
        b.bor(b.bor(one_bits, b.shl(idx, b.ci64(45))), b.ci64(1LL << 44)),
        Type::F64);
    const Value off = b.shl(b.add(idx, b.shl(idx, b.ci64(1))), b.ci64(3));
    const Value entry = b.add(ptr(mt::kLogTab), off);
    const Value inv_c = b.load(Type::F64, entry, 0, tab_tag);
    const Value log_hi = b.load(Type::F64, entry, 8, tab_tag);
    const Value log_lo = b.load(Type::F64, entry, 16, tab_tag);
    const Value r = b.mul(b.sub(m, ci_val), inv_c);
    const Value r2 = b.mul(r, r);
    const Value p =
        b.mul(r2, b.add(madd(r, b.cf64(mt::kLog1pT3), b.cf64(mt::kLog1pT2)),
                        b.mul(r2, b.add(madd(r, b.cf64(mt::kLog1pT5),
                                             b.cf64(mt::kLog1pT4)),
                                        b.mul(r2, b.cf64(mt::kLog1pT6))))));
    const Value dk = b.i64_to_f64(k);
    const Value hi = b.add(b.mul(dk, b.cf64(mt::kLn2Hi)), log_hi);
    const Value lo =
        b.add(b.add(b.add(b.mul(dk, b.cf64(mt::kLn2Lo)), log_lo), r), p);
    b.br(done, {b.add(hi, lo)});

    b.set_block(done);
    return b.param(done, 0);
  }

  // Scalar expm1(x) reusing kExpTab[128] with cold fallback.
  Value expm1_scalar(Value x, const void* cold_fn,
                     MemTag tab_tag = kDefaultConstTag) const {
    const Sig sig{Type::F64, {Type::F64}, 0};
    const Value ax = b.abs(x);
    const Value ok = b.cmp(Cond::Le, ax, b.cf64(mt::kExpTabMaxAbs));
    const Block cold = b.block();
    const Block fast = b.block();
    const Block tiny = b.block();
    const Block tab = b.block();
    const Block done = b.block({Type::F64});
    b.set_cold(cold);
    b.br_cond(ok, fast, {}, cold, {});

    b.set_block(cold);
    b.br(done, {b.call(cold_fn, sig, {x}, /*nomem=*/true)});

    b.set_block(fast);
    const Value is_tiny = b.cmp(Cond::Lt, ax, b.cf64(mt::kExpm1TinyMax));
    b.br_cond(is_tiny, tiny, {}, tab, {});

    b.set_block(tiny);
    const Value x2 = b.mul(x, x);
    const Value x4 = b.mul(x2, x2);
    const Value p23 = madd(x, b.cf64(mt::kExpC3), b.cf64(mt::kExpC2));
    const Value p45 = madd(x, b.cf64(mt::kExpC5), b.cf64(mt::kExpC4));
    const Value p67 = madd(x, b.cf64(mt::kExpm1E7), b.cf64(mt::kExpm1E6));
    const Value p89 = madd(x, b.cf64(mt::kExpm1E9), b.cf64(mt::kExpm1E8));
    const Value p1011 = madd(x, b.cf64(mt::kExpm1E11), b.cf64(mt::kExpm1E10));
    const Value q25 = madd(x2, p45, p23);
    const Value q69 = madd(x2, p89, p67);
    const Value pt = madd(x4, madd(x4, p1011, q69), q25);
    const Value r_poly = madd(x2, pt, x);
    const Value r_tiny =
        b.select(b.cmp(Cond::Lt, ax, b.cf64(mt::kExpm1ZeroMax)), x, r_poly);
    b.br(done, {r_tiny});

    b.set_block(tab);
    Value s, p;
    exp_tab_parts(x, ptr(mt::kExpTab), tab_tag, s, p);
    b.br(done, {madd(s, p, b.sub(s, b.cf64(1.0)))});

    b.set_block(done);
    return b.param(done, 0);
  }

  // -------------------------------------------------------------------------
  // Logistic / Softplus / Bernoulli GLM helpers
  // -------------------------------------------------------------------------

  // inv_logit(x) for |x| <= 700 (via exp_normal).
  Value inv_logit_lane(Value x) const {
    const Value a = b.abs(x);
    const Value zero = fconst(0.0);
    const Value one = fconst(1.0);
    const Value clamped =
        sel(b.cmp(Cond::Le, a, fconst(mt::kExpNormalMaxAbs)), b.neg(a), zero);
    const Value u = exp_normal(clamped);
    const Value num = sel(b.cmp(Cond::Ge, x, zero), one, u);
    return b.div(num, b.add(one, u));
  }

  // log1p_exp(x) for |x| <= 700 (via exp_normal + log1p_unit).
  Value log1p_exp_lane(Value x) const {
    const Value a = b.abs(x);
    const Value zero = fconst(0.0);
    const Value u = exp_normal(b.neg(a));
    const Value l = log1p_unit(u);
    return b.add(sel(b.cmp(Cond::Gt, x, zero), x, zero), l);
  }

  // Fused dual-fdiv Bernoulli-logit GLM element kernel:
  // issues log1p's f/(2+f) and d's num/(1+u) back-to-back.
  void bern_lp_d(Value y, Value u, Value sg, Value& lp, Value& dv) const {
    const Value one = fconst(1.0);
    const Value zero = fconst(0.0);
    const Value half = fconst(0.5);
    const Value two = fconst(2.0);
    const Value u1 = b.add(one, u);
    const Value neg = b.cmp(Cond::Lt, y, zero);
    const Value big = b.cmp(Cond::Ge, u1, fconst(mt::kLog1pUnitSqrt2));
    const Value f = sel(big, b.sub(b.mul(half, u1), one), u);
    const Value s = b.div(f, b.add(two, f));
    const Value q_d = b.div(sel(neg, one, u), u1);

    const Value k = sel(big, one, zero);
    const Value c = sel(
        big, b.mul(b.sub(u, b.sub(u1, one)), fconst(mt::kLog1pUnitCorrScale)),
        zero);
    const Value hfsq = b.mul(b.mul(half, f), f);
    const Value z = b.mul(s, s);
    const Value w = b.mul(z, z);
    const Value t1 =
        b.mul(w, madd(w, madd(w, fconst(mt::kLog1pLp6), fconst(mt::kLog1pLp4)),
                      fconst(mt::kLog1pLp2)));
    const Value t2 = b.mul(
        z, madd(w,
                madd(w, madd(w, fconst(mt::kLog1pLp7), fconst(mt::kLog1pLp5)),
                     fconst(mt::kLog1pLp3)),
                fconst(mt::kLog1pLp1)));
    const Value R = b.add(t2, t1);
    const Value kl_lo = b.add(b.mul(k, fconst(mt::kLn2Lo)), c);
    const Value l =
        b.sub(b.mul(k, fconst(mt::kLn2Hi)),
              b.sub(b.sub(hfsq, b.add(b.mul(s, b.add(hfsq, R)), kl_lo)), f));
    lp = sel(neg, b.sub(y, l), b.neg(l));
    dv = b.mul(sg, q_d);
  }

  // -------------------------------------------------------------------------
  // Special functions: erfc and lgamma (fdlibm rational/Stirling)
  // -------------------------------------------------------------------------

  Value erfc_near(Value x) const {
    const Value a = b.abs(x);
    const Value r0 = b.cmp(Cond::Lt, a, fconst(mt::kErfcR0Thresh));
    const Value v = sel(r0, b.mul(x, x), b.sub(a, fconst(1.0)));
    auto sel_n = [&](int k) {
      return sel(r0, fconst(mt::kErfcNearN0[k]), fconst(mt::kErfcNearN1[k]));
    };
    auto sel_d = [&](int k) {
      return sel(r0, fconst(mt::kErfcNearD0[k]), fconst(mt::kErfcNearD1[k]));
    };
    const Value p =
        madd(v,
             madd(v,
                  madd(v,
                       madd(v, madd(v, madd(v, sel_n(6), sel_n(5)), sel_n(4)),
                            sel_n(3)),
                       sel_n(2)),
                  sel_n(1)),
             sel_n(0));
    const Value q =
        madd(v,
             madd(v,
                  madd(v,
                       madd(v, madd(v, madd(v, sel_d(5), sel_d(4)), sel_d(3)),
                            sel_d(2)),
                       sel_d(1)),
                  sel_d(0)),
             fconst(1.0));
    const Value y = b.div(p, q);
    const Value xy = b.mul(x, y);
    const Value e0 =
        sel(b.cmp(Cond::Lt, x, fconst(0.25)), b.sub(fconst(1.0), b.add(x, xy)),
            b.sub(fconst(0.5), b.add(b.sub(x, fconst(0.5)), xy)));
    const Value e1 = sel(b.cmp(Cond::Gt, x, fconst(0.0)),
                         b.sub(fconst(1.0 - mt::kErfcErx), y),
                         b.add(fconst(1.0), b.add(fconst(mt::kErfcErx), y)));
    return sel(r0, e0, e1);
  }

  Value erfc_far(Value x, MemTag tab_tag = kDefaultConstTag) const {
    const Value a0 = b.abs(x);
    const Value clamp = fconst(mt::kErfcClamp);
    const Value a = sel(b.cmp(Cond::Lt, a0, clamp), a0, clamp);
    const Value r2 = b.cmp(Cond::Lt, a, fconst(mt::kErfcR2Thresh));
    const Value s = b.div(fconst(1.0), b.mul(a, a));
    auto sel_n = [&](int k) {
      return sel(r2, fconst(mt::kErfcFarN2[k]), fconst(mt::kErfcFarN3[k]));
    };
    auto sel_d = [&](int k) {
      return sel(r2, fconst(mt::kErfcFarD2[k]), fconst(mt::kErfcFarD3[k]));
    };
    const Value r = madd(
        s,
        madd(s,
             madd(s,
                  madd(s,
                       madd(s, madd(s, madd(s, sel_n(7), sel_n(6)), sel_n(5)),
                            sel_n(4)),
                       sel_n(3)),
                  sel_n(2)),
             sel_n(1)),
        sel_n(0));
    const Value q = madd(
        s,
        madd(s,
             madd(s,
                  madd(s,
                       madd(s,
                            madd(s,
                                 madd(s, madd(s, sel_d(7), sel_d(6)), sel_d(5)),
                                 sel_d(4)),
                            sel_d(3)),
                       sel_d(2)),
                  sel_d(1)),
             sel_d(0)),
        fconst(1.0));
    const Value z = i_to_f(
        b.band(f_to_i(a), iconst(static_cast<int64_t>(0xFFFFFFFF00000000ULL))));
    const Value hi = b.sub(b.neg(b.mul(z, z)), fconst(mt::kErfcHiOff));
    const Value lo = b.add(b.mul(b.sub(z, a), b.add(z, a)), b.div(r, q));
    const Value e =
        b.mul(b.div(exp_tab_dd(hi, lo, mt::kErfcExpBias, tab_tag), a),
              fconst(mt::kErfcExpUnscale));
    const Value y =
        sel(b.cmp(Cond::Gt, x, fconst(0.0)), e, b.sub(fconst(2.0), e));
    return sel(b.cmp(Cond::Eq, x, x), y, x);
  }

  Value erfc(Value x, MemTag tab_tag = kDefaultConstTag) const {
    return sel(b.cmp(Cond::Lt, b.abs(x), fconst(mt::kErfcNearMax)),
               erfc_near(x), erfc_far(x, tab_tag));
  }

  Value hi_ge(Value x, uint32_t hw) const {
    return b.cmp(Cond::Ge, x, fconst(bits_double(uint64_t{hw} << 32)));
  }
  Value hi_le(Value x, uint32_t hw) const {
    return b.cmp(Cond::Lt, x, fconst(bits_double(uint64_t{hw + 1} << 32)));
  }

  // lgamma(x) for [min_norm, 2) using plain ops (matches C++ bit-for-bit).
  Value lgamma_small(Value x) const {
    const Value lo = hi_le(x, mt::kLgammaLoMaxHi);
    const Value i0 =
        sel(lo, hi_ge(x, mt::kLgammaLoI0Hi), hi_ge(x, mt::kLgammaHiI0Hi));
    const Value not_i0 = is_vec ? b.bxor(i0, b.bitcast(iconst(-1), Type::MV))
                                : b.bxor(i0, b.ci32(1));
    const Value i1_raw =
        sel(lo, hi_ge(x, mt::kLgammaLoI1Hi), hi_ge(x, mt::kLgammaHiI1Hi));
    const Value i1 = b.band(not_i0, i1_raw);
    const Value y_lo = sel(i0, b.sub(fconst(1.0), x),
                           sel(i1, b.sub(x, fconst(mt::kLgammaTC - 1.0)), x));
    const Value y_hi =
        sel(i0, b.sub(fconst(2.0), x),
            sel(i1, b.sub(x, fconst(mt::kLgammaTC)), b.sub(x, fconst(1.0))));
    const Value y = sel(lo, y_lo, y_hi);
    const Value x_safe = sel(lo, x, fconst(1.0));
    const Value r0 = sel(lo, b.neg(log_normal(x_safe)), fconst(0.0));
    const Value z = b.mul(y, y);
    const Value pa1 = b.add(
        fconst(mt::kLgammaA[0]),
        b.mul(
            z,
            b.add(
                fconst(mt::kLgammaA[2]),
                b.mul(
                    z,
                    b.add(
                        fconst(mt::kLgammaA[4]),
                        b.mul(
                            z,
                            b.add(
                                fconst(mt::kLgammaA[6]),
                                b.mul(
                                    z,
                                    b.add(fconst(mt::kLgammaA[8]),
                                          b.mul(z,
                                                fconst(
                                                    mt::kLgammaA[10])))))))))));
    const Value pa2 = b.mul(
        z,
        b.add(
            fconst(mt::kLgammaA[1]),
            b.mul(
                z,
                b.add(
                    fconst(mt::kLgammaA[3]),
                    b.mul(
                        z,
                        b.add(
                            fconst(mt::kLgammaA[5]),
                            b.mul(
                                z,
                                b.add(
                                    fconst(mt::kLgammaA[7]),
                                    b.mul(
                                        z,
                                        b.add(fconst(mt::kLgammaA[9]),
                                              b.mul(z,
                                                    fconst(mt::kLgammaA
                                                               [11]))))))))))));
    const Value ra = b.sub(b.add(b.mul(y, pa1), pa2), b.mul(fconst(0.5), y));
    const Value w = b.mul(z, y);
    const Value pt1 = b.add(
        fconst(mt::kLgammaT[0]),
        b.mul(
            w,
            b.add(
                fconst(mt::kLgammaT[3]),
                b.mul(
                    w,
                    b.add(fconst(mt::kLgammaT[6]),
                          b.mul(w,
                                b.add(fconst(mt::kLgammaT[9]),
                                      b.mul(w, fconst(mt::kLgammaT[12])))))))));
    const Value pt2 = b.add(
        fconst(mt::kLgammaT[1]),
        b.mul(
            w,
            b.add(
                fconst(mt::kLgammaT[4]),
                b.mul(
                    w,
                    b.add(fconst(mt::kLgammaT[7]),
                          b.mul(w,
                                b.add(fconst(mt::kLgammaT[10]),
                                      b.mul(w, fconst(mt::kLgammaT[13])))))))));
    const Value pt3 = b.add(
        fconst(mt::kLgammaT[2]),
        b.mul(
            w,
            b.add(
                fconst(mt::kLgammaT[5]),
                b.mul(
                    w,
                    b.add(fconst(mt::kLgammaT[8]),
                          b.mul(w,
                                b.add(fconst(mt::kLgammaT[11]),
                                      b.mul(w, fconst(mt::kLgammaT[14])))))))));
    const Value rt =
        b.add(fconst(mt::kLgammaTF),
              b.sub(b.mul(z, pt1), b.sub(fconst(mt::kLgammaTT),
                                         b.mul(w, b.add(pt2, b.mul(y, pt3))))));
    const Value pu = b.mul(
        y,
        b.add(
            fconst(mt::kLgammaU[0]),
            b.mul(
                y,
                b.add(
                    fconst(mt::kLgammaU[1]),
                    b.mul(
                        y,
                        b.add(
                            fconst(mt::kLgammaU[2]),
                            b.mul(
                                y,
                                b.add(fconst(mt::kLgammaU[3]),
                                      b.mul(y,
                                            b.add(fconst(mt::kLgammaU[4]),
                                                  b.mul(y,
                                                        fconst(
                                                            mt::kLgammaU
                                                                [5]))))))))))));
    const Value pv = b.add(
        fconst(1.0),
        b.mul(
            y,
            b.add(
                fconst(mt::kLgammaV[0]),
                b.mul(
                    y,
                    b.add(
                        fconst(mt::kLgammaV[1]),
                        b.mul(
                            y,
                            b.add(
                                fconst(mt::kLgammaV[2]),
                                b.mul(
                                    y,
                                    b.add(
                                        fconst(mt::kLgammaV[3]),
                                        b.mul(y,
                                              fconst(mt::kLgammaV[4])))))))))));
    const Value ru = b.add(b.mul(fconst(-0.5), y), b.div(pu, pv));
    return b.add(r0, sel(i0, ra, sel(i1, rt, ru)));
  }

  // lgamma(x) for [2, 8).
  Value lgamma_mid(Value x) const {
    const Value shift = fconst(mt::kRoundShift);
    const Value t = b.sub(b.add(x, shift), shift);
    const Value k = sel(b.cmp(Cond::Gt, t, x), b.sub(t, fconst(1.0)), t);
    const Value y = b.sub(x, k);
    const Value p = b.mul(
        y,
        b.add(
            fconst(mt::kLgammaS[0]),
            b.mul(
                y,
                b.add(
                    fconst(mt::kLgammaS[1]),
                    b.mul(
                        y,
                        b.add(
                            fconst(mt::kLgammaS[2]),
                            b.mul(
                                y,
                                b.add(
                                    fconst(mt::kLgammaS[3]),
                                    b.mul(
                                        y,
                                        b.add(
                                            fconst(mt::kLgammaS[4]),
                                            b.mul(
                                                y,
                                                b.add(
                                                    fconst(mt::kLgammaS[5]),
                                                    b.mul(
                                                        y,
                                                        fconst(
                                                            mt::kLgammaS
                                                                [6]))))))))))))));
    const Value q = b.add(
        fconst(1.0),
        b.mul(
            y,
            b.add(
                fconst(mt::kLgammaR[0]),
                b.mul(
                    y,
                    b.add(
                        fconst(mt::kLgammaR[1]),
                        b.mul(
                            y,
                            b.add(
                                fconst(mt::kLgammaR[2]),
                                b.mul(
                                    y,
                                    b.add(
                                        fconst(mt::kLgammaR[3]),
                                        b.mul(
                                            y,
                                            b.add(
                                                fconst(mt::kLgammaR[4]),
                                                b.mul(
                                                    y,
                                                    fconst(mt::kLgammaR
                                                               [5])))))))))))));
    const Value r = b.add(b.mul(fconst(0.5), y), b.div(p, q));
    Value z = sel(b.cmp(Cond::Ge, k, fconst(7.0)), b.add(y, fconst(6.0)),
                  fconst(1.0));
    z = b.mul(z, sel(b.cmp(Cond::Ge, k, fconst(6.0)), b.add(y, fconst(5.0)),
                     fconst(1.0)));
    z = b.mul(z, sel(b.cmp(Cond::Ge, k, fconst(5.0)), b.add(y, fconst(4.0)),
                     fconst(1.0)));
    z = b.mul(z, sel(b.cmp(Cond::Ge, k, fconst(4.0)), b.add(y, fconst(3.0)),
                     fconst(1.0)));
    z = b.mul(z, sel(b.cmp(Cond::Ge, k, fconst(3.0)), b.add(y, fconst(2.0)),
                     fconst(1.0)));
    return b.add(r, log_normal(z));
  }

  // lgamma(x) for [8, 2^58).
  Value lgamma_big(Value x) const {
    const Value t = log_normal(x);
    const Value z = b.div(fconst(1.0), x);
    const Value y = b.mul(z, z);
    const Value w = b.add(
        fconst(mt::kLgammaW[0]),
        b.mul(
            z,
            b.add(
                fconst(mt::kLgammaW[1]),
                b.mul(
                    y,
                    b.add(
                        fconst(mt::kLgammaW[2]),
                        b.mul(
                            y,
                            b.add(
                                fconst(mt::kLgammaW[3]),
                                b.mul(
                                    y,
                                    b.add(
                                        fconst(mt::kLgammaW[4]),
                                        b.mul(
                                            y,
                                            b.add(
                                                fconst(mt::kLgammaW[5]),
                                                b.mul(
                                                    y,
                                                    fconst(mt::kLgammaW
                                                               [6])))))))))))));
    return b.add(b.mul(b.sub(x, fconst(0.5)), b.sub(t, fconst(1.0))), w);
  }

  // Short log-sum-exp reduction over `vals` (all finite, non-empty).
  // Sets `special_mask` (if non-null) where any exp(x - m) leaves [-746, 700].
  Value reduce_lse(const std::vector<Value>& vals, Value tab_ptr,
                   MemTag tab_tag, Value* out_special_mask = nullptr) const {
    Value mx = vals[0];
    for (size_t i = 1; i < vals.size(); ++i) {
      mx = sel(b.cmp(Cond::Gt, vals[i], mx), vals[i], mx);
    }
    Value sum = fconst(0.0);
    Value any_sp = is_vec ? b.bitcast(b.splat(b.ci64(0)), Type::MV) : b.ci32(0);
    for (size_t i = 0; i < vals.size(); ++i) {
      Value sp;
      const Value e = lse_exp(b.sub(vals[i], mx), tab_ptr, tab_tag, sp);
      sum = b.add(sum, e);
      any_sp = b.bor(any_sp, sp);
    }
    if (out_special_mask) *out_special_mask = any_sp;
    return b.add(mx, log_normal(sel(b.cmp(Cond::Gt, sum, fconst(1.0)), sum,
                                    fconst(1.0))));
  }
};

}  // namespace math
}  // namespace veclift

#endif
