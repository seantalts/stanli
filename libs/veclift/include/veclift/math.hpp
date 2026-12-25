// Optional Layer 2: canonical polymorphic F64 and F64V transcendental math
// emitters over veclift::Builder, sharing ONE constexpr table/constant header
// (veclift/math_tables.hpp).
//
// Zero external dependencies beyond <cstdint> and veclift Layer 1/math_tables.
// Every emitter preserves exact IEEE-754 operation order (including unfused
// rounding steps at kRoundShift ties) and respects the caller's `use_fma` flag
// so interpreter, AOT lane helpers, scalar JIT, and SIMD kernels stay
// bit-for-bit aligned when configured with the same FMA policy.
//
// The log/log1p, erfc, and lgamma emitters and coefficients (e_log.c,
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
#ifndef VECLIFT_MATH_HPP
#define VECLIFT_MATH_HPP

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "veclift/ir.hpp"
#include "veclift/math_formulas.hpp"
#include "veclift/math_tables.hpp"

namespace veclift {
namespace math {

namespace mt = ::veclift::math_tables;
namespace mf = ::veclift::math_formulas;

inline double bits_double(uint64_t u) noexcept { return mf::bits_double(u); }

inline constexpr MemTag kDefaultConstTag{0, /*readonly=*/true,
                                         /*movable=*/false};

// Polymorphic emitter for Type::F64 (`is_vec == false`) and Type::F64V
// (`is_vec == true`, vector width `lanes`). Delegates every transcendental
// formula to veclift::math_formulas so IR emission and C++ lanes share a
// single source of truth.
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

  struct Ops {
    using F = Value;
    using I = Value;
    using M = Value;
    static constexpr bool kScalarShortCircuit = false;
    const MathEmitter& me;
    Value exp_tab_ptr{};
    MemTag tab_tag{kDefaultConstTag};

    Value f(double v) const { return me.fconst(v); }
    Value i(int64_t v) const { return me.iconst(v); }
    bool has_fma() const noexcept { return me.use_fma; }
    Value add(Value a, Value c) const { return me.b.add(a, c); }
    Value sub(Value a, Value c) const { return me.b.sub(a, c); }
    Value mul(Value a, Value c) const { return me.b.mul(a, c); }
    Value div(Value a, Value c) const { return me.b.div(a, c); }
    Value neg(Value a) const { return me.b.neg(a); }
    Value abs(Value a) const { return me.b.abs(a); }
    Value madd(Value a, Value c, Value d) const { return me.madd(a, c, d); }
    Value unfused_madd(Value a, Value c, Value d) const {
      return me.unfused_madd(a, c, d);
    }
    Value add_i(Value a, Value c) const { return me.b.add(a, c); }
    Value sub_i(Value a, Value c) const { return me.b.sub(a, c); }
    Value band(Value a, Value c) const { return me.b.band(a, c); }
    Value bor(Value a, Value c) const { return me.b.bor(a, c); }
    Value shl(Value a, int s) const { return me.b.shl(a, me.b.ci64(s)); }
    Value lshr(Value a, int s) const { return me.b.lshr(a, me.b.ci64(s)); }
    Value band_m(Value a, Value c) const { return me.b.band(a, c); }
    Value bor_m(Value a, Value c) const { return me.b.bor(a, c); }
    Value lnot(Value m) const {
      return me.is_vec ? me.b.bxor(m, me.b.bitcast(me.iconst(-1), Type::MV))
                       : me.b.bxor(m, me.b.ci32(1));
    }
    Value cmp_lt(Value a, Value c) const { return me.b.cmp(Cond::Lt, a, c); }
    Value cmp_le(Value a, Value c) const { return me.b.cmp(Cond::Le, a, c); }
    Value cmp_gt(Value a, Value c) const { return me.b.cmp(Cond::Gt, a, c); }
    Value cmp_ge(Value a, Value c) const { return me.b.cmp(Cond::Ge, a, c); }
    Value cmp_eq(Value a, Value c) const { return me.b.cmp(Cond::Eq, a, c); }
    Value sel(Value cond, Value t, Value f) const { return me.sel(cond, t, f); }
    Value sel_m(Value cond, Value t, Value f) const {
      return me.sel(cond, t, f);
    }
    Value f_to_i(Value v) const { return me.f_to_i(v); }
    Value i_to_f(Value v) const { return me.i_to_f(v); }
    Value i64_to_f64(Value v) const {
      if (!me.is_vec) return me.b.i64_to_f64(v);
      Value out = me.fconst(0.0);
      for (int l = 0; l < me.lanes; ++l) {
        const Value lane = me.b.i64_to_f64(me.b.extract(v, l));
        out = (l == 0) ? me.b.splat(lane) : me.b.insert(out, lane, l);
      }
      return out;
    }

    void exp_tab_lookup(Value idx, Value& tail, Value& sbits) const {
      const Value off = me.b.shl(idx, me.b.ci64(4));
      const Value tptr =
          exp_tab_ptr.valid() ? exp_tab_ptr : me.ptr(mt::kExpTab);
      if (!me.is_vec) {
        const Value entry = me.b.add(tptr, off);
        tail = me.b.load(Type::F64, entry, 0, tab_tag);
        sbits = me.b.load(Type::I64, entry, 8, tab_tag);
      } else {
        tail = me.fconst(0.0);
        sbits = me.iconst(0);
        for (int l = 0; l < me.lanes; ++l) {
          const Value off_l = me.b.extract(off, l);
          const Value p_l = me.b.add(tptr, off_l);
          const Value t_l = me.b.load(Type::F64, p_l, 0, tab_tag);
          const Value sb_l = me.b.load(Type::I64, p_l, 8, tab_tag);
          if (l == 0) {
            tail = me.b.splat(t_l);
            sbits = me.b.splat(sb_l);
          } else {
            tail = me.b.insert(tail, t_l, l);
            sbits = me.b.insert(sbits, sb_l, l);
          }
        }
      }
    }

    void log_tab_lookup(Value idx, Value& inv_c, Value& log_hi,
                        Value& log_lo) const {
      const Value off =
          me.b.shl(me.b.add(idx, me.b.shl(idx, me.b.ci64(1))), me.b.ci64(3));
      const Value tptr = me.ptr(mt::kLogTab);
      if (!me.is_vec) {
        const Value entry = me.b.add(tptr, off);
        inv_c = me.b.load(Type::F64, entry, 0, tab_tag);
        log_hi = me.b.load(Type::F64, entry, 8, tab_tag);
        log_lo = me.b.load(Type::F64, entry, 16, tab_tag);
      } else {
        inv_c = me.fconst(0.0);
        log_hi = me.fconst(0.0);
        log_lo = me.fconst(0.0);
        for (int l = 0; l < me.lanes; ++l) {
          const Value entry = me.b.add(tptr, me.b.extract(off, l));
          const Value ic_l = me.b.load(Type::F64, entry, 0, tab_tag);
          const Value lh_l = me.b.load(Type::F64, entry, 8, tab_tag);
          const Value ll_l = me.b.load(Type::F64, entry, 16, tab_tag);
          if (l == 0) {
            inv_c = me.b.splat(ic_l);
            log_hi = me.b.splat(lh_l);
            log_lo = me.b.splat(ll_l);
          } else {
            inv_c = me.b.insert(inv_c, ic_l, l);
            log_hi = me.b.insert(log_hi, lh_l, l);
            log_lo = me.b.insert(log_lo, ll_l, l);
          }
        }
      }
    }
  };

  Ops make_ops(Value tab_ptr = Value{},
               MemTag tab_tag = kDefaultConstTag) const noexcept {
    return Ops{*this, tab_ptr, tab_tag};
  }

  // -------------------------------------------------------------------------
  // Exponential family
  // -------------------------------------------------------------------------

  // Pure-ALU exp(x) for |x| <= 700 using Estrin degree-13 Taylor polynomial.
  Value exp_normal(Value x) const {
    const Ops o = make_ops();
    return mf::exp_normal(o, x);
  }

  // Table-assisted exp(hi + lo) * 2^bias via kExpTab. When `lo` is invalid,
  // emits single-input range reduction; when `bias == 0`, skips exponent bias.
  void exp_tab_core(Value hi, Value lo, int bias, Value tab_ptr, MemTag tab_tag,
                    Value& out_s, Value& out_p) const {
    const Ops o = make_ops(tab_ptr, tab_tag);
    if (lo.valid()) {
      mf::exp_tab_parts_dd<true>(o, hi, lo, bias, out_s, out_p);
    } else if (bias == 0) {
      mf::exp_tab_parts(o, hi, out_s, out_p);
    } else {
      mf::exp_tab_parts_dd<false>(o, hi, fconst(0.0), bias, out_s, out_p);
    }
  }

  // Table-assisted exp(x) for |x| <= 700 (<= 1 ULP).
  Value exp_tab_parts(Value x, Value tab_ptr, MemTag tab_tag, Value& out_s,
                      Value& out_p) const {
    const Ops o = make_ops(tab_ptr, tab_tag);
    mf::exp_tab_parts(o, x, out_s, out_p);
    return out_s;
  }

  Value exp_tab(Value x, Value tab_ptr, MemTag tab_tag) const {
    const Ops o = make_ops(tab_ptr, tab_tag);
    return mf::exp_tab(o, x);
  }

  Value exp_tab(Value x, MemTag tab_tag = kDefaultConstTag) const {
    return exp_tab(x, ptr(mt::kExpTab), tab_tag);
  }

  // exp(hi + lo) * 2^bias via kExpTab (used by erfc_far).
  Value exp_tab_dd(Value hi, Value lo, int bias, Value tab_ptr,
                   MemTag tab_tag) const {
    const Ops o = make_ops(tab_ptr, tab_tag);
    return mf::exp_tab_dd<true>(o, hi, lo, bias);
  }

  Value exp_tab_dd(Value hi, Value lo, int bias,
                   MemTag tab_tag = kDefaultConstTag) const {
    return exp_tab_dd(hi, lo, bias, ptr(mt::kExpTab), tab_tag);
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

  // Shared fdlibm s_log1p.c minimax polynomial body.
  Value log1p_fdlibm_poly(Value f, Value s, Value k, Value kl_lo) const {
    const Ops o = make_ops();
    return mf::log1p_fdlibm_poly_core<false>(o, f, s, k, kl_lo);
  }

  // fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
  Value log_normal(Value x) const {
    const Ops o = make_ops();
    return mf::log_normal(o, x);
  }

  // log1p(u) for u in [0, 1] (fdlibm s_log1p.c, <= 1 ULP).
  Value log1p_unit(Value u) const {
    const Ops o = make_ops();
    return mf::log1p_unit(o, u);
  }

  // Degree-13 Estrin Taylor polynomial for log1p(x), |x| < 1/16.
  Value log1p_tiny(Value x) const {
    const Ops o = make_ops();
    return mf::log1p_tiny(o, x);
  }

  // Shared kLogTab[128] scalar log(u) evaluation with optional rounding tail c.
  Value log_tab_eval(Value u, Value c_opt, MemTag tab_tag) const {
    const Ops o = make_ops(Value{}, tab_tag);
    if (c_opt.valid()) {
      return mf::log_tab_core<true>(o, u, c_opt);
    }
    return mf::log_tab_core<false>(o, u, fconst(0.0));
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
    b.br(done, {log_tab_eval(u, c, tab_tag)});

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
    b.br(done, {log_tab_eval(x, Value{}, tab_tag)});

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
    const Ops o_tiny = make_ops();
    b.br(done, {mf::expm1_tiny(o_tiny, x)});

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
    const Ops o = make_ops();
    return mf::inv_logit_lane(o, x);
  }

  // log1p_exp(x) for |x| <= 700 (via exp_normal + log1p_unit).
  Value log1p_exp_lane(Value x) const {
    const Ops o = make_ops();
    return mf::log1p_exp_lane(o, x);
  }

  // -------------------------------------------------------------------------
  // Special functions: erfc and lgamma (fdlibm rational/Stirling)
  // -------------------------------------------------------------------------

  Value erfc_near(Value x) const {
    const Ops o = make_ops();
    return mf::erfc_near(o, x);
  }

  Value erfc_far(Value x, MemTag tab_tag = kDefaultConstTag) const {
    const Ops o = make_ops(Value{}, tab_tag);
    return mf::erfc_far(o, x);
  }

  Value erfc(Value x, MemTag tab_tag = kDefaultConstTag) const {
    const Ops o = make_ops(Value{}, tab_tag);
    return mf::erfc(o, x);
  }

  // lgamma(x) for [min_norm, 2) using plain ops (matches C++ bit-for-bit).
  Value lgamma_small(Value x) const {
    const Ops o = make_ops();
    return mf::lgamma_small(o, x);
  }

  // lgamma(x) for [2, 8).
  Value lgamma_mid(Value x) const {
    const Ops o = make_ops();
    return mf::lgamma_mid(o, x);
  }

  // lgamma(x) for [8, 2^58).
  Value lgamma_big(Value x) const {
    const Ops o = make_ops();
    return mf::lgamma_big(o, x);
  }

  // lgamma(x) for [min_norm, 2^58), skipping empty regions on vector paths.
  Value lgamma_pos(Value x) const {
    if (!is_vec) {
      const Block sm = b.block(), mb = b.block(), md = b.block(),
                  bg = b.block(), done = b.block({Type::F64});
      b.br_cond(b.cmp(Cond::Lt, x, b.cf64(2.0)), sm, {}, mb, {});
      b.set_block(sm);
      b.br(done, {lgamma_small(x)});
      b.set_block(mb);
      b.br_cond(b.cmp(Cond::Lt, x, b.cf64(8.0)), md, {}, bg, {});
      b.set_block(md);
      b.br(done, {lgamma_mid(x)});
      b.set_block(bg);
      b.br(done, {lgamma_big(x)});
      b.set_block(done);
      return b.param(done, 0);
    }
    const Value is_small = b.cmp(Cond::Lt, x, fconst(2.0));
    const Value is_mid = b.band(b.cmp(Cond::Ge, x, fconst(2.0)),
                                b.cmp(Cond::Lt, x, fconst(8.0)));
    const Value is_big = b.cmp(Cond::Ge, x, fconst(8.0));
    const Block do_s = b.block(), after_s = b.block({Type::F64V});
    const Block do_m = b.block(), after_m = b.block({Type::F64V});
    const Block do_b = b.block(), after_b = b.block({Type::F64V});
    b.br_cond(b.any(is_small), do_s, {}, after_s, {fconst(0.0)});
    b.set_block(do_s);
    b.br(after_s, {lgamma_small(b.vselect(is_small, x, fconst(1.5)))});
    b.set_block(after_s);
    const Value y0 = b.param(after_s, 0);
    b.br_cond(b.any(is_mid), do_m, {}, after_m, {y0});
    b.set_block(do_m);
    const Value ym = lgamma_mid(b.vselect(is_mid, x, fconst(4.5)));
    b.br(after_m, {b.vselect(is_mid, ym, y0)});
    b.set_block(after_m);
    const Value y1 = b.param(after_m, 0);
    b.br_cond(b.any(is_big), do_b, {}, after_b, {y1});
    b.set_block(do_b);
    const Value yb = lgamma_big(b.vselect(is_big, x, fconst(16.0)));
    b.br(after_b, {b.vselect(is_big, yb, y1)});
    b.set_block(after_b);
    return b.param(after_b, 0);
  }

  // Extended-precision log(x) (~85+ bits) using kLogTab[128] for pow_fast.
  mf::Dd<Ops> log_dd_pow(Value x, MemTag tab_tag = kDefaultConstTag) const {
    Ops o = make_ops(Value{}, tab_tag);
    return mf::log_dd_pow(o, x);
  }

  // pow(x, y) via exp_tab_dd(y * log_dd_pow(x)); sets out_ok for fast lanes.
  Value pow_fast(Value x, Value y, Value& out_ok,
                 MemTag tab_tag = kDefaultConstTag) const {
    const Ops o = make_ops(Value{}, tab_tag);
    return mf::pow_fast(o, x, y, out_ok);
  }

  // digamma(x) for positive finite x in (0, 2).
  Value digamma_small(Value x) const {
    const Ops o = make_ops();
    return mf::digamma_small(o, x);
  }

  // digamma(x) for positive finite x >= 2.
  Value digamma_big(Value x) const {
    const Ops o = make_ops();
    return mf::digamma_big(o, x);
  }

  // Branch-free digamma(x) for positive finite x.
  Value digamma_pos(Value x) const {
    const Ops o = make_ops();
    return mf::digamma_pos(o, x);
  }
};

}  // namespace math
}  // namespace veclift

#endif
