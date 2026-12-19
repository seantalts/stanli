// Process-once veclift-JIT Tier 1 micro-kernels (see jit_tier1.hpp).
//
// Always compiled into libstanli / stanli_ir (and CRAN R package), even when
// STANLI_ENABLE_JIT=OFF or building for Emscripten/WASM. On non-JIT and WASM
// targets this file compiles cleanly to nothing.
//
// Zero Stan Math / Eigen / Boost headers, zero stdio, zero thread_local.
#include <stanli/jit_tier1.hpp>

#if STANLI_JIT_TIER1_DECL && defined(STANLI_HAS_JIT)
#define STANLI_JIT_TIER1_IMPL 1
#else
#define STANLI_JIT_TIER1_IMPL 0
#endif

#if STANLI_JIT_TIER1_IMPL

#include <stanli/block_math_prim.hpp>
#include <stanli/block_math_special.hpp>

#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/ir.hpp>
#include <veclift/target.hpp>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace stanli {
namespace jit_tier1 {

namespace detail {
#if STANLI_JIT_TIER1_DISPATCH
std::atomic<uintptr_t> g_dispatch_ptr{kDispatchUninit};
std::atomic<uint64_t> g_dispatch_epoch{0};
const std::atomic<uint64_t>* const g_live_epoch_ptr = &veclift::detail::g_epoch;
#endif
}  // namespace detail

namespace {

namespace mj = veclift;
using mj::Block;
using mj::Builder;
using mj::Cond;
using mj::MemTag;
using mj::Sig;
using mj::Target;
using mj::Type;
using mj::Value;

namespace bm = stanli::block_math;

// Alias tags: use default may-alias tags for caller buffers so exact in-place
// aliasing (in == out, dst == src, a == b in dot_self) is strictly UB-free.
constexpr MemTag kConstTag{1, /*readonly=*/true, /*movable=*/false};
constexpr MemTag kInTag{0, /*readonly=*/false, /*movable=*/false};
constexpr MemTag kOutTag{0, /*readonly=*/false, /*movable=*/false};

#if defined(__FMA__)
constexpr bool kAotHasFma = true;
#elif defined(__aarch64__) || defined(_M_ARM64)
constexpr bool kAotHasFma = true;
#else
constexpr bool kAotHasFma = false;
#endif

// Cold scalar libm wrappers (avoids taking address of overloaded std:: funcs).
double cold_exp(double x) noexcept { return std::exp(x); }
double cold_log(double x) noexcept { return std::log(x); }
double cold_log1p(double x) noexcept { return std::log1p(x); }
double cold_erfc(double x) noexcept { return std::erfc(x); }
double cold_lgamma(double x) noexcept { return std::lgamma(x); }

double cold_inv_logit_fallback(double x) noexcept {
  if (x != x) return x;
  if (x < 0.0) {
    const double e = std::exp(x);
    return e / (1.0 + e);
  }
  return 1.0 / (1.0 + std::exp(-x));
}

double cold_log1p_exp_fallback(double x) noexcept {
  if (x != x) return x;
  if (x > 0.0) return x + std::log1p(std::exp(-x));
  return std::log1p(std::exp(x));
}

// Trampoline for caller-supplied scalar fallback function pointers (veclift
// IR takes compile-time-constant call targets).
double call_fallback_unary(int64_t fp, double x) noexcept {
  using Fn = double (*)(double);
  const auto fn = reinterpret_cast<Fn>(static_cast<uintptr_t>(fp));
  return fn(x);
}

bool env_disabled() noexcept {
  // Decoupled from STANLI_DISABLE_JIT so check_jit_bits.py compares the
  // interpreter and per-model JIT over the exact same Tier 1 kernels.
  const char* v = std::getenv("STANLI_DISABLE_JIT_TIER1");
  if (!v || !*v) v = std::getenv("STANLI_NO_JIT_TIER1");
  if (!v || !*v) return false;
  char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(v[0])));
  if (c0 == '1' || c0 == 't' || c0 == 'y') return true;
  if (c0 == 'o') {
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(v[1])));
    return c1 == 'n';
  }
  return false;
}

// Vector arithmetic helpers over veclift::Builder.
struct VecKit {
  Builder& b;
  const Target& t;
  bool use_fma;
  int W;

  VecKit(Builder& builder, const Target& target, bool fma)
      : b(builder),
        t(target),
        use_fma(fma && target.has_fma),
        W(target.lanes) {}

  Value cf(double v) { return b.cf64(v); }
  Value vf(double v) { return b.splat(b.cf64(v)); }
  Value vi(int64_t v) { return b.splat(b.ci64(v)); }
  Value ci(int64_t v) { return b.ci64(v); }
  Value ci32(int32_t v) { return b.ci32(v); }
  Value ptr(const void* p) {
    return b.ci64(static_cast<int64_t>(reinterpret_cast<uintptr_t>(p)));
  }

  Value madd(Value a, Value c, Value d) {
    return use_fma ? b.fma(a, c, d) : b.add(b.mul(a, c), d);
  }

  // Exact IEEE mul+add even when use_fma is true (e.g. kRoundShift ties).
  Value unfused_madd(Value a, Value c, Value d) {
    return b.add(b.mul(a, c), d);
  }

  // Vector bitcast helpers matching block_math_prim.hpp.
  Value f64v_to_i64v(Value v) { return b.bitcast(v, Type::I64V); }
  Value i64v_to_f64v(Value v) { return b.bitcast(v, Type::F64V); }
  Value f64v_to_i64(Value v) { return b.bitcast(v, Type::I64); }
  Value i64_to_f64(Value v) { return b.bitcast(v, Type::F64); }

  // Emit exp_normal(x) on F64V, using constants from block_math_prim.hpp.
  Value exp_normal_v(Value x) {
    const Value shift = vf(bm::kRoundShift);
    const Value shift_bits =
        vi(static_cast<int64_t>(bm::double_bits(bm::kRoundShift)));
    // Keep x * kInvLn2 + kRoundShift unfused so rounding matches std::rint.
    const Value shifted = unfused_madd(x, vf(bm::kExpNormalInvLn2), shift);
    const Value k = b.sub(shifted, shift);
    const Value r = b.sub(b.sub(x, b.mul(k, vf(bm::kExpNormalLn2Hi))),
                          b.mul(k, vf(bm::kExpNormalLn2Lo)));
    const Value r2 = b.mul(r, r);
    const Value r4 = b.mul(r2, r2);
    const Value r8 = b.mul(r4, r4);
    const Value p01 = b.add(vf(1.0), r);
    const Value p23 = madd(vf(bm::kExpNormalP3), r, vf(bm::kExpNormalP2));
    const Value p45 = madd(vf(bm::kExpNormalP5), r, vf(bm::kExpNormalP4));
    const Value p67 = madd(vf(bm::kExpNormalP7), r, vf(bm::kExpNormalP6));
    const Value p89 = madd(vf(bm::kExpNormalP9), r, vf(bm::kExpNormalP8));
    const Value p1011 = madd(vf(bm::kExpNormalP11), r, vf(bm::kExpNormalP10));
    const Value p1213 = madd(vf(bm::kExpNormalP13), r, vf(bm::kExpNormalP12));
    const Value q03 = madd(r2, p23, p01);
    const Value q47 = madd(r2, p67, p45);
    const Value q811 = madd(r2, p1011, p89);
    const Value p = madd(r8, madd(r4, p1213, q811), madd(r4, q47, q03));
    const Value ki = b.sub(f64v_to_i64v(shifted), shift_bits);
    const Value scale = i64v_to_f64v(b.shl(b.add(ki, vi(1023)), ci(52)));
    return b.mul(p, scale);
  }

  // Emit log_normal(x) on F64V, using constants from block_math_prim.hpp.
  // Plain ops match block_math::log_normal bit-for-bit.
  Value log_normal_v(Value x) {
    const Value shift = vf(bm::kRoundShift);
    const Value shift_bits =
        vi(static_cast<int64_t>(bm::double_bits(bm::kRoundShift)));
    const Value ix = f64v_to_i64v(x);
    const Value k = b.sub(
        b.lshr(b.add(ix, vi(static_cast<int64_t>(bm::kLogMagic))), ci(52)),
        vi(1023));
    const Value m = i64v_to_f64v(b.sub(ix, b.shl(k, ci(52))));
    const Value f = b.sub(m, vf(1.0));
    const Value s = b.div(f, b.add(vf(2.0), f));
    const Value z = b.mul(s, s);
    const Value w = b.mul(z, z);
    const Value t1 = b.mul(
        w,
        b.add(vf(bm::kLog1pLp2),
              b.mul(w, b.add(vf(bm::kLog1pLp4), b.mul(w, vf(bm::kLog1pLp6))))));
    const Value t2 = b.mul(
        z,
        b.add(vf(bm::kLog1pLp1),
              b.mul(w, b.add(vf(bm::kLog1pLp3),
                             b.mul(w, b.add(vf(bm::kLog1pLp5),
                                            b.mul(w, vf(bm::kLog1pLp7))))))));
    const Value R = b.add(t2, t1);
    const Value hfsq = b.mul(b.mul(vf(0.5), f), f);
    const Value dk = b.sub(i64v_to_f64v(b.add(shift_bits, k)), shift);
    return b.sub(b.mul(dk, vf(bm::kLn2Hi)),
                 b.sub(b.sub(hfsq, b.add(b.mul(s, b.add(hfsq, R)),
                                         b.mul(dk, vf(bm::kLn2Lo)))),
                       f));
  }

  // Emit log1p_unit(u) on F64V for u in [0, 1].
  Value log1p_unit_v(Value u) {
    const Value one = vf(1.0);
    const Value zero = vf(0.0);
    const Value u1 = b.add(one, u);
    const Value big = b.cmp(Cond::Ge, u1, vf(bm::kLog1pUnitSqrt2));
    const Value k = b.vselect(big, one, zero);
    const Value c = b.vselect(
        big, b.mul(b.sub(u, b.sub(u1, one)), vf(bm::kLog1pUnitCorrScale)),
        zero);
    const Value f = b.vselect(big, b.sub(b.mul(vf(0.5), u1), one), u);
    const Value hfsq = b.mul(b.mul(vf(0.5), f), f);
    const Value s = b.div(f, b.add(vf(2.0), f));
    const Value z = b.mul(s, s);
    const Value w = b.mul(z, z);
    const Value t1 =
        b.mul(w, madd(w, madd(w, vf(bm::kLog1pLp6), vf(bm::kLog1pLp4)),
                      vf(bm::kLog1pLp2)));
    const Value t2 =
        b.mul(z, madd(w,
                      madd(w, madd(w, vf(bm::kLog1pLp7), vf(bm::kLog1pLp5)),
                           vf(bm::kLog1pLp3)),
                      vf(bm::kLog1pLp1)));
    const Value R = b.add(t2, t1);
    return b.sub(b.mul(k, vf(bm::kLn2Hi)),
                 b.sub(b.sub(hfsq, b.add(b.mul(s, b.add(hfsq, R)),
                                         b.add(b.mul(k, vf(bm::kLn2Lo)), c))),
                       f));
  }

  // Emit exp_tab_dd<bias>(hi, lo) on F64V (for erfc_far).
  Value exp_tab_dd_v(Value hi, Value lo, int bias) {
    const Value shift = vf(bm::kRoundShift);
    const Value shift_bits =
        vi(static_cast<int64_t>(bm::double_bits(bm::kRoundShift)));
    const Value z = unfused_madd(b.add(hi, lo), vf(bm::kExpInvLn2N), shift);
    const Value kd = b.sub(z, shift);
    const Value ki = b.sub(f64v_to_i64v(z), shift_bits);
    const Value r = b.add(b.sub(hi, b.mul(kd, vf(bm::kExpTabHi))),
                          b.sub(lo, b.mul(kd, vf(bm::kExpTabLo))));
    const Value idx_v = b.band(ki, vi(127));
    const Value tab_base = ptr(bm::kExpTab);
    Value tail_v = vf(0.0);
    Value sbits_v = vi(0);
    for (int lane = 0; lane < W; ++lane) {
      const Value idx = b.extract(idx_v, lane);
      const Value entry = b.add(tab_base, b.shl(idx, ci(4)));
      const Value tail = b.load(Type::F64, entry, 0, kConstTag);
      const Value sbits = b.load(Type::I64, entry, 8, kConstTag);
      tail_v = b.insert(tail_v, tail, lane);
      sbits_v = b.insert(sbits_v, sbits, lane);
    }
    const Value bias_bits = vi(static_cast<int64_t>(bias) << 52);
    const Value s =
        i64v_to_f64v(b.add(b.add(sbits_v, b.shl(ki, ci(45))), bias_bits));
    const Value r2 = b.mul(r, r);
    const Value c23 = madd(r, vf(bm::kExpC3), vf(bm::kExpC2));
    const Value c45 = madd(r, vf(bm::kExpC5), vf(bm::kExpC4));
    const Value p = b.add(b.add(b.add(tail_v, r), b.mul(r2, c23)),
                          b.mul(b.mul(r2, r2), c45));
    return madd(s, p, s);
  }

  // Emit erfc_near(x) on F64V, matching block_math::erfc_near bit-for-bit.
  Value erfc_near_v(Value x) {
    const Value a = b.abs(x);
    const Value r0 = b.cmp(Cond::Lt, a, vf(bm::kErfcR0Thresh));
    const Value v = b.vselect(r0, b.mul(x, x), b.sub(a, vf(1.0)));
    auto sel_n = [&](int k) {
      return b.vselect(r0, vf(bm::kErfcNearN0[k]), vf(bm::kErfcNearN1[k]));
    };
    auto sel_d = [&](int k) {
      return b.vselect(r0, vf(bm::kErfcNearD0[k]), vf(bm::kErfcNearD1[k]));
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
             vf(1.0));
    const Value y = b.div(p, q);
    const Value xy = b.mul(x, y);
    const Value e0 =
        b.vselect(b.cmp(Cond::Lt, x, vf(0.25)), b.sub(vf(1.0), b.add(x, xy)),
                  b.sub(vf(0.5), b.add(b.sub(x, vf(0.5)), xy)));
    const Value e1 =
        b.vselect(b.cmp(Cond::Gt, x, vf(0.0)), b.sub(vf(1.0 - bm::kErfcErx), y),
                  b.add(vf(1.0), b.add(vf(bm::kErfcErx), y)));
    return b.vselect(r0, e0, e1);
  }

  // Emit erfc_far(x) on F64V, matching block_math::erfc_far bit-for-bit.
  Value erfc_far_v(Value x) {
    const Value a0 = b.abs(x);
    const Value clamp = vf(bm::kErfcClamp);
    const Value a = b.vselect(b.cmp(Cond::Lt, a0, clamp), a0, clamp);
    const Value r2 = b.cmp(Cond::Lt, a, vf(bm::kErfcR2Thresh));
    const Value s = b.div(vf(1.0), b.mul(a, a));
    auto sel_n = [&](int k) {
      return b.vselect(r2, vf(bm::kErfcFarN2[k]), vf(bm::kErfcFarN3[k]));
    };
    auto sel_d = [&](int k) {
      return b.vselect(r2, vf(bm::kErfcFarD2[k]), vf(bm::kErfcFarD3[k]));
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
        vf(1.0));
    const Value z = i64v_to_f64v(b.band(
        f64v_to_i64v(a), vi(static_cast<int64_t>(0xFFFFFFFF00000000ULL))));
    const Value hi = b.sub(b.neg(b.mul(z, z)), vf(bm::kErfcHiOff));
    const Value lo = b.add(b.mul(b.sub(z, a), b.add(z, a)), b.div(r, q));
    const Value e = b.mul(b.div(exp_tab_dd_v(hi, lo, bm::kErfcExpBias), a),
                          vf(bm::kErfcExpUnscale));
    const Value y =
        b.vselect(b.cmp(Cond::Gt, x, vf(0.0)), e, b.sub(vf(2.0), e));
    return b.vselect(b.cmp(Cond::Eq, x, x), y, x);
  }

  // Exact positive-normal high-word comparison using F64V compare.
  Value hi_ge(Value x, uint32_t hw) {
    return b.cmp(Cond::Ge, x, vf(bm::bits_double(uint64_t{hw} << 32)));
  }
  Value hi_le(Value x, uint32_t hw) {
    return b.cmp(Cond::Lt, x, vf(bm::bits_double(uint64_t{hw + 1} << 32)));
  }

  // Emit lgamma_lane_small(x) on F64V (plain ops, matches C++ bit-for-bit).
  Value lgamma_small_v(Value x) {
    const Value lo = hi_le(x, bm::kLgammaLoMaxHi);
    const Value i0 =
        b.vselect(lo, hi_ge(x, bm::kLgammaLoI0Hi), hi_ge(x, bm::kLgammaHiI0Hi));
    const Value not_i0 = b.bxor(i0, b.bitcast(vi(-1), Type::MV));
    const Value i1_raw =
        b.vselect(lo, hi_ge(x, bm::kLgammaLoI1Hi), hi_ge(x, bm::kLgammaHiI1Hi));
    const Value i1 = b.band(not_i0, i1_raw);
    const Value y_lo =
        b.vselect(i0, b.sub(vf(1.0), x),
                  b.vselect(i1, b.sub(x, vf(bm::kLgammaTC - 1.0)), x));
    const Value y_hi = b.vselect(
        i0, b.sub(vf(2.0), x),
        b.vselect(i1, b.sub(x, vf(bm::kLgammaTC)), b.sub(x, vf(1.0))));
    const Value y = b.vselect(lo, y_lo, y_hi);
    // Clamp dummy lanes into [min_norm, 2) so log_normal never gets 0/neg.
    const Value x_safe = b.vselect(lo, x, vf(1.0));
    const Value r0 = b.vselect(lo, b.neg(log_normal_v(x_safe)), vf(0.0));
    const Value z = b.mul(y, y);
    const Value pa1 = b.add(
        vf(bm::kLgammaA[0]),
        b.mul(
            z,
            b.add(
                vf(bm::kLgammaA[2]),
                b.mul(
                    z,
                    b.add(
                        vf(bm::kLgammaA[4]),
                        b.mul(
                            z,
                            b.add(
                                vf(bm::kLgammaA[6]),
                                b.mul(
                                    z,
                                    b.add(
                                        vf(bm::kLgammaA[8]),
                                        b.mul(z, vf(bm::kLgammaA[10])))))))))));
    const Value pa2 = b.mul(
        z,
        b.add(
            vf(bm::kLgammaA[1]),
            b.mul(
                z,
                b.add(
                    vf(bm::kLgammaA[3]),
                    b.mul(
                        z,
                        b.add(
                            vf(bm::kLgammaA[5]),
                            b.mul(
                                z,
                                b.add(vf(bm::kLgammaA[7]),
                                      b.mul(z,
                                            b.add(vf(bm::kLgammaA[9]),
                                                  b.mul(z,
                                                        vf(bm::kLgammaA
                                                               [11]))))))))))));
    const Value ra = b.sub(b.add(b.mul(y, pa1), pa2), b.mul(vf(0.5), y));
    const Value w = b.mul(z, y);
    const Value pt1 = b.add(
        vf(bm::kLgammaT[0]),
        b.mul(
            w,
            b.add(vf(bm::kLgammaT[3]),
                  b.mul(w,
                        b.add(vf(bm::kLgammaT[6]),
                              b.mul(w,
                                    b.add(vf(bm::kLgammaT[9]),
                                          b.mul(w, vf(bm::kLgammaT[12])))))))));
    const Value pt2 = b.add(
        vf(bm::kLgammaT[1]),
        b.mul(
            w,
            b.add(vf(bm::kLgammaT[4]),
                  b.mul(w,
                        b.add(vf(bm::kLgammaT[7]),
                              b.mul(w,
                                    b.add(vf(bm::kLgammaT[10]),
                                          b.mul(w, vf(bm::kLgammaT[13])))))))));
    const Value pt3 = b.add(
        vf(bm::kLgammaT[2]),
        b.mul(
            w,
            b.add(vf(bm::kLgammaT[5]),
                  b.mul(w,
                        b.add(vf(bm::kLgammaT[8]),
                              b.mul(w,
                                    b.add(vf(bm::kLgammaT[11]),
                                          b.mul(w, vf(bm::kLgammaT[14])))))))));
    const Value rt = b.add(
        vf(bm::kLgammaTF),
        b.sub(b.mul(z, pt1),
              b.sub(vf(bm::kLgammaTT), b.mul(w, b.add(pt2, b.mul(y, pt3))))));
    const Value pu = b.mul(
        y,
        b.add(
            vf(bm::kLgammaU[0]),
            b.mul(
                y,
                b.add(
                    vf(bm::kLgammaU[1]),
                    b.mul(
                        y,
                        b.add(
                            vf(bm::kLgammaU[2]),
                            b.mul(
                                y,
                                b.add(
                                    vf(bm::kLgammaU[3]),
                                    b.mul(y,
                                          b.add(vf(bm::kLgammaU[4]),
                                                b.mul(y, vf(bm::kLgammaU
                                                                [5]))))))))))));
    const Value pv = b.add(
        vf(1.0),
        b.mul(
            y,
            b.add(
                vf(bm::kLgammaV[0]),
                b.mul(
                    y,
                    b.add(
                        vf(bm::kLgammaV[1]),
                        b.mul(
                            y,
                            b.add(
                                vf(bm::kLgammaV[2]),
                                b.mul(y,
                                      b.add(vf(bm::kLgammaV[3]),
                                            b.mul(y,
                                                  vf(bm::kLgammaV[4])))))))))));
    const Value ru = b.add(b.mul(vf(-0.5), y), b.div(pu, pv));
    return b.add(r0, b.vselect(i0, ra, b.vselect(i1, rt, ru)));
  }

  // Emit lgamma_lane_mid(x) on F64V (plain ops, matches C++ bit-for-bit).
  Value lgamma_mid_v(Value x) {
    const Value shift = vf(bm::kRoundShift);
    const Value t = b.sub(b.add(x, shift), shift);
    const Value k = b.vselect(b.cmp(Cond::Gt, t, x), b.sub(t, vf(1.0)), t);
    const Value y = b.sub(x, k);
    const Value p = b.mul(
        y,
        b.add(
            vf(bm::kLgammaS[0]),
            b.mul(
                y,
                b.add(
                    vf(bm::kLgammaS[1]),
                    b.mul(
                        y,
                        b.add(
                            vf(bm::kLgammaS[2]),
                            b.mul(
                                y,
                                b.add(
                                    vf(bm::kLgammaS[3]),
                                    b.mul(
                                        y,
                                        b.add(
                                            vf(bm::kLgammaS[4]),
                                            b.mul(
                                                y,
                                                b.add(
                                                    vf(bm::kLgammaS[5]),
                                                    b.mul(
                                                        y,
                                                        vf(bm::kLgammaS
                                                               [6]))))))))))))));
    const Value q = b.add(
        vf(1.0),
        b.mul(
            y,
            b.add(
                vf(bm::kLgammaR[0]),
                b.mul(
                    y,
                    b.add(
                        vf(bm::kLgammaR[1]),
                        b.mul(
                            y,
                            b.add(
                                vf(bm::kLgammaR[2]),
                                b.mul(
                                    y,
                                    b.add(
                                        vf(bm::kLgammaR[3]),
                                        b.mul(
                                            y,
                                            b.add(vf(bm::kLgammaR[4]),
                                                  b.mul(y,
                                                        vf(bm::kLgammaR
                                                               [5])))))))))))));
    const Value r = b.add(b.mul(vf(0.5), y), b.div(p, q));
    Value z =
        b.vselect(b.cmp(Cond::Ge, k, vf(7.0)), b.add(y, vf(6.0)), vf(1.0));
    z = b.mul(
        z, b.vselect(b.cmp(Cond::Ge, k, vf(6.0)), b.add(y, vf(5.0)), vf(1.0)));
    z = b.mul(
        z, b.vselect(b.cmp(Cond::Ge, k, vf(5.0)), b.add(y, vf(4.0)), vf(1.0)));
    z = b.mul(
        z, b.vselect(b.cmp(Cond::Ge, k, vf(4.0)), b.add(y, vf(3.0)), vf(1.0)));
    z = b.mul(
        z, b.vselect(b.cmp(Cond::Ge, k, vf(3.0)), b.add(y, vf(2.0)), vf(1.0)));
    return b.add(r, log_normal_v(z));
  }

  // Emit lgamma_lane_big(x) on F64V (plain ops, matches C++ bit-for-bit).
  Value lgamma_big_v(Value x) {
    const Value t = log_normal_v(x);
    const Value z = b.div(vf(1.0), x);
    const Value y = b.mul(z, z);
    const Value w = b.add(
        vf(bm::kLgammaW[0]),
        b.mul(
            z,
            b.add(
                vf(bm::kLgammaW[1]),
                b.mul(
                    y,
                    b.add(
                        vf(bm::kLgammaW[2]),
                        b.mul(
                            y,
                            b.add(
                                vf(bm::kLgammaW[3]),
                                b.mul(
                                    y,
                                    b.add(
                                        vf(bm::kLgammaW[4]),
                                        b.mul(
                                            y,
                                            b.add(vf(bm::kLgammaW[5]),
                                                  b.mul(y,
                                                        vf(bm::kLgammaW
                                                               [6])))))))))))));
    return b.add(b.mul(b.sub(x, vf(0.5)), b.sub(t, vf(1.0))), w);
  }
};

// ===========================================================================
// Kernel builders
// ===========================================================================

bool compile_fn(mj::Function& fn, const Target& target, mj::ExecMem& mem,
                std::string* err) {
  mj::Code code;
  if (!mj::compile(fn, target, code, err)) return false;
  return mj::install(code, mem, err);
}

bool build_dot_value(const Target& target, mj::ExecMem& mem) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(fn, W, Sig{Type::F64, {Type::I64, Type::I64, Type::I64}, 0b011});
  // Use separate Mul + Add so extreme products preserve non-finite overflow
  // classification (e.g. {-DBL_MAX, 0, DBL_MAX} . {1, 1, 2} == +Inf).
  VecKit vk(b, target, /*fma=*/false);
  const Value pa = b.arg(0);
  const Value pb = b.arg(1);
  const Value n = b.arg(2);

  const Block check2 = b.block();
  const Block loop2_pre = b.block();
  const Block loop2 = b.block({Type::I64, Type::F64V, Type::F64V});
  const Block after2 = b.block({Type::I64, Type::F64V});
  const Block loop1 = b.block({Type::I64, Type::F64V});
  const Block reduce = b.block({Type::I64, Type::F64V});
  const Block tail = b.block({Type::I64, Type::F64});
  const Block done = b.block({Type::F64});

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {b.cf64(0.0)}, check2, {});

  b.set_block(check2);
  // IEEE-754: (-0.0) + (-0.0) == -0.0 and (-0.0) + (+0.0) == +0.0, so
  // starting nonempty accumulators at -0.0 preserves negative zero sums.
  const Value z = vk.vf(-0.0);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(2 * W)), loop2_pre, {}, after2,
            {b.ci64(0), z});

  b.set_block(loop2_pre);
  const Value lim2 = b.sub(n, b.ci64(2 * W));
  b.br(loop2, {b.ci64(0), z, z});

  b.set_block(loop2);
  const Value i2 = b.param(loop2, 0);
  const Value s0 = b.param(loop2, 1);
  const Value s1 = b.param(loop2, 2);
  const Value a0 = b.load_idx(Type::F64V, pa, i2, 3, kInTag);
  const Value b0 = b.load_idx(Type::F64V, pb, i2, 3, kInTag);
  const Value i2_next_half = b.add(i2, b.ci64(W));
  const Value a1 = b.load_idx(Type::F64V, pa, i2_next_half, 3, kInTag);
  const Value b1 = b.load_idx(Type::F64V, pb, i2_next_half, 3, kInTag);
  const Value ns0 = vk.madd(a0, b0, s0);
  const Value ns1 = vk.madd(a1, b1, s1);
  const Value i2_next = b.add(i2, b.ci64(2 * W));
  b.br_cond(b.cmp(Cond::Le, i2_next, lim2), loop2, {i2_next, ns0, ns1}, after2,
            {i2_next, b.add(ns0, ns1)});

  b.set_block(after2);
  const Value i1_start = b.param(after2, 0);
  const Value acc_start = b.param(after2, 1);
  b.br_cond(b.cmp(Cond::Le, b.add(i1_start, b.ci64(W)), n), loop1,
            {i1_start, acc_start}, reduce, {i1_start, acc_start});

  b.set_block(loop1);
  const Value i1 = b.param(loop1, 0);
  const Value acc1 = b.param(loop1, 1);
  const Value av = b.load_idx(Type::F64V, pa, i1, 3, kInTag);
  const Value bv = b.load_idx(Type::F64V, pb, i1, 3, kInTag);
  const Value nacc1 = vk.madd(av, bv, acc1);
  const Value i1_next = b.add(i1, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(i1_next, b.ci64(W)), n), loop1,
            {i1_next, nacc1}, reduce, {i1_next, nacc1});

  b.set_block(reduce);
  const Value it_start = b.param(reduce, 0);
  const Value sum_v = b.hadd(b.param(reduce, 1));
  b.br_cond(b.cmp(Cond::Lt, it_start, n), tail, {it_start, sum_v}, done,
            {sum_v});

  b.set_block(tail);
  const Value it = b.param(tail, 0);
  const Value sum = b.param(tail, 1);
  const Value as = b.load_idx(Type::F64, pa, it, 3, kInTag);
  const Value bs = b.load_idx(Type::F64, pb, it, 3, kInTag);
  const Value nsum = vk.madd(as, bs, sum);
  const Value it_next = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, it_next, n), tail, {it_next, nsum}, done, {nsum});

  b.set_block(done);
  b.ret(b.param(done, 0));

  return compile_fn(fn, target, mem, nullptr);
}

bool build_dot_pullback(const Target& target, mj::ExecMem& mem) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(
      fn, W,
      Sig{Type::Void, {Type::I64, Type::I64, Type::I64, Type::F64}, 0b0011});
  // Separate Mul + Add matches scalar dst[i] += seed * x[i] bitwise at every
  // length, preserving exact non-finite overflow classification.
  VecKit vk(b, target, /*fma=*/false);
  const Value dst = b.arg(0);
  const Value x = b.arg(1);
  const Value n = b.arg(2);
  const Value seed = b.arg(3);
  const Value seed_v = b.splat(seed);

  const Block check_v = b.block();
  const Block loop_v = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
            {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value xv = b.load_idx(Type::F64V, x, i, 3, kInTag);
  const Value cv = b.load_idx(Type::F64V, dst, i, 3, kOutTag);
  b.store_idx(vk.madd(seed_v, xv, cv), dst, i, 3, kOutTag);
  const Value in = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in, b.ci64(W)), n), loop_v, {in}, check_t,
            {in});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value xs = b.load_idx(Type::F64, x, it, 3, kInTag);
  const Value cs = b.load_idx(Type::F64, dst, it, 3, kOutTag);
  b.store_idx(vk.madd(seed, xs, cs), dst, it, 3, kOutTag);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

bool build_bulk_add_adj(const Target& target, mj::ExecMem& mem) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(fn, W, Sig{Type::Void, {Type::I64, Type::I64, Type::I64}, 0b011});
  const Value dst = b.arg(0);
  const Value src = b.arg(1);
  const Value n = b.arg(2);

  const Block check_v = b.block();
  const Block loop_v = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
            {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value sv = b.load_idx(Type::F64V, src, i, 3, kInTag);
  const Value dv = b.load_idx(Type::F64V, dst, i, 3, kOutTag);
  b.store_idx(b.add(dv, sv), dst, i, 3, kOutTag);
  const Value in = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in, b.ci64(W)), n), loop_v, {in}, check_t,
            {in});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value ss = b.load_idx(Type::F64, src, it, 3, kInTag);
  const Value ds = b.load_idx(Type::F64, dst, it, 3, kOutTag);
  b.store_idx(b.add(ds, ss), dst, it, 3, kOutTag);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

// Shared loop skeleton for unary block kernels (handles exact in-place in==out
// because inputs are loaded into vector registers before any stores).
template <typename VecBody, typename ScalarBody>
bool build_block_unary(const Target& target, mj::ExecMem& mem, bool fma,
                       VecBody vec_body, ScalarBody scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(fn, W, Sig{Type::Void, {Type::I64, Type::I64, Type::I32}, 0b011});
  VecKit vk(b, target, fma);
  const Value in = b.arg(0);
  const Value out = b.arg(1);
  const Value n = b.sext(b.arg(2));

  const Block check_v = b.block();
  const Block loop_v = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
            {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value xv = b.load_idx(Type::F64V, in, i, 3, kInTag);
  vec_body(vk, out, i, xv);
  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v, {in_next},
            check_t, {in_next});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value xs = b.load_idx(Type::F64, in, it, 3, kInTag);
  scalar_body(vk, out, it, xs);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

// Same skeleton with a caller-supplied scalar fallback pointer arg(3).
template <typename VecBody, typename ScalarBody>
bool build_block_unary_fb(const Target& target, mj::ExecMem& mem, bool fma,
                          VecBody vec_body, ScalarBody scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(
      fn, W,
      Sig{Type::Void, {Type::I64, Type::I64, Type::I32, Type::I64}, 0b0011});
  VecKit vk(b, target, fma);
  const Value in = b.arg(0);
  const Value out = b.arg(1);
  const Value n = b.sext(b.arg(2));
  const Value fb = b.arg(3);

  const Block check_v = b.block();
  const Block loop_v = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
            {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value xv = b.load_idx(Type::F64V, in, i, 3, kInTag);
  vec_body(vk, out, i, xv, fb);
  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v, {in_next},
            check_t, {in_next});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value xs = b.load_idx(Type::F64, in, it, 3, kInTag);
  scalar_body(vk, out, it, xs, fb);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

const Sig kSigLibmUnary{Type::F64, {Type::F64}};
const Sig kSigCbUnary{Type::F64, {Type::I64, Type::F64}};

void emit_cold_lanes_libm(VecKit& vk, Value out, Value i, Value xv, Value ok,
                          const void* fn_ptr) {
  auto& b = vk.b;
  const Block cold = b.block();
  const Block cont = b.block();
  b.set_cold(cold);
  b.br_cond(b.all(ok), cont, {}, cold, {});

  b.set_block(cold);
  for (int lane = 0; lane < vk.W; ++lane) {
    const Value lane_ok = b.extract(b.bitcast(ok, Type::I64V), lane);
    const Block fix = b.block();
    const Block next = b.block();
    b.br_cond(b.cmp(Cond::Eq, lane_ok, b.ci64(0)), fix, {}, next, {});
    b.set_block(fix);
    const Value x = b.extract(xv, lane);
    const Value y = b.call(fn_ptr, kSigLibmUnary, {x}, /*nomem=*/true);
    b.store_idx(y, out, b.add(i, b.ci64(lane)), 3, kOutTag);
    b.br(next);
    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

void emit_cold_lanes_cb(VecKit& vk, Value out, Value i, Value xv, Value ok,
                        Value fb, const void* default_fn) {
  auto& b = vk.b;
  const Block cold = b.block();
  const Block cont = b.block();
  b.set_cold(cold);
  b.br_cond(b.all(ok), cont, {}, cold, {});

  b.set_block(cold);
  const Value use_default = b.cmp(Cond::Eq, fb, b.ci64(0));
  for (int lane = 0; lane < vk.W; ++lane) {
    const Value lane_ok = b.extract(b.bitcast(ok, Type::I64V), lane);
    const Block fix = b.block();
    const Block def_b = b.block();
    const Block cb_b = b.block();
    const Block store_b = b.block({Type::F64});
    const Block next = b.block();
    b.br_cond(b.cmp(Cond::Eq, lane_ok, b.ci64(0)), fix, {}, next, {});
    b.set_block(fix);
    const Value x = b.extract(xv, lane);
    b.br_cond(use_default, def_b, {}, cb_b, {});
    b.set_block(def_b);
    b.br(store_b, {b.call(default_fn, kSigLibmUnary, {x}, /*nomem=*/true)});
    b.set_block(cb_b);
    b.br(store_b, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                          kSigCbUnary, {fb, x}, /*nomem=*/true)});
    b.set_block(store_b);
    b.store_idx(b.param(store_b, 0), out, b.add(i, b.ci64(lane)), 3, kOutTag);
    b.br(next);
    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

bool build_block_exp(const Target& target, mj::ExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value ok =
            b.cmp(Cond::Le, b.abs(xv), vk.vf(bm::kExpNormalMaxAbs));
        const Value xs = b.vselect(ok, xv, vk.vf(0.0));
        b.store_idx(vk.exp_normal_v(xs), out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok,
                             reinterpret_cast<const void*>(&cold_exp));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value ok =
            b.cmp(Cond::Le, b.abs(xs), b.cf64(bm::kExpNormalMaxAbs));
        const Block fast = b.block();
        const Block cold = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        const Value ys = b.extract(vk.exp_normal_v(b.splat(xs)), 0);
        b.br(cont, {ys});
        b.set_block(cold);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&cold_exp),
                           kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_log(const Target& target, mj::ExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/false,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value ok = b.band(b.cmp(Cond::Ge, xv, vk.vf(bm::kMinNorm)),
                                b.cmp(Cond::Le, xv, vk.vf(bm::kMaxNorm)));
        const Value xs = b.vselect(ok, xv, vk.vf(1.0));
        b.store_idx(vk.log_normal_v(xs), out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok,
                             reinterpret_cast<const void*>(&cold_log));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value ok = b.band(b.cmp(Cond::Ge, xs, b.cf64(bm::kMinNorm)),
                                b.cmp(Cond::Le, xs, b.cf64(bm::kMaxNorm)));
        const Block fast = b.block();
        const Block cold = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        const Value ys = b.extract(vk.log_normal_v(b.splat(xs)), 0);
        b.br(cont, {ys});
        b.set_block(cold);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&cold_log),
                           kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_log1p_unchecked(const Target& target, mj::ExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value zero = vk.vf(0.0);
        const Value one = vk.vf(1.0);
        const Value ok =
            b.band(b.cmp(Cond::Ge, xv, zero), b.cmp(Cond::Le, xv, one));
        const Block fast = b.block();
        const Block all_cold = b.block();
        const Block cont = b.block();
        b.br_cond(b.any(ok), fast, {}, all_cold, {});

        b.set_block(fast);
        const Value xs = b.vselect(ok, xv, zero);
        const Value r = vk.log1p_unit_v(xs);
        // Preserve signed zero (-0.0 -> -0.0, +0.0 -> +0.0).
        const Value y = b.vselect(b.cmp(Cond::Eq, xv, zero), xv, r);
        b.store_idx(y, out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok,
                             reinterpret_cast<const void*>(&cold_log1p));
        b.br(cont);

        b.set_block(all_cold);
        for (int lane = 0; lane < vk.W; ++lane) {
          const Value x = b.extract(xv, lane);
          const Value yl = b.call(reinterpret_cast<const void*>(&cold_log1p),
                                  kSigLibmUnary, {x}, /*nomem=*/true);
          b.store_idx(yl, out, b.add(i, b.ci64(lane)), 3, kOutTag);
        }
        b.br(cont);
        b.set_block(cont);
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value ok = b.band(b.cmp(Cond::Ge, xs, b.cf64(0.0)),
                                b.cmp(Cond::Le, xs, b.cf64(1.0)));
        const Block fast = b.block();
        const Block cold = b.block();
        const Block cont = b.block({Type::F64});
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        const Value r = b.extract(vk.log1p_unit_v(b.splat(xs)), 0);
        const Value ys = b.select(b.cmp(Cond::Eq, xs, b.cf64(0.0)), xs, r);
        b.br(cont, {ys});
        b.set_block(cold);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&cold_log1p),
                           kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_inv_logit(const Target& target, mj::ExecMem& mem) {
  return build_block_unary_fb(
      target, mem, /*fma=*/true,
      [](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value ok = b.cmp(Cond::Le, a, vk.vf(bm::kExpNormalMaxAbs));
        const Value u = vk.exp_normal_v(b.vselect(ok, b.neg(a), vk.vf(0.0)));
        const Value one = vk.vf(1.0);
        const Value num = b.vselect(b.cmp(Cond::Ge, xv, vk.vf(0.0)), one, u);
        b.store_idx(b.div(num, b.add(one, u)), out, i, 3, kOutTag);
        emit_cold_lanes_cb(
            vk, out, i, xv, ok, fb,
            reinterpret_cast<const void*>(&cold_inv_logit_fallback));
      },
      [](VecKit& vk, Value out, Value it, Value xs, Value fb) {
        auto& b = vk.b;
        const Value a = b.abs(xs);
        const Value ok = b.cmp(Cond::Le, a, b.cf64(bm::kExpNormalMaxAbs));
        const Block fast = b.block();
        const Block cold = b.block();
        const Block def_b = b.block();
        const Block cb_b = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        const Value u = b.extract(vk.exp_normal_v(b.splat(b.neg(a))), 0);
        const Value num =
            b.select(b.cmp(Cond::Ge, xs, b.cf64(0.0)), b.cf64(1.0), u);
        b.br(cont, {b.div(num, b.add(b.cf64(1.0), u))});
        b.set_block(cold);
        b.br_cond(b.cmp(Cond::Eq, fb, b.ci64(0)), def_b, {}, cb_b, {});
        b.set_block(def_b);
        b.br(cont,
             {b.call(reinterpret_cast<const void*>(&cold_inv_logit_fallback),
                     kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cb_b);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                           kSigCbUnary, {fb, xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_log1p_exp(const Target& target, mj::ExecMem& mem) {
  return build_block_unary_fb(
      target, mem, /*fma=*/true,
      [](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value zero = vk.vf(0.0);
        const Value ok = b.cmp(Cond::Le, a, vk.vf(bm::kExpNormalMaxAbs));
        const Value u = vk.exp_normal_v(b.vselect(ok, b.neg(a), zero));
        const Value base = b.vselect(b.cmp(Cond::Gt, xv, zero), xv, zero);
        b.store_idx(b.add(base, vk.log1p_unit_v(u)), out, i, 3, kOutTag);
        emit_cold_lanes_cb(
            vk, out, i, xv, ok, fb,
            reinterpret_cast<const void*>(&cold_log1p_exp_fallback));
      },
      [](VecKit& vk, Value out, Value it, Value xs, Value fb) {
        auto& b = vk.b;
        const Value a = b.abs(xs);
        const Value ok = b.cmp(Cond::Le, a, b.cf64(bm::kExpNormalMaxAbs));
        const Block fast = b.block();
        const Block cold = b.block();
        const Block def_b = b.block();
        const Block cb_b = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        const Value u = b.extract(vk.exp_normal_v(b.splat(b.neg(a))), 0);
        const Value l = b.extract(vk.log1p_unit_v(b.splat(u)), 0);
        const Value base =
            b.select(b.cmp(Cond::Gt, xs, b.cf64(0.0)), xs, b.cf64(0.0));
        b.br(cont, {b.add(base, l)});
        b.set_block(cold);
        b.br_cond(b.cmp(Cond::Eq, fb, b.ci64(0)), def_b, {}, cb_b, {});
        b.set_block(def_b);
        b.br(cont,
             {b.call(reinterpret_cast<const void*>(&cold_log1p_exp_fallback),
                     kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cb_b);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                           kSigCbUnary, {fb, xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_erfc(const Target& target, mj::ExecMem& mem) {
  // Match block_math::erfc_lane's exact FMA mode so test_block_math_ulp is
  // bit-exact on both ARM64 (FMA) and x86-64 baseline (no FMA).
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value is_near =
            b.cmp(Cond::Lt, b.abs(xv), vk.vf(bm::kErfcNearMax));
        const Block near_b = b.block();
        const Block not_all_near = b.block();
        const Block far_b = b.block();
        const Block mix_b = b.block();
        const Block cont = b.block();

        b.br_cond(b.all(is_near), near_b, {}, not_all_near, {});

        b.set_block(near_b);
        b.store_idx(vk.erfc_near_v(xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(not_all_near);
        b.br_cond(b.any(is_near), mix_b, {}, far_b, {});

        b.set_block(far_b);
        b.store_idx(vk.erfc_far_v(xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(mix_b);
        const Value yn = vk.erfc_near_v(xv);
        const Value yf = vk.erfc_far_v(xv);
        b.store_idx(b.vselect(is_near, yn, yf), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(cont);
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value xv = b.splat(xs);
        const Block near_b = b.block();
        const Block far_b = b.block();
        const Block cont = b.block({Type::F64});
        b.br_cond(b.cmp(Cond::Lt, b.abs(xs), b.cf64(bm::kErfcNearMax)), near_b,
                  {}, far_b, {});
        b.set_block(near_b);
        b.br(cont, {b.extract(vk.erfc_near_v(xv), 0)});
        b.set_block(far_b);
        b.br(cont, {b.extract(vk.erfc_far_v(xv), 0)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

void emit_lgamma_cold(VecKit& vk, Value out, Value i, Value xv, Value in_dom,
                      Value whole, Value tbl, Value fb) {
  auto& b = vk.b;
  const Value bad_or_whole =
      b.bor(b.bxor(in_dom, b.bitcast(vk.vi(-1), Type::MV)), whole);
  const Block cold = b.block();
  const Block cont = b.block();
  b.set_cold(cold);
  b.br_cond(b.any(bad_or_whole), cold, {}, cont, {});

  b.set_block(cold);
  const Value use_default_fb = b.cmp(Cond::Eq, fb, b.ci64(0));
  for (int lane = 0; lane < vk.W; ++lane) {
    const Value bw = b.extract(b.bitcast(bad_or_whole, Type::I64V), lane);
    const Block fix = b.block();
    const Block chk_tbl = b.block();
    const Block use_tbl = b.block();
    const Block use_fb = b.block();
    const Block def_b = b.block();
    const Block cb_b = b.block();
    const Block store_b = b.block({Type::F64});
    const Block next = b.block();

    b.br_cond(b.cmp(Cond::Ne, bw, b.ci64(0)), fix, {}, next, {});

    b.set_block(fix);
    const Value x = b.extract(xv, lane);
    const Value is_w = b.extract(b.bitcast(whole, Type::I64V), lane);
    b.br_cond(b.cmp(Cond::Ne, is_w, b.ci64(0)), chk_tbl, {}, use_fb, {});

    b.set_block(chk_tbl);
    b.br_cond(b.cmp(Cond::Ne, tbl, b.ci64(0)), use_tbl, {}, use_fb, {});

    b.set_block(use_tbl);
    const Value idx = b.f64_to_i64(x);
    b.br(store_b, {b.load_idx(Type::F64, tbl, idx, 3, kConstTag)});

    b.set_block(use_fb);
    b.br_cond(use_default_fb, def_b, {}, cb_b, {});

    b.set_block(def_b);
    b.br(store_b, {b.call(reinterpret_cast<const void*>(&cold_lgamma),
                          kSigLibmUnary, {x}, /*nomem=*/true)});

    b.set_block(cb_b);
    b.br(store_b, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                          kSigCbUnary, {fb, x}, /*nomem=*/true)});

    b.set_block(store_b);
    b.store_idx(b.param(store_b, 0), out, b.add(i, b.ci64(lane)), 3, kOutTag);
    b.br(next);

    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

bool build_block_lgamma(const Target& target, mj::ExecMem& mem) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(fn, W,
            Sig{Type::Void,
                {Type::I64, Type::I64, Type::I32, Type::I64, Type::I64},
                0b01011});
  VecKit vk(b, target, /*fma=*/false);
  const Value in = b.arg(0);
  const Value out = b.arg(1);
  const Value n = b.sext(b.arg(2));
  const Value tbl = b.arg(3);
  const Value fb = b.arg(4);

  const Block check_v = b.block();
  const Block loop_v = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
            {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value xv = b.load_idx(Type::F64V, in, i, 3, kInTag);
  const Value in_dom = b.band(b.cmp(Cond::Ge, xv, vk.vf(bm::kLgammaLaneMin)),
                              b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
  const Value is_small = b.band(in_dom, b.cmp(Cond::Lt, xv, vk.vf(2.0)));
  const Value is_mid =
      b.band(b.cmp(Cond::Ge, xv, vk.vf(2.0)), b.cmp(Cond::Lt, xv, vk.vf(8.0)));
  const Value is_big = b.band(b.cmp(Cond::Ge, xv, vk.vf(8.0)),
                              b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
  const Value shift = vk.vf(bm::kRoundShift);
  const Value xv_rounded = b.sub(b.add(xv, shift), shift);
  const Value whole = b.band(b.band(b.cmp(Cond::Ge, xv, vk.vf(1.0)),
                                    b.cmp(Cond::Lt, xv, vk.vf(512.0))),
                             b.cmp(Cond::Eq, xv, xv_rounded));

  const Block do_small = b.block();
  const Block after_small = b.block({Type::F64V});
  const Block do_mid = b.block();
  const Block after_mid = b.block({Type::F64V});
  const Block do_big = b.block();
  const Block after_big = b.block({Type::F64V});

  b.br_cond(b.any(is_small), do_small, {}, after_small, {vk.vf(0.0)});

  b.set_block(do_small);
  const Value xs = b.vselect(is_small, xv, vk.vf(1.5));
  b.br(after_small, {vk.lgamma_small_v(xs)});

  b.set_block(after_small);
  const Value y0 = b.param(after_small, 0);
  b.br_cond(b.any(is_mid), do_mid, {}, after_mid, {y0});

  b.set_block(do_mid);
  const Value xm = b.vselect(is_mid, xv, vk.vf(4.5));
  b.br(after_mid, {b.vselect(is_mid, vk.lgamma_mid_v(xm), y0)});

  b.set_block(after_mid);
  const Value y1 = b.param(after_mid, 0);
  b.br_cond(b.any(is_big), do_big, {}, after_big, {y1});

  b.set_block(do_big);
  const Value xb = b.vselect(is_big, xv, vk.vf(16.0));
  b.br(after_big, {b.vselect(is_big, vk.lgamma_big_v(xb), y1)});

  b.set_block(after_big);
  b.store_idx(b.param(after_big, 0), out, i, 3, kOutTag);
  emit_lgamma_cold(vk, out, i, xv, in_dom, whole, tbl, fb);

  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v, {in_next},
            check_t, {in_next});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value xs_t = b.load_idx(Type::F64, in, it, 3, kInTag);
  const Value in_dom_t =
      b.band(b.cmp(Cond::Ge, xs_t, b.cf64(bm::kLgammaLaneMin)),
             b.cmp(Cond::Lt, xs_t, b.cf64(bm::kLgammaLaneMax)));
  const Value rt =
      b.sub(b.add(xs_t, b.cf64(bm::kRoundShift)), b.cf64(bm::kRoundShift));
  const Value whole_t = b.band(b.band(b.cmp(Cond::Ge, xs_t, b.cf64(1.0)),
                                      b.cmp(Cond::Lt, xs_t, b.cf64(512.0))),
                               b.cmp(Cond::Eq, xs_t, rt));
  const Value fast_ok = b.band(in_dom_t, b.cmp(Cond::Eq, whole_t, b.ci32(0)));

  const Block t_fast = b.block();
  const Block t_sm = b.block();
  const Block t_mb = b.block();
  const Block t_md = b.block();
  const Block t_bg = b.block();
  const Block t_cold = b.block();
  const Block t_chk_tbl = b.block();
  const Block t_tbl = b.block();
  const Block t_fb = b.block();
  const Block t_def = b.block();
  const Block t_cb = b.block();
  const Block t_store = b.block({Type::F64});

  b.br_cond(fast_ok, t_fast, {}, t_cold, {});

  b.set_block(t_fast);
  const Value xtv = b.splat(xs_t);
  b.br_cond(b.cmp(Cond::Lt, xs_t, b.cf64(2.0)), t_sm, {}, t_mb, {});
  b.set_block(t_sm);
  b.br(t_store, {b.extract(vk.lgamma_small_v(xtv), 0)});
  b.set_block(t_mb);
  b.br_cond(b.cmp(Cond::Lt, xs_t, b.cf64(8.0)), t_md, {}, t_bg, {});
  b.set_block(t_md);
  b.br(t_store, {b.extract(vk.lgamma_mid_v(xtv), 0)});
  b.set_block(t_bg);
  b.br(t_store, {b.extract(vk.lgamma_big_v(xtv), 0)});

  b.set_block(t_cold);
  b.br_cond(whole_t, t_chk_tbl, {}, t_fb, {});
  b.set_block(t_chk_tbl);
  b.br_cond(b.cmp(Cond::Ne, tbl, b.ci64(0)), t_tbl, {}, t_fb, {});
  b.set_block(t_tbl);
  b.br(t_store, {b.load_idx(Type::F64, tbl, b.f64_to_i64(xs_t), 3, kConstTag)});
  b.set_block(t_fb);
  b.br_cond(b.cmp(Cond::Eq, fb, b.ci64(0)), t_def, {}, t_cb, {});
  b.set_block(t_def);
  b.br(t_store, {b.call(reinterpret_cast<const void*>(&cold_lgamma),
                        kSigLibmUnary, {xs_t}, /*nomem=*/true)});
  b.set_block(t_cb);
  b.br(t_store, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                        kSigCbUnary, {fb, xs_t}, /*nomem=*/true)});

  b.set_block(t_store);
  b.store_idx(b.param(t_store, 0), out, it, 3, kOutTag);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

// ===========================================================================
// Process-once bundle & strictly fork-safe initialization
// ===========================================================================

inline uint64_t current_process_epoch() noexcept { return mj::fork_epoch(); }

struct Tier1Bundle {
  Tier1Bundle* prev = nullptr;
  uint64_t epoch = 0;
  int lanes = 0;
  bool has_fma = false;
  mj::ExecMem mem_dot_value;
  mj::ExecMem mem_dot_pullback;
  mj::ExecMem mem_bulk_add_adj;
  mj::ExecMem mem_block_exp;
  mj::ExecMem mem_block_log;
  mj::ExecMem mem_block_log1p;
  mj::ExecMem mem_block_inv_logit;
  mj::ExecMem mem_block_log1p_exp;
  mj::ExecMem mem_block_erfc;
  mj::ExecMem mem_block_lgamma;
  Kernels table;

  Tier1Bundle() = default;
  Tier1Bundle(const Tier1Bundle&) = delete;
  Tier1Bundle& operator=(const Tier1Bundle&) = delete;
  Tier1Bundle(Tier1Bundle&&) = delete;
  Tier1Bundle& operator=(Tier1Bundle&&) = delete;

  ~Tier1Bundle() noexcept { release_if_current(current_process_epoch()); }

  void release_if_current(uint64_t now_epoch) noexcept {
    if (epoch != now_epoch) return;
    mj::release(mem_dot_value);
    mj::release(mem_dot_pullback);
    mj::release(mem_bulk_add_adj);
    mj::release(mem_block_exp);
    mj::release(mem_block_log);
    mj::release(mem_block_log1p);
    mj::release(mem_block_inv_logit);
    mj::release(mem_block_log1p_exp);
    mj::release(mem_block_erfc);
    mj::release(mem_block_lgamma);
  }
};

// State machine encoded as (epoch << 2) | kind:
//   - Zero mutexes, zero std::call_once, zero pthread_atfork.
//   - Same epoch + kStateCompiling: yield until the owning thread finishes.
//   - Different epoch (after fork()): child immediately takes over instead of
//     spinning on a dead parent thread.
constexpr uint64_t kStateUninit = 0;
constexpr uint64_t kStateCompiling = 1;
constexpr uint64_t kStateReady = 2;
constexpr uint64_t kStateFailed = 3;

constexpr uint64_t pack_state(uint64_t epoch, uint64_t kind) noexcept {
  return (epoch << 2) | (kind & 3u);
}
constexpr uint64_t state_epoch(uint64_t s) noexcept { return s >> 2; }
constexpr uint64_t state_kind(uint64_t s) noexcept { return s & 3u; }

std::atomic<uint64_t> g_init_state{0};
std::atomic<const Kernels*> g_kernels{nullptr};
std::atomic<uint64_t> g_dispatch_skip_epoch{0};

// Lock-free intrusive list of published bundles (never freed while live,
// released on process exit for the current process epoch only).
std::atomic<Tier1Bundle*> g_active{nullptr};
std::atomic<int> g_target_lanes{0};
std::atomic<uint8_t> g_target_fma{0};

struct BundleCleaner {
  ~BundleCleaner() {
    Tier1Bundle* b = g_active.exchange(nullptr, std::memory_order_acq_rel);
    while (b) {
      Tier1Bundle* next = b->prev;
      delete b;
      b = next;
    }
  }
};
BundleCleaner g_bundle_cleaner;

bool should_dispatch_for_target(const Target& target) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  return target.lanes > 2 || (target.has_fma && !kAotHasFma);
#else
  (void)target;
  return false;
#endif
}

inline void store_dispatch_disabled(uint64_t epoch) noexcept {
  g_dispatch_skip_epoch.store(epoch, std::memory_order_release);
#if STANLI_JIT_TIER1_DISPATCH
  detail::g_dispatch_epoch.store(epoch, std::memory_order_release);
  detail::g_dispatch_ptr.store(detail::kDispatchDisabled,
                               std::memory_order_release);
#endif
}

const Kernels* init_impl(bool for_dispatch) noexcept {
  for (;;) {
    const uint64_t epoch = current_process_epoch();
    uint64_t s = g_init_state.load(std::memory_order_acquire);

    if (state_epoch(s) == epoch) {
      const uint64_t kind = state_kind(s);
      if (kind == kStateReady) {
        const Kernels* existing = g_kernels.load(std::memory_order_acquire);
        if (existing && existing->epoch == epoch) {
          if (!for_dispatch) return existing;
#if STANLI_JIT_TIER1_DISPATCH
          const Target target = Target::host();
          if (should_dispatch_for_target(target)) {
            detail::g_dispatch_epoch.store(epoch, std::memory_order_release);
            detail::g_dispatch_ptr.store(reinterpret_cast<uintptr_t>(existing),
                                         std::memory_order_release);
            return existing;
          }
          store_dispatch_disabled(epoch);
#endif
          return nullptr;
        }
      }
      if (kind == kStateFailed) {
#if STANLI_JIT_TIER1_DISPATCH
        if (for_dispatch) {
          detail::g_dispatch_epoch.store(epoch, std::memory_order_release);
          detail::g_dispatch_ptr.store(detail::kDispatchDisabled,
                                       std::memory_order_release);
        }
#endif
        return nullptr;
      }
      if (kind == kStateCompiling) {
        std::this_thread::yield();
        continue;
      }
    }

    if (for_dispatch &&
        g_dispatch_skip_epoch.load(std::memory_order_acquire) == epoch) {
#if STANLI_JIT_TIER1_DISPATCH
      detail::g_dispatch_epoch.store(epoch, std::memory_order_release);
      detail::g_dispatch_ptr.store(detail::kDispatchDisabled,
                                   std::memory_order_release);
#endif
      return nullptr;
    }

    if (!g_init_state.compare_exchange_weak(
            s, pack_state(epoch, kStateCompiling), std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      continue;
    }

    struct InitGuard {
      uint64_t epoch;
      uint64_t final_state = kStateUninit;
      ~InitGuard() noexcept {
        const uint64_t next =
            (final_state == kStateUninit) ? 0 : pack_state(epoch, final_state);
        uint64_t expected = pack_state(epoch, kStateCompiling);
        g_init_state.compare_exchange_strong(expected, next,
                                             std::memory_order_release,
                                             std::memory_order_relaxed);
      }
    } guard{epoch};

    if (env_disabled()) {
      guard.final_state = kStateFailed;
      store_dispatch_disabled(epoch);
      return nullptr;
    }

    const Target target = Target::host();
    if (target.isa == mj::Isa::Wasm || !mj::host_can_run(target) ||
        !mj::install_supported()) {
      guard.final_state = kStateFailed;
      store_dispatch_disabled(epoch);
      return nullptr;
    }

    const bool dispatch_ok = should_dispatch_for_target(target);
    if (for_dispatch && !dispatch_ok) {
      // Leave g_init_state uninitialized so a later direct kernels() call can
      // still compile on non-dispatched hosts (e.g. SSE2-only x86-64).
      store_dispatch_disabled(epoch);
      return nullptr;
    }

    try {
      auto bundle = std::make_unique<Tier1Bundle>();
      bundle->epoch = epoch;
      bundle->lanes = target.lanes;
      bundle->has_fma = target.has_fma;
      bundle->table.epoch = epoch;

      bool ok = true;
      ok = ok && build_dot_value(target, bundle->mem_dot_value);
      ok = ok && build_dot_pullback(target, bundle->mem_dot_pullback);
      ok = ok && build_bulk_add_adj(target, bundle->mem_bulk_add_adj);
      ok = ok && build_block_exp(target, bundle->mem_block_exp);
      ok = ok && build_block_log(target, bundle->mem_block_log);
      ok = ok && build_block_log1p_unchecked(target, bundle->mem_block_log1p);
      ok = ok && build_block_inv_logit(target, bundle->mem_block_inv_logit);
      ok = ok && build_block_log1p_exp(target, bundle->mem_block_log1p_exp);
      ok = ok && build_block_erfc(target, bundle->mem_block_erfc);
      ok = ok && build_block_lgamma(target, bundle->mem_block_lgamma);

      if (!ok) {
        guard.final_state = kStateFailed;
        store_dispatch_disabled(epoch);
        return nullptr;
      }

      bundle->table.dot_value = mj::entry_as<DotValueFn>(bundle->mem_dot_value);
      bundle->table.dot_pullback =
          mj::entry_as<DotPullbackFn>(bundle->mem_dot_pullback);
      bundle->table.bulk_add_adj =
          mj::entry_as<BulkAddAdjFn>(bundle->mem_bulk_add_adj);
      bundle->table.block_exp =
          mj::entry_as<BlockUnaryFn>(bundle->mem_block_exp);
      bundle->table.block_log =
          mj::entry_as<BlockUnaryFn>(bundle->mem_block_log);
      bundle->table.block_log1p_unchecked =
          mj::entry_as<BlockUnaryFn>(bundle->mem_block_log1p);
      bundle->table.block_inv_logit =
          mj::entry_as<BlockUnaryFallbackFn>(bundle->mem_block_inv_logit);
      bundle->table.block_log1p_exp =
          mj::entry_as<BlockUnaryFallbackFn>(bundle->mem_block_log1p_exp);
      bundle->table.block_erfc =
          mj::entry_as<BlockUnaryFn>(bundle->mem_block_erfc);
      bundle->table.block_lgamma =
          mj::entry_as<BlockLgammaFn>(bundle->mem_block_lgamma);

      Tier1Bundle* raw = bundle.get();
      Tier1Bundle* cur = g_active.load(std::memory_order_acquire);
      do {
        raw->prev = cur;
      } while (!g_active.compare_exchange_weak(
          cur, raw, std::memory_order_acq_rel, std::memory_order_acquire));
      bundle.release();

      g_target_lanes.store(raw->lanes, std::memory_order_release);
      g_target_fma.store(raw->has_fma ? 1 : 0, std::memory_order_release);
      const Kernels* tbl = &raw->table;
      g_kernels.store(tbl, std::memory_order_release);
      if (dispatch_ok) {
#if STANLI_JIT_TIER1_DISPATCH
        detail::g_dispatch_epoch.store(epoch, std::memory_order_release);
        detail::g_dispatch_ptr.store(reinterpret_cast<uintptr_t>(tbl),
                                     std::memory_order_release);
#endif
      } else {
        store_dispatch_disabled(epoch);
      }
      guard.final_state = kStateReady;
      return for_dispatch ? (dispatch_ok ? tbl : nullptr) : tbl;
    } catch (...) {
      guard.final_state = kStateFailed;
      store_dispatch_disabled(epoch);
      return nullptr;
    }
  }
}

}  // namespace

namespace detail {

const Kernels* kernels_impl() noexcept {
  return init_impl(/*for_dispatch=*/false);
}

#if STANLI_JIT_TIER1_DISPATCH
const Kernels* init_slow(bool for_dispatch) noexcept {
  return init_impl(for_dispatch);
}
#endif

int target_lanes_impl() noexcept {
  if (!kernels()) return 0;
  return g_target_lanes.load(std::memory_order_acquire);
}

bool target_has_fma_impl() noexcept {
  if (!kernels()) return false;
  return g_target_fma.load(std::memory_order_acquire) != 0;
}

}  // namespace detail

}  // namespace jit_tier1
}  // namespace stanli

#else

#if STANLI_JIT_TIER1_DECL
namespace stanli {
namespace jit_tier1 {
namespace detail {
const Kernels* kernels_impl() noexcept { return nullptr; }
int target_lanes_impl() noexcept { return 0; }
bool target_has_fma_impl() noexcept { return false; }
#if STANLI_JIT_TIER1_DISPATCH
namespace {
std::atomic<uint64_t> g_stub_epoch{1};
}  // namespace
std::atomic<uintptr_t> g_dispatch_ptr{kDispatchDisabled};
std::atomic<uint64_t> g_dispatch_epoch{1};
const std::atomic<uint64_t>* const g_live_epoch_ptr = &g_stub_epoch;
const Kernels* init_slow(bool) noexcept { return nullptr; }
#endif
}  // namespace detail
}  // namespace jit_tier1
}  // namespace stanli
#endif

#endif  // STANLI_JIT_TIER1_IMPL
