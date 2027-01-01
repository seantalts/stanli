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
#include <stanli/jit_env.hpp>

#include <veclift/cache.hpp>
#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/ir.hpp>
#include <veclift/math.hpp>
#include <veclift/target.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace stanli {
namespace jit_tier1 {

namespace detail {
#if STANLI_JIT_TIER1_DISPATCH
std::atomic<uintptr_t> g_op_ptr[kNumOps];
std::atomic<uint64_t> g_op_epoch[kNumOps];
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

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__FMA__)
constexpr bool kAotHasFma = true;
#else
constexpr bool kAotHasFma = false;
#endif
#endif

// Cold scalar libm wrappers (avoids taking address of overloaded std:: funcs).
double cold_exp(double x) noexcept { return std::exp(x); }
double cold_log(double x) noexcept { return std::log(x); }
double cold_log1p(double x) noexcept { return std::log1p(x); }
double cold_log1m(double x) noexcept {
  if (std::isnan(x)) return -x;
  return std::log1p(-x);
}
double cold_expm1(double x) noexcept { return std::expm1(x); }
double cold_tanh_slope(double x) noexcept {
  const double ch = std::cosh(x);
  return 1.0 / (ch * ch);
}
double cold_pow(double a, double b) noexcept { return std::pow(a, b); }
double cold_logit(double x) noexcept { return std::log(x / (1.0 - x)); }
double cold_sin(double x) noexcept { return std::sin(x); }
double cold_cos(double x) noexcept { return std::cos(x); }
double cold_cos_slope(double x) noexcept { return -std::sin(x); }
double cold_tan(double x) noexcept { return std::tan(x); }
double cold_atan2(double y, double x) noexcept { return std::atan2(y, x); }
double cold_lgamma(double x) noexcept { return std::lgamma(x); }
double cold_digamma(double x) noexcept { return bm::digamma_scalar(x); }
double cold_lbeta(double a, double b) noexcept {
  if (a < 0.0 || b < 0.0) return std::numeric_limits<double>::quiet_NaN();
  return bm::lbeta_unchecked_scalar(a, b);
}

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
VECLIFT_NO_SANITIZE_FUNCTION double call_fallback_unary(int64_t fp,
                                                        double x) noexcept {
  using Fn = double (*)(double);
  const auto fn = reinterpret_cast<Fn>(static_cast<uintptr_t>(fp));
  return fn(x);
}

// Unified vector arithmetic & block_math_formulas policy over veclift::Builder.
struct VecKit {
  using F = Value;
  using I = Value;
  using M = Value;
  static constexpr bool kUseFma = bm::BlockMathPolicy::use_fma();

  Builder& b;
  bool use_fma;
  int W;

  VecKit(Builder& builder, const Target& target, bool fma)
      : b(builder), use_fma(fma && target.has_fma), W(target.lanes) {}

  bool has_fma() const noexcept { return use_fma; }

  Value vf(double v) { return b.splat(b.cf64(v)); }
  Value vi(int64_t v) { return b.splat(b.ci64(v)); }
  Value f(double v) { return vf(v); }
  Value i(int64_t v) { return vi(v); }

  Value add(Value a, Value c) { return b.add(a, c); }
  Value sub(Value a, Value c) { return b.sub(a, c); }
  Value mul(Value a, Value c) { return b.mul(a, c); }
  Value div(Value a, Value c) { return b.div(a, c); }
  Value neg(Value a) { return b.neg(a); }
  Value abs(Value a) { return b.abs(a); }
  Value sqrt(Value a) { return b.sqrt(a); }
  Value madd(Value a, Value c, Value d) {
    return use_fma ? b.fma(a, c, d) : b.add(b.mul(a, c), d);
  }
  Value unfused_madd(Value a, Value c, Value d) {
    return b.add(b.mul(a, c), d);
  }
  Value add_i(Value a, Value c) { return b.add(a, c); }
  Value sub_i(Value a, Value c) { return b.sub(a, c); }
  Value band(Value a, Value c) { return b.band(a, c); }
  Value bor(Value a, Value c) { return b.bor(a, c); }
  Value shl(Value a, int s) { return b.shl(a, b.ci64(s)); }
  Value lshr(Value a, int s) { return b.lshr(a, b.ci64(s)); }
  Value band_m(Value a, Value c) { return b.band(a, c); }
  Value all_ones_m() { return b.bitcast(vi(-1), Type::MV); }
  Value not_m(Value m) { return b.bxor(m, all_ones_m()); }
  Value lnot(Value m) { return not_m(m); }
  Value cmp_lt(Value a, Value c) { return b.cmp(Cond::Lt, a, c); }
  Value cmp_le(Value a, Value c) { return b.cmp(Cond::Le, a, c); }
  Value cmp_gt(Value a, Value c) { return b.cmp(Cond::Gt, a, c); }
  Value cmp_ge(Value a, Value c) { return b.cmp(Cond::Ge, a, c); }
  Value cmp_eq(Value a, Value c) { return b.cmp(Cond::Eq, a, c); }
  Value cmp_ne_i(Value a, Value c) {
    return b.cmp(Cond::Ne, b.bitcast(a, Type::F64V), b.bitcast(c, Type::F64V));
  }
  Value sel(Value m, Value a, Value c) { return b.vselect(m, a, c); }
  Value copysign_v(Value mag, Value sgn) {
    const Value mb = b.band(b.bitcast(mag, Type::I64V),
                            vi(static_cast<int64_t>(0x7FFFFFFFFFFFFFFFULL)));
    const Value sb = b.band(b.bitcast(sgn, Type::I64V),
                            vi(static_cast<int64_t>(0x8000000000000000ULL)));
    return b.bitcast(b.bor(mb, sb), Type::F64V);
  }
  Value copysign(Value mag, Value sgn) { return copysign_v(mag, sgn); }
  Value f_to_i(Value x) { return b.bitcast(x, Type::I64V); }
  Value i_to_f(Value x) { return b.bitcast(x, Type::F64V); }
  Value i64_to_f64(Value x) {
    Value out = vf(0.0);
    for (int l = 0; l < W; ++l) {
      const Value v = b.i64_to_f64(b.extract(x, l));
      out = (l == 0) ? b.splat(v) : b.insert(out, v, l);
    }
    return out;
  }

  mj::math::MathEmitter me(bool fma_override) {
    return mj::math::MathEmitter::vec(b, W, fma_override);
  }
  Value exp_normal_v(Value x) { return me(use_fma).exp_normal(x); }
  Value log_normal_v(Value x) { return me(false).log_normal(x); }
  Value log_normal(Value x) { return log_normal_v(x); }
  Value log1p_unit_v(Value u) { return me(use_fma).log1p_unit(u); }
  Value log1p_unit(Value u) { return log1p_unit_v(u); }
  Value log1p_tiny(Value x) { return me(use_fma).log1p_tiny(x); }
  Value inv_logit_lane_v(Value x) { return me(use_fma).inv_logit_lane(x); }
  Value log1p_exp_lane_v(Value x) { return me(use_fma).log1p_exp_lane(x); }
  Value erfc_near_v(Value x) { return me(use_fma).erfc_near(x); }
  Value erfc_far_v(Value x) { return me(use_fma).erfc_far(x, kConstTag); }
  Value lgamma_small_v(Value x) { return me(false).lgamma_small(x); }
  Value lgamma_small(Value x) { return lgamma_small_v(x); }
  Value lgamma_mid_v(Value x) { return me(false).lgamma_mid(x); }
  Value lgamma_mid(Value x) { return lgamma_mid_v(x); }
  Value lgamma_big_v(Value x) { return me(false).lgamma_big(x); }
  Value lgamma_big(Value x) { return lgamma_big_v(x); }
  Value lgamma_pos_v(Value x) { return me(false).lgamma_pos(x); }
  Value lgamma_pos(Value x) { return lgamma_pos_v(x); }
  Value digamma_small_v(Value x) { return me(use_fma).digamma_small(x); }
  Value digamma_big_v(Value x) { return me(use_fma).digamma_big(x); }
  Value pow_fast_v(Value x, Value y, Value& out_ok) {
    return me(use_fma).pow_fast(x, y, out_ok, kConstTag);
  }
  Value exp_tab_v(Value x) { return me(use_fma).exp_tab(x, kConstTag); }
  Value exp_tab_no_tail_v(Value x) {
    const Value tab_ptr = b.ci64(static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)));
    return me(use_fma).exp_tab_no_tail(x, tab_ptr, kConstTag);
  }
  Value exp_tab(Value x) { return exp_tab_v(x); }
  void exp_tab_parts(Value x, Value& out_s, Value& out_p) {
    const Value tab_ptr = b.ci64(static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)));
    me(use_fma).exp_tab_parts(x, tab_ptr, kConstTag, out_s, out_p);
  }
  template <int Bias>
  Value exp_tab_dd(Value hi, Value lo) {
    return me(use_fma).exp_tab_dd(hi, lo, Bias, kConstTag);
  }
  void log_tab_lookup(Value idx, Value& inv_c, Value& log_hi, Value& log_lo) {
    const Value off = b.shl(b.add(idx, b.shl(idx, b.ci64(1))), b.ci64(3));
    const Value tab_ptr = b.ci64(static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(mj::math_tables::kLogTab)));
    inv_c = vf(0.0);
    log_hi = vf(0.0);
    log_lo = vf(0.0);
    for (int l = 0; l < W; ++l) {
      const Value entry = b.add(tab_ptr, b.extract(off, l));
      const Value ic_l = b.load(Type::F64, entry, 0, kConstTag);
      const Value lh_l = b.load(Type::F64, entry, 8, kConstTag);
      const Value ll_l = b.load(Type::F64, entry, 16, kConstTag);
      if (l == 0) {
        inv_c = b.splat(ic_l);
        log_hi = b.splat(lh_l);
        log_lo = b.splat(ll_l);
      } else {
        inv_c = b.insert(inv_c, ic_l, l);
        log_hi = b.insert(log_hi, lh_l, l);
        log_lo = b.insert(log_lo, ll_l, l);
      }
    }
  }
};

// ===========================================================================
// Kernel builders
// ===========================================================================

bool compile_fn(mj::Function& fn, const Target& target, mj::OwnedExecMem& mem,
                std::string* err) {
  mj::Code code;
  if (!mj::compile(fn, target, code, err)) return false;
  return mem.install(code, err);
}

bool build_dot_value(const Target& target, mj::OwnedExecMem& mem) {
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

bool build_dot_pullback(const Target& target, mj::OwnedExecMem& mem) {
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

bool build_bulk_add_adj(const Target& target, mj::OwnedExecMem& mem) {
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

// Lightweight non-owning type-erased callbacks so the JIT loop skeletons
// compile once instead of being instantiated per kernel lambda.
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_T1_NOINLINE __attribute__((noinline))
#else
#define STANLI_T1_NOINLINE
#endif

template <typename... Args>
struct CbVoid {
  void* ctx = nullptr;
  void (*fn)(void*, Args...) = nullptr;
  void operator()(Args... args) const { fn(ctx, args...); }
};

template <typename Ret, typename... Args>
struct CbRet {
  void* ctx = nullptr;
  Ret (*fn)(void*, Args...) = nullptr;
  Ret operator()(Args... args) const { return fn(ctx, args...); }
};

template <typename... Args, typename F>
CbVoid<Args...> cb_void(F& f) {
  return {&f, [](void* p, Args... args) { (*static_cast<F*>(p))(args...); }};
}

template <typename Ret, typename... Args, typename F>
CbRet<Ret, Args...> cb_ret(F& f) {
  return {&f, [](void* p, Args... args) -> Ret {
            return (*static_cast<F*>(p))(args...);
          }};
}

const Sig kSigLibmUnary{Type::F64, {Type::F64}};
const Sig kSigLibmBinary{Type::F64, {Type::F64, Type::F64}};
const Sig kSigCbUnary{Type::F64, {Type::I64, Type::F64}};

// Overflow-safe check that two byte-length-`nb` slices [p1, p1+nb) and
// [p2, p2+nb) do not overlap (handles exact aliasing and partial overlap).
inline Value no_overlap_bytes(Builder& b, Value p1, Value p2, Value nb) {
  return b.band(b.cmp(Cond::Uge, b.sub(p1, p2), nb),
                b.cmp(Cond::Uge, b.sub(p2, p1), nb));
}

struct BlockMode {
  int arity = 1;
  bool with_fb = false;
  bool with_tbl = false;
  bool has_ok_acc = false;
};

using BlockOkFn = CbRet<Value, VecKit&, Value, Value, Value, Value>;
using BlockBodyFn = CbVoid<VecKit&, Value, Value, Value, Value, Value, Value>;

// Single unified loop skeleton for all unary/binary block kernels, with
// optional loop-level `ok_acc` recovery pass, optional `tbl`/`fb` args, and
// a shared W-double stack bounce buffer for `< W` tails (zero duplicated
// scalar-tail CFGs and bit-identical results across all lengths).
STANLI_T1_NOINLINE bool build_block_kernel(
    const Target& target, mj::OwnedExecMem& mem, bool fma, BlockMode mode,
    BlockOkFn fast_ok_body, BlockBodyFn cold_recover, BlockBodyFn body_fn) {
  const int W = target.lanes;
  mj::Function fn;
  const Sig sig =
      mode.arity == 2 ? Sig{Type::Void,
                            {Type::I64, Type::I64, Type::I64, Type::I32},
                            0b0111}
      : mode.with_tbl
          ? Sig{Type::Void,
                {Type::I64, Type::I64, Type::I32, Type::I64, Type::I64},
                0b01011}
      : mode.with_fb
          ? Sig{Type::Void,
                {Type::I64, Type::I64, Type::I32, Type::I64},
                0b0011}
          : Sig{Type::Void, {Type::I64, Type::I64, Type::I32}, 0b011};
  Builder b(fn, W, sig);
  VecKit vk(b, target, fma);
  const Value p0 = b.arg(0);
  const Value p1 = mode.arity == 2 ? b.arg(1) : Value{};
  const Value out = b.arg(mode.arity == 2 ? 2 : 1);
  const Value n = b.sext(b.arg(mode.arity == 2 ? 3 : 2));
  const Value tbl = mode.with_tbl ? b.arg(3) : Value{};
  const Value fb =
      mode.with_tbl ? b.arg(4) : (mode.with_fb ? b.arg(3) : Value{});
  const Value tbuf = b.alloca_(static_cast<uint32_t>(W * 8), 16);

  const Block check_v = b.block();
  const Block pick_fast = mode.has_ok_acc ? b.block() : Block{};
  const Block loop_v =
      mode.has_ok_acc ? b.block({Type::I64, Type::MV}) : b.block({Type::I64});
  const Block check_ok =
      mode.has_ok_acc ? b.block({Type::I64, Type::MV}) : Block{};
  const Block recover_loop = mode.has_ok_acc ? b.block({Type::I64}) : Block{};
  const Block loop_alias = mode.has_ok_acc ? b.block({Type::I64}) : Block{};
  const Block check_t = b.block({Type::I64});
  const Block tail_b = b.block({Type::I64});
  const Block copy_t = b.block({Type::I64});
  const Block done = b.block();

  auto load_v = [&](Value idx, Value& v0, Value& v1) {
    v0 = b.load_idx(Type::F64V, p0, idx, 3, kInTag);
    v1 = mode.arity == 2 ? b.load_idx(Type::F64V, p1, idx, 3, kInTag) : Value{};
  };
  auto pack_tail = [&](Value ptr, Value it0) {
    Value tv = b.splat(b.load_idx(Type::F64, ptr, it0, 3, kInTag));
    for (int l = 1; l < W; ++l) {
      const Value cand = b.add(it0, b.ci64(l));
      const Value idx = b.select(b.cmp(Cond::Lt, cand, n), cand, it0);
      tv = b.insert(tv, b.load_idx(Type::F64, ptr, idx, 3, kInTag), l);
    }
    return tv;
  };

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  if (mode.has_ok_acc) {
    b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), pick_fast, {}, check_t,
              {b.ci64(0)});
    b.set_block(pick_fast);
    const Value nb = b.shl(n, b.ci64(3));
    const Value no_ov = mode.arity == 2
                            ? b.band(no_overlap_bytes(b, p0, out, nb),
                                     no_overlap_bytes(b, p1, out, nb))
                            : no_overlap_bytes(b, p0, out, nb);
    b.br_cond(no_ov, loop_v, {b.ci64(0), vk.all_ones_m()}, loop_alias,
              {b.ci64(0)});

    b.set_block(loop_v);
    const Value i = b.param(loop_v, 0);
    const Value ok_acc = b.param(loop_v, 1);
    Value v0, v1;
    load_v(i, v0, v1);
    const Value ok_next = b.band(ok_acc, fast_ok_body(vk, out, i, v0, v1));
    const Value in_next = b.add(i, b.ci64(W));
    b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v,
              {in_next, ok_next}, check_ok, {in_next, ok_next});

    b.set_block(check_ok);
    const Value n_vec = b.param(check_ok, 0);
    const Value final_ok = b.param(check_ok, 1);
    b.set_cold(recover_loop);
    b.br_cond(b.all(final_ok), check_t, {n_vec}, recover_loop, {b.ci64(0)});

    b.set_block(recover_loop);
    const Value ri = b.param(recover_loop, 0);
    Value rv0, rv1;
    load_v(ri, rv0, rv1);
    cold_recover(vk, out, ri, rv0, rv1, tbl, fb);
    const Value ri_next = b.add(ri, b.ci64(W));
    b.br_cond(b.cmp(Cond::Lt, ri_next, n_vec), recover_loop, {ri_next}, check_t,
              {n_vec});

    b.set_block(loop_alias);
    const Value ai = b.param(loop_alias, 0);
    Value av0, av1;
    load_v(ai, av0, av1);
    body_fn(vk, out, ai, av0, av1, tbl, fb);
    const Value ai_next = b.add(ai, b.ci64(W));
    b.br_cond(b.cmp(Cond::Le, b.add(ai_next, b.ci64(W)), n), loop_alias,
              {ai_next}, check_t, {ai_next});
  } else {
    b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), loop_v, {b.ci64(0)}, check_t,
              {b.ci64(0)});
    b.set_block(loop_v);
    const Value i = b.param(loop_v, 0);
    Value v0, v1;
    load_v(i, v0, v1);
    body_fn(vk, out, i, v0, v1, tbl, fb);
    const Value in_next = b.add(i, b.ci64(W));
    b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v, {in_next},
              check_t, {in_next});
  }

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), tail_b, {it0}, done, {});

  b.set_block(tail_b);
  const Value t0 = b.param(tail_b, 0);
  const Value tv0 = pack_tail(p0, t0);
  const Value tv1 = mode.arity == 2 ? pack_tail(p1, t0) : Value{};
  body_fn(vk, tbuf, b.ci64(0), tv0, tv1, tbl, fb);
  const Value rem = b.sub(n, t0);
  b.br(copy_t, {b.ci64(0)});

  b.set_block(copy_t);
  const Value k = b.param(copy_t, 0);
  b.store_idx(b.load_idx(Type::F64, tbuf, k, 3, kOutTag), out, b.add(t0, k), 3,
              kOutTag);
  const Value kn = b.add(k, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, kn, rem), copy_t, {kn}, done, {});

  b.set_block(done);
  b.ret();
  return compile_fn(fn, target, mem, nullptr);
}

template <typename VecBody>
bool build_block_unary(const Target& target, mj::OwnedExecMem& mem, bool fma,
                       VecBody vec_body) {
  auto bw = [&](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value) {
    vec_body(vk, out, i, xv);
  };
  return build_block_kernel(
      target, mem, fma, BlockMode{}, BlockOkFn{}, BlockBodyFn{},
      cb_void<VecKit&, Value, Value, Value, Value, Value, Value>(bw));
}

template <typename VecBody>
bool build_block_binary(const Target& target, mj::OwnedExecMem& mem, bool fma,
                        VecBody vec_body) {
  auto bw = [&](VecKit& vk, Value out, Value i, Value av, Value bv, Value,
                Value) { vec_body(vk, out, i, av, bv); };
  BlockMode mode;
  mode.arity = 2;
  return build_block_kernel(
      target, mem, fma, mode, BlockOkFn{}, BlockBodyFn{},
      cb_void<VecKit&, Value, Value, Value, Value, Value, Value>(bw));
}

template <typename FastOk, typename ColdRecover, typename AliasBody>
bool build_block_ok(const Target& target, mj::OwnedExecMem& mem, bool fma,
                    BlockMode mode, FastOk fast_ok, ColdRecover cold_recover,
                    AliasBody alias_body) {
  mode.has_ok_acc = true;
  return build_block_kernel(
      target, mem, fma, mode,
      cb_ret<Value, VecKit&, Value, Value, Value, Value>(fast_ok),
      cb_void<VecKit&, Value, Value, Value, Value, Value, Value>(cold_recover),
      cb_void<VecKit&, Value, Value, Value, Value, Value, Value>(alias_body));
}

template <typename EmitLane, typename InitCold = std::nullptr_t>
void emit_cold_lanes_core(VecKit& vk, Value ok, EmitLane&& emit_lane,
                          InitCold&& init_cold = nullptr) {
  auto& b = vk.b;
  const Block cold = b.block();
  const Block cont = b.block();
  b.set_cold(cold);
  b.br_cond(b.all(ok), cont, {}, cold, {});

  b.set_block(cold);
  if constexpr (!std::is_same_v<std::decay_t<InitCold>, std::nullptr_t>)
    init_cold();
  for (int lane = 0; lane < vk.W; ++lane) {
    const Value lane_ok = b.extract(b.bitcast(ok, Type::I64V), lane);
    const Block fix = b.block();
    const Block next = b.block();
    b.br_cond(b.cmp(Cond::Eq, lane_ok, b.ci64(0)), fix, {}, next, {});
    b.set_block(fix);
    emit_lane(lane);
    b.br(next);
    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

void emit_cold_lanes_libm2(VecKit& vk, Value out, Value i, Value av, Value bv,
                           Value ok, const void* fn_ptr) {
  emit_cold_lanes_core(vk, ok, [&](int lane) {
    auto& b = vk.b;
    const Value y = b.call(fn_ptr, kSigLibmBinary,
                           {b.extract(av, lane), b.extract(bv, lane)}, true);
    b.store_idx(y, out, b.add(i, b.ci64(lane)), 3, kOutTag);
  });
}

void emit_cold_lanes_libm(VecKit& vk, Value out, Value i, Value xv, Value ok,
                          const void* fn_ptr) {
  emit_cold_lanes_core(vk, ok, [&](int lane) {
    auto& b = vk.b;
    const Value y = b.call(fn_ptr, kSigLibmUnary, {b.extract(xv, lane)}, true);
    b.store_idx(y, out, b.add(i, b.ci64(lane)), 3, kOutTag);
  });
}

void emit_cold_lanes_cb(VecKit& vk, Value out, Value i, Value xv, Value ok,
                        Value fb, const void* default_fn) {
  auto& b = vk.b;
  Value use_default{};
  emit_cold_lanes_core(
      vk, ok,
      [&](int lane) {
        const Block def_b = b.block(), cb_b = b.block(),
                    store_b = b.block({Type::F64});
        const Value x = b.extract(xv, lane);
        b.br_cond(use_default, def_b, {}, cb_b, {});
        b.set_block(def_b);
        b.br(store_b, {b.call(default_fn, kSigLibmUnary, {x}, true)});
        b.set_block(cb_b);
        b.br(store_b,
             {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                     kSigCbUnary, {fb, x}, true)});
        b.set_block(store_b);
        b.store_idx(b.param(store_b, 0), out, b.add(i, b.ci64(lane)), 3,
                    kOutTag);
      },
      [&] { use_default = b.cmp(Cond::Eq, fb, b.ci64(0)); });
}

template <typename Fn>
Value emit_masked_stage(Builder& b, Value mask, Value prev, bool blend,
                        Fn&& fn) {
  const Block run_b = b.block();
  const Block after_b = b.block({Type::F64V});
  b.br_cond(b.any(mask), run_b, {}, after_b, {prev});
  b.set_block(run_b);
  const Value v = fn();
  b.br(after_b, {blend ? b.vselect(mask, v, prev) : v});
  b.set_block(after_b);
  return b.param(after_b, 0);
}

template <typename NearFn, typename FarFn>
Value emit_two_way_vec(Builder& b, Value mask, NearFn&& near_fn,
                       FarFn&& far_fn) {
  const Block near_b = b.block(), not_all_near = b.block(), far_b = b.block(),
              mix_b = b.block(), done_b = b.block({Type::F64V});
  b.br_cond(b.all(mask), near_b, {}, not_all_near, {});
  b.set_block(near_b);
  b.br(done_b, {near_fn()});
  b.set_block(not_all_near);
  b.br_cond(b.any(mask), mix_b, {}, far_b, {});
  b.set_block(far_b);
  b.br(done_b, {far_fn()});
  b.set_block(mix_b);
  const Value yn = near_fn(), yf = far_fn();
  b.br(done_b, {b.vselect(mask, yn, yf)});
  b.set_block(done_b);
  return b.param(done_b, 0);
}

bool build_unary_simple(const Target& target, mj::OwnedExecMem& mem, bool fma,
                        bool with_fb, double safe_val,
                        Value (*ok_fn)(Builder&, Value),
                        Value (*fast_fn)(VecKit&, Value), const void* cold_fn) {
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    const Value ok = ok_fn(vk.b, xv);
    const Value xs = vk.b.vselect(ok, xv, vk.vf(safe_val));
    vk.b.store_idx(fast_fn(vk, xs), out, i, 3, kOutTag);
    return ok;
  };
  auto cold_emit = [=](VecKit& vk, Value out, Value i, Value xv, Value ok,
                       Value fb) {
    if (with_fb)
      emit_cold_lanes_cb(vk, out, i, xv, ok, fb, cold_fn);
    else
      emit_cold_lanes_libm(vk, out, i, xv, ok, cold_fn);
  };
  BlockMode mode;
  mode.with_fb = with_fb;
  return build_block_ok(
      target, mem, fma, mode,
      [=](VecKit& vk, Value out, Value i, Value xv, Value) {
        return fast_v(vk, out, i, xv);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value fb) {
        cold_emit(vk, out, i, xv, ok_fn(vk.b, xv), fb);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value fb) {
        cold_emit(vk, out, i, xv, fast_v(vk, out, i, xv), fb);
      });
}

bool build_unary_total(const Target& target, mj::OwnedExecMem& mem, bool fma,
                       Value (*fast_fn)(VecKit&, Value)) {
  return build_block_unary(
      target, mem, fma, [=](VecKit& vk, Value out, Value i, Value xv) {
        vk.b.store_idx(fast_fn(vk, xv), out, i, 3, kOutTag);
      });
}

bool build_unary_hyp(const Target& target, mj::OwnedExecMem& mem,
                     Value (*tiny_fn)(VecKit&, Value),
                     Value (*tab_fn)(VecKit&, Value), const void* cold_fn) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [=](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value ok = b.cmp(Cond::Le, a, vk.vf(bm::kExpTabMaxAbs));
        const Value is_tiny = b.cmp(Cond::Lt, a, vk.vf(bm::kExpm1TinyMax));
        const Value is_mid = b.band(ok, vk.not_m(is_tiny));

        const Block all_mid = b.block(), not_all_mid = b.block(),
                    all_tiny = b.block(), mix = b.block(), cont = b.block();
        b.br_cond(b.all(is_mid), all_mid, {}, not_all_mid, {});
        b.set_block(all_mid);
        b.store_idx(tab_fn(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(not_all_mid);
        b.br_cond(b.all(is_tiny), all_tiny, {}, mix, {});
        b.set_block(all_tiny);
        b.store_idx(tiny_fn(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(mix);
        Value y = emit_masked_stage(b, is_mid, vk.vf(0.0), false, [&] {
          return tab_fn(vk, b.vselect(ok, xv, vk.vf(0.0)));
        });
        y = emit_masked_stage(b, is_tiny, y, true, [&] {
          return tiny_fn(vk, b.vselect(is_tiny, xv, vk.vf(0.0)));
        });
        b.store_idx(y, out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok, cold_fn);
        b.br(cont);
        b.set_block(cont);
      });
}

using TrigRedV = bm::formulas::TrigRed<VecKit>;

bool build_unary_trig(const Target& target, mj::OwnedExecMem& mem,
                      Value (*small_fn)(VecKit&, Value),
                      Value (*fast_fn)(VecKit&, Value, const TrigRedV&, Value),
                      Value (*ok_extra_fn)(VecKit&, const TrigRedV&),
                      const void* cold_fn) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [=](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value small = b.cmp(Cond::Le, b.abs(xv), vk.vf(bm::kTrigPiO4));
        const Block small_b = b.block(), red_b = b.block(), cont = b.block();
        b.br_cond(b.all(small), small_b, {}, red_b, {});
        b.set_block(small_b);
        b.store_idx(small_fn(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(red_b);
        const Value range_ok =
            b.cmp(Cond::Le, b.abs(xv), vk.vf(bm::kTrigFastMax));
        const Value vx = b.vselect(range_ok, xv, vk.vf(0.0));
        const TrigRedV t = bm::formulas::trig_reduce(vk, vx);
        const Value ok =
            b.band(b.band(range_ok, bm::formulas::trig_fast_ok(vk, vx, t)),
                   ok_extra_fn ? ok_extra_fn(vk, t) : vk.all_ones_m());
        b.store_idx(fast_fn(vk, vx, t, ok), out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok, cold_fn);
        b.br(cont);
        b.set_block(cont);
      });
}

// ===========================================================================
// Concrete Tier-1 block kernels
// ===========================================================================

Value ok_exp_abs(Builder& b, Value x) {
  return b.cmp(Cond::Le, b.abs(x), b.splat(b.cf64(bm::kExpNormalMaxAbs)));
}
Value ok_norm_pos(Builder& b, Value x) {
  return b.band(b.cmp(Cond::Ge, x, b.splat(b.cf64(bm::kMinNorm))),
                b.cmp(Cond::Le, x, b.splat(b.cf64(bm::kMaxNorm))));
}
Value ok_log1m(Builder& b, Value x) {
  return b.band(b.cmp(Cond::Ge, x, b.splat(b.cf64(-1.0))),
                b.cmp(Cond::Lt, x, b.splat(b.cf64(1.0))));
}
Value ok_logit(Builder& b, Value x) {
  const Value q = b.div(x, b.sub(b.splat(b.cf64(1.0)), x));
  return ok_norm_pos(b, q);
}

bool build_block_exp(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, bm::BlockMathPolicy::describe(bm::BlockMathOp::Exp).use_fma, false,
      0.0, ok_exp_abs,
      [](VecKit& v, Value x) { return v.exp_tab_no_tail_v(x); },
      reinterpret_cast<const void*>(&cold_exp));
}
bool build_block_log(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, false, false, 1.0, ok_norm_pos,
      [](VecKit& v, Value x) { return v.log_normal_v(x); },
      reinterpret_cast<const void*>(&cold_log));
}
bool build_block_inv_logit(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, true, true, 0.0, ok_exp_abs,
      [](VecKit& v, Value x) { return v.inv_logit_lane_v(x); },
      reinterpret_cast<const void*>(&cold_inv_logit_fallback));
}
bool build_block_log1p_exp(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, true, true, 0.0, ok_exp_abs,
      [](VecKit& v, Value x) { return v.log1p_exp_lane_v(x); },
      reinterpret_cast<const void*>(&cold_log1p_exp_fallback));
}
bool build_block_log1m_unchecked(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, bm::BlockMathPolicy::describe(bm::BlockMathOp::Log1m).use_fma,
      false, 0.0, ok_log1m,
      [](VecKit& v, Value x) { return bm::formulas::log1m_fast(v, x); },
      reinterpret_cast<const void*>(&cold_log1m));
}
bool build_block_logit(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_simple(
      t, m, false, false, 0.5, ok_logit,
      [](VecKit& v, Value x) {
        return v.log_normal_v(v.div(x, v.sub(v.vf(1.0), x)));
      },
      reinterpret_cast<const void*>(&cold_logit));
}
bool build_block_expm1(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_hyp(
      t, m, [](VecKit& v, Value x) { return bm::formulas::expm1_tiny(v, x); },
      [](VecKit& v, Value x) { return bm::formulas::expm1_tab(v, x); },
      reinterpret_cast<const void*>(&cold_expm1));
}
bool build_block_erfc_slope(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_total(
      t, m, bm::BlockMathPolicy::use_fma(),
      [](VecKit& v, Value x) { return bm::formulas::erfc_slope(v, x); });
}
bool build_block_erf_slope(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_total(
      t, m, bm::BlockMathPolicy::use_fma(),
      [](VecKit& v, Value x) { return bm::formulas::erf_slope(v, x); });
}
bool build_block_atan(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_total(
      t, m, bm::BlockMathPolicy::use_fma(),
      [](VecKit& v, Value x) { return bm::formulas::atan_full(v, x); });
}

Value ok_log1p_unit(Builder& b, Value x) {
  return b.band(b.cmp(Cond::Ge, x, b.splat(b.cf64(0.0))),
                b.cmp(Cond::Le, x, b.splat(b.cf64(1.0))));
}

bool build_block_log1p_unchecked(const Target& target, mj::OwnedExecMem& mem) {
  // Use loop-level ok_acc (build_unary_simple) so the hot vector loop has zero
  // per-vector branches, matching build_block_exp / build_block_log.
  return build_unary_simple(
      target, mem,
      bm::BlockMathPolicy::describe(bm::BlockMathOp::Log1p).use_fma, false, 0.0,
      ok_log1p_unit,
      [](VecKit& vk, Value x) {
        const Value r = vk.log1p_unit_v(x);
        return vk.b.vselect(vk.b.cmp(Cond::Eq, x, vk.vf(0.0)), x, r);
      },
      reinterpret_cast<const void*>(&cold_log1p));
}

bool build_block_erfc(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [](VecKit& vk, Value out, Value i, Value xv) {
        const Value is_near =
            vk.b.cmp(Cond::Lt, vk.b.abs(xv), vk.vf(bm::kErfcNearMax));
        vk.b.store_idx(emit_two_way_vec(
                           vk.b, is_near, [&] { return vk.erfc_near_v(xv); },
                           [&] { return vk.erfc_far_v(xv); }),
                       out, i, 3, kOutTag);
      });
}

void emit_lgamma_cold(VecKit& vk, Value out, Value i, Value xv, Value in_dom,
                      Value whole, Value tbl, Value fb) {
  auto& b = vk.b;
  const Value bad_or_whole = b.bor(vk.not_m(in_dom), whole);
  const Block cold = b.block(), cont = b.block();
  b.set_cold(cold);
  b.br_cond(b.any(bad_or_whole), cold, {}, cont, {});
  b.set_block(cold);
  const Value use_default_fb = b.cmp(Cond::Eq, fb, b.ci64(0));
  for (int lane = 0; lane < vk.W; ++lane) {
    const Value bw = b.extract(b.bitcast(bad_or_whole, Type::I64V), lane);
    const Block fix = b.block(), chk_tbl = b.block(), use_tbl = b.block(),
                use_fb = b.block(), def_b = b.block(), cb_b = b.block(),
                store_b = b.block({Type::F64}), next = b.block();
    b.br_cond(b.cmp(Cond::Ne, bw, b.ci64(0)), fix, {}, next, {});
    b.set_block(fix);
    const Value x = b.extract(xv, lane);
    const Value is_w = b.extract(b.bitcast(whole, Type::I64V), lane);
    b.br_cond(b.cmp(Cond::Ne, is_w, b.ci64(0)), chk_tbl, {}, use_fb, {});
    b.set_block(chk_tbl);
    b.br_cond(b.cmp(Cond::Ne, tbl, b.ci64(0)), use_tbl, {}, use_fb, {});
    b.set_block(use_tbl);
    b.br(store_b, {b.load_idx(Type::F64, tbl, b.f64_to_i64(x), 3, kConstTag)});
    b.set_block(use_fb);
    b.br_cond(use_default_fb, def_b, {}, cb_b, {});
    b.set_block(def_b);
    b.br(store_b, {b.call(reinterpret_cast<const void*>(&cold_lgamma),
                          kSigLibmUnary, {x}, true)});
    b.set_block(cb_b);
    b.br(store_b, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                          kSigCbUnary, {fb, x}, true)});
    b.set_block(store_b);
    b.store_idx(b.param(store_b, 0), out, b.add(i, b.ci64(lane)), 3, kOutTag);
    b.br(next);
    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

bool build_block_lgamma(const Target& target, mj::OwnedExecMem& mem) {
  auto masks = [](VecKit& vk, Value xv, Value& in_dom, Value& whole) {
    auto& b = vk.b;
    in_dom = b.band(b.cmp(Cond::Ge, xv, vk.vf(bm::kLgammaLaneMin)),
                    b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
    const Value shift = vk.vf(bm::kRoundShift);
    const Value xr = b.sub(b.add(xv, shift), shift);
    whole = b.band(b.band(b.cmp(Cond::Ge, xv, vk.vf(1.0)),
                          b.cmp(Cond::Lt, xv, vk.vf(512.0))),
                   b.cmp(Cond::Eq, xv, xr));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    Value in_dom, whole;
    masks(vk, xv, in_dom, whole);
    const Value is_small = b.band(in_dom, b.cmp(Cond::Lt, xv, vk.vf(2.0)));
    const Value is_mid = b.band(b.cmp(Cond::Ge, xv, vk.vf(2.0)),
                                b.cmp(Cond::Lt, xv, vk.vf(8.0)));
    const Value is_big = b.band(b.cmp(Cond::Ge, xv, vk.vf(8.0)),
                                b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
    Value y = emit_masked_stage(b, is_small, vk.vf(0.0), false, [&] {
      return vk.lgamma_small_v(b.vselect(is_small, xv, vk.vf(1.5)));
    });
    y = emit_masked_stage(b, is_mid, y, true, [&] {
      return vk.lgamma_mid_v(b.vselect(is_mid, xv, vk.vf(4.5)));
    });
    y = emit_masked_stage(b, is_big, y, true, [&] {
      return vk.lgamma_big_v(b.vselect(is_big, xv, vk.vf(16.0)));
    });
    b.store_idx(y, out, i, 3, kOutTag);
    return b.band(in_dom, vk.not_m(whole));
  };
  BlockMode mode;
  mode.with_tbl = true;
  mode.with_fb = true;
  return build_block_ok(
      target, mem, false, mode,
      [=](VecKit& vk, Value out, Value i, Value xv, Value) {
        return fast_v(vk, out, i, xv);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value tbl,
          Value fb) {
        Value d, w;
        masks(vk, xv, d, w);
        emit_lgamma_cold(vk, out, i, xv, d, w, tbl, fb);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value tbl,
          Value fb) {
        Value d, w;
        masks(vk, xv, d, w);
        (void)fast_v(vk, out, i, xv);
        emit_lgamma_cold(vk, out, i, xv, d, w, tbl, fb);
      });
}

bool build_block_erf(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value is_near = b.cmp(Cond::Lt, a, vk.vf(bm::kErfNearMax));
        const Value is_mid = b.band(b.cmp(Cond::Ge, a, vk.vf(bm::kErfNearMax)),
                                    b.cmp(Cond::Lt, a, vk.vf(bm::kErfOneMax)));
        const Value one = vk.vf(1.0);
        const Block all_near = b.block(), not_near = b.block(),
                    all_mid = b.block(), mix = b.block(), cont = b.block();
        b.br_cond(b.all(is_near), all_near, {}, not_near, {});
        b.set_block(all_near);
        b.store_idx(bm::formulas::erf_near(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(not_near);
        b.br_cond(b.all(is_mid), all_mid, {}, mix, {});
        b.set_block(all_mid);
        b.store_idx(vk.copysign_v(b.sub(one, vk.erfc_far_v(a)), xv), out, i, 3,
                    kOutTag);
        b.br(cont);
        b.set_block(mix);
        const Value far_v =
            b.vselect(b.cmp(Cond::Eq, a, a), vk.copysign_v(one, xv), xv);
        Value y = emit_masked_stage(b, is_near, far_v, true, [&] {
          return bm::formulas::erf_near(vk, b.vselect(is_near, xv, vk.vf(0.0)));
        });
        y = emit_masked_stage(b, is_mid, y, true, [&] {
          return vk.copysign_v(
              b.sub(one, vk.erfc_far_v(b.vselect(is_mid, a, vk.vf(2.0)))), xv);
        });
        b.store_idx(y, out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(cont);
      });
}

bool build_block_digamma(const Target& target, mj::OwnedExecMem& mem) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto ok_v = [](VecKit& vk, Value xv) {
    return vk.b.band(vk.b.cmp(Cond::Gt, xv, vk.vf(0.0)),
                     vk.b.cmp(Cond::Lt, xv, vk.vf(kInf)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value ok = ok_v(vk, xv);
    const Value is_sm = b.band(ok, b.cmp(Cond::Lt, xv, vk.vf(2.0)));
    const Value is_bg = b.band(ok, b.cmp(Cond::Ge, xv, vk.vf(2.0)));
    Value y = emit_masked_stage(b, is_sm, vk.vf(0.0), false, [&] {
      return vk.digamma_small_v(b.vselect(is_sm, xv, vk.vf(1.5)));
    });
    y = emit_masked_stage(b, is_bg, y, true, [&] {
      return vk.digamma_big_v(b.vselect(is_bg, xv, vk.vf(4.0)));
    });
    b.store_idx(y, out, i, 3, kOutTag);
    return ok;
  };
  return build_block_ok(
      target, mem, bm::BlockMathPolicy::use_fma(), BlockMode{},
      [=](VecKit& vk, Value out, Value i, Value xv, Value) {
        return fast_v(vk, out, i, xv);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv),
                             reinterpret_cast<const void*>(&cold_digamma));
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv),
                             reinterpret_cast<const void*>(&cold_digamma));
      });
}

bool build_block_lbeta(const Target& target, mj::OwnedExecMem& mem) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto ok_v = [](VecKit& vk, Value av, Value bv) {
    auto& b = vk.b;
    const Value pos_fin = b.band(b.band(b.cmp(Cond::Gt, av, vk.vf(0.0)),
                                        b.cmp(Cond::Gt, bv, vk.vf(0.0))),
                                 b.band(b.cmp(Cond::Lt, av, vk.vf(kInf)),
                                        b.cmp(Cond::Lt, bv, vk.vf(kInf))));
    const Value lt = b.cmp(Cond::Lt, av, bv);
    const Value x = b.vselect(lt, av, bv), y = b.vselect(lt, bv, av);
    return b.band(pos_fin,
                  b.band(b.cmp(Cond::Lt, b.add(x, y), vk.vf(kInf)),
                         b.cmp(Cond::Ge, x, vk.vf(bm::kLgammaLaneMin))));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value av, Value bv) {
    auto& b = vk.b;
    const Value lt = b.cmp(Cond::Lt, av, bv);
    const Value x = b.vselect(lt, av, bv), y = b.vselect(lt, bv, av);
    const Value ok = ok_v(vk, av, bv), ten = vk.vf(bm::kLbetaStirlingUseful);
    const Value both = b.band(ok, b.cmp(Cond::Ge, x, ten));
    const Value sm_y = b.band(ok, b.cmp(Cond::Lt, y, ten));
    const Value mix =
        b.band(ok, b.band(b.cmp(Cond::Lt, x, ten), b.cmp(Cond::Ge, y, ten)));
    Value ry = emit_masked_stage(b, both, vk.vf(0.0), false, [&] {
      return bm::formulas::lbeta_both_big(vk, b.vselect(both, x, ten),
                                          b.vselect(both, y, ten));
    });
    ry = emit_masked_stage(b, sm_y, ry, true, [&] {
      return bm::formulas::lbeta_small_y(vk, b.vselect(sm_y, x, vk.vf(2.0)),
                                         b.vselect(sm_y, y, vk.vf(3.0)));
    });
    ry = emit_masked_stage(b, mix, ry, true, [&] {
      return bm::formulas::lbeta_mixed(vk, b.vselect(mix, x, vk.vf(2.0)),
                                       b.vselect(mix, y, ten));
    });
    b.store_idx(ry, out, i, 3, kOutTag);
    return ok;
  };
  BlockMode mode;
  mode.arity = 2;
  return build_block_ok(
      target, mem, bm::BlockMathPolicy::use_fma(), mode, fast_v,
      [=](VecKit& vk, Value out, Value i, Value av, Value bv, Value, Value) {
        emit_cold_lanes_libm2(vk, out, i, av, bv, ok_v(vk, av, bv),
                              reinterpret_cast<const void*>(&cold_lbeta));
      },
      [=](VecKit& vk, Value out, Value i, Value av, Value bv, Value, Value) {
        emit_cold_lanes_libm2(vk, out, i, av, bv, fast_v(vk, out, i, av, bv),
                              reinterpret_cast<const void*>(&cold_lbeta));
      });
}

bool build_block_tanh(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value is_tiny = b.cmp(Cond::Lt, a, vk.vf(bm::kExpm1TinyMax));
        const Value is_mid = b.cmp(Cond::Ge, a, vk.vf(bm::kExpm1TinyMax));
        const Block all_mid = b.block(), not_mid = b.block(),
                    all_tiny = b.block(), mix = b.block(), cont = b.block();
        b.br_cond(b.all(is_mid), all_mid, {}, not_mid, {});
        b.set_block(all_mid);
        b.store_idx(bm::formulas::tanh_tab(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(not_mid);
        b.br_cond(b.all(is_tiny), all_tiny, {}, mix, {});
        b.set_block(all_tiny);
        b.store_idx(bm::formulas::tanh_tiny(vk, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(mix);
        const Value nn = b.cmp(Cond::Eq, a, a);
        const Value rv = b.vselect(
            is_tiny, bm::formulas::tanh_tiny(vk, xv),
            bm::formulas::tanh_tab(vk, b.vselect(nn, xv, vk.vf(0.0))));
        b.store_idx(b.vselect(nn, rv, xv), out, i, 3, kOutTag);
        b.br(cont);
        b.set_block(cont);
      });
}

bool build_block_tanh_slope(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    const Value ax = vk.b.abs(xv);
    return vk.b.bor(vk.b.cmp(Cond::Le, ax, vk.vf(350.0)),
                    vk.b.cmp(Cond::Ge, ax, vk.vf(356.0)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    const Value ax = vk.b.abs(xv);
    const Value n_ok = vk.b.cmp(Cond::Le, ax, vk.vf(350.0));
    const Value sat = vk.b.cmp(Cond::Ge, ax, vk.vf(356.0));
    const Value y = vk.b.vselect(
        sat, vk.vf(0.0),
        bm::formulas::tanh_slope(vk, vk.b.vselect(n_ok, xv, vk.vf(0.0))));
    vk.b.store_idx(y, out, i, 3, kOutTag);
    return vk.b.bor(n_ok, sat);
  };
  const void* cold_fn = reinterpret_cast<const void*>(&cold_tanh_slope);
  return build_block_ok(
      target, mem, bm::BlockMathPolicy::use_fma(), BlockMode{},
      [=](VecKit& vk, Value out, Value i, Value xv, Value) {
        return fast_v(vk, out, i, xv);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv), cold_fn);
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value, Value, Value) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv), cold_fn);
      });
}

bool build_block_pow(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_binary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [](VecKit& vk, Value out, Value i, Value av, Value bv) {
        Value ok;
        vk.b.store_idx(vk.pow_fast_v(av, bv, ok), out, i, 3, kOutTag);
        emit_cold_lanes_libm2(vk, out, i, av, bv, ok,
                              reinterpret_cast<const void*>(&cold_pow));
      });
}

bool build_block_phi(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, bm::BlockMathPolicy::use_fma(),
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value arg = b.mul(vk.vf(-bm::kPhiInvSqrtTwo), xv);
        const Value is_near =
            b.cmp(Cond::Lt, b.abs(arg), vk.vf(bm::kErfcNearMax));
        const Value y0 = b.mul(
            vk.vf(0.5), emit_two_way_vec(
                            b, is_near, [&] { return vk.erfc_near_v(arg); },
                            [&] { return vk.erfc_far_v(arg); }));
        const Value y = b.vselect(
            b.cmp(Cond::Lt, xv, vk.vf(bm::kPhiUnderflowX)), vk.vf(0.0),
            b.vselect(b.cmp(Cond::Gt, xv, vk.vf(bm::kPhiOverflowX)), vk.vf(1.0),
                      y0));
        b.store_idx(y, out, i, 3, kOutTag);
      });
}

bool build_block_sin(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_trig(
      t, m,
      [](VecKit& o, Value r) {
        const Value r2 = o.mul(r, r);
        const Value sv =
            bm::formulas::sin_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
        return o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r, sv);
      },
      [](VecKit& o, Value vx, const TrigRedV& tr, Value) {
        return bm::formulas::sin_fast(o, vx, tr);
      },
      nullptr, reinterpret_cast<const void*>(&cold_sin));
}
bool build_block_cos(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_trig(
      t, m,
      [](VecKit& o, Value r) {
        const Value r2 = o.mul(r, r);
        return bm::formulas::cos_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
      },
      [](VecKit& o, Value, const TrigRedV& tr, Value) {
        return bm::formulas::cos_fast(o, tr);
      },
      nullptr, reinterpret_cast<const void*>(&cold_cos));
}
bool build_block_cos_slope(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_trig(
      t, m,
      [](VecKit& o, Value r) {
        const Value r2 = o.mul(r, r);
        const Value sv =
            bm::formulas::sin_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
        return o.neg(
            o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r, sv));
      },
      [](VecKit& o, Value vx, const TrigRedV& tr, Value) {
        return o.neg(bm::formulas::sin_fast(o, vx, tr));
      },
      nullptr, reinterpret_cast<const void*>(&cold_cos_slope));
}
bool build_block_tan(const Target& t, mj::OwnedExecMem& m) {
  return build_unary_trig(
      t, m,
      [](VecKit& o, Value r) {
        const Value r2 = o.mul(r, r), r4 = o.mul(r2, r2);
        const Value sv = bm::formulas::sin_estrin(o, r, r2, r4, o.f(0.0));
        const Value cv = bm::formulas::cos_estrin(o, r, r2, r4, o.f(0.0));
        return o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r,
                     o.div(sv, cv));
      },
      [](VecKit& o, Value vx, const TrigRedV& tr, Value ok) {
        const Value z = o.f(0.0);
        const TrigRedV ts{o.sel(ok, tr.r_hi, z), o.sel(ok, tr.r_lo, z),
                          o.sel(ok, tr.p2_abs, z),
                          o.f_to_i(o.sel(ok, o.i_to_f(tr.q), z))};
        return bm::formulas::tan_fast(o, o.sel(ok, vx, z), ts);
      },
      [](VecKit& o, const TrigRedV& tr) {
        return o.lnot(o.band_m(o.cmp_ne_i(o.band(tr.q, o.i(1)), o.i(0)),
                               o.cmp_lt(o.abs(tr.r_hi), o.f(1e-6))));
      },
      reinterpret_cast<const void*>(&cold_tan));
}

bool build_block_atan2(const Target& target, mj::OwnedExecMem& mem) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto ok_v = [](VecKit& vk, Value y, Value x) {
    auto& b = vk.b;
    const Value z = vk.vf(0.0), inf = vk.vf(kInf);
    const Value ay = b.abs(y), ax = b.abs(x);
    return b.band(b.band(b.cmp(Cond::Gt, ay, z), b.cmp(Cond::Gt, ax, z)),
                  b.band(b.cmp(Cond::Lt, ay, inf), b.cmp(Cond::Lt, ax, inf)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value yv, Value xv) {
    const Value ok = ok_v(vk, yv, xv);
    vk.b.store_idx(
        bm::formulas::atan2_fast(vk, vk.b.vselect(ok, yv, vk.vf(1.0)),
                                 vk.b.vselect(ok, xv, vk.vf(1.0))),
        out, i, 3, kOutTag);
    return ok;
  };
  BlockMode mode;
  mode.arity = 2;
  return build_block_ok(
      target, mem, bm::BlockMathPolicy::use_fma(), mode, fast_v,
      [=](VecKit& vk, Value out, Value i, Value yv, Value xv, Value, Value) {
        emit_cold_lanes_libm2(vk, out, i, yv, xv, ok_v(vk, yv, xv),
                              reinterpret_cast<const void*>(&cold_atan2));
      },
      [=](VecKit& vk, Value out, Value i, Value yv, Value xv, Value, Value) {
        emit_cold_lanes_libm2(vk, out, i, yv, xv, fast_v(vk, out, i, yv, xv),
                              reinterpret_cast<const void*>(&cold_atan2));
      });
}

#undef STANLI_T1_NOINLINE

// ===========================================================================
// Lazy per-op compilation & strictly fork-safe initialization
// ===========================================================================

struct KernelSpec {
  bool (*build)(const Target&, mj::OwnedExecMem&);
  void (*bind)(Kernels&, uintptr_t);
};

#define STANLI_TIER1_SPEC(field, ty)                        \
  KernelSpec{&build_##field, [](Kernels& t, uintptr_t fn) { \
               t.field = reinterpret_cast<ty>(fn);          \
             }},

constexpr KernelSpec kTier1Specs[kNumOps] = {
    STANLI_TIER1_OPS(STANLI_TIER1_SPEC)};
#undef STANLI_TIER1_SPEC

struct DispatchMeta {
  int lanes = 0;
  bool has_fma = false;
  bool dispatch_ok = false;
  uint64_t epoch = 0;
};

struct Tier1OpSlot {
  mj::OwnedExecMem mem;
#if STANLI_JIT_TIER1_DISPATCH
  detail::DispatchSlot slot{};
#else
  uintptr_t fn = 0;
  uint64_t epoch = 0;
#endif

  Tier1OpSlot() = default;
  Tier1OpSlot(const Tier1OpSlot&) = delete;
  Tier1OpSlot& operator=(const Tier1OpSlot&) = delete;
};

mj::OnceCache<DispatchMeta> g_meta_cache;
mj::OnceCache<Tier1OpSlot> g_op_caches[kNumOps];
mj::OnceCache<Kernels> g_table_cache;
std::atomic<uint64_t> g_env_cache{0};

bool env_disabled(uint64_t epoch) noexcept {
  return jit_env::subsystem_disabled(
      g_env_cache, epoch, "STANLI_DISABLE_JIT_TIER1", "STANLI_NO_JIT_TIER1");
}

bool should_dispatch_for(int lanes, bool has_fma) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  return lanes > 2 || (has_fma && !kAotHasFma);
#else
  (void)lanes;
  (void)has_fma;
  return false;
#endif
}

inline void store_op_disabled(size_t idx, uint64_t epoch) noexcept {
#if STANLI_JIT_TIER1_DISPATCH
  detail::g_op_epoch[idx].store(epoch, std::memory_order_release);
  detail::g_op_ptr[idx].store(detail::kDispatchDisabled,
                              std::memory_order_release);
#else
  (void)idx;
  (void)epoch;
#endif
}

inline void store_op_ready(size_t idx, const Tier1OpSlot* s) noexcept {
#if STANLI_JIT_TIER1_DISPATCH
  detail::g_op_ptr[idx].store(reinterpret_cast<uintptr_t>(&s->slot),
                              std::memory_order_release);
#else
  (void)idx;
  (void)s;
#endif
}

const DispatchMeta* get_meta() noexcept {
  if (const DispatchMeta* fast = g_meta_cache.get_fast()) return fast;
  return g_meta_cache.get_or_init([](uint64_t epoch, DispatchMeta& m) -> bool {
    try {
      if (env_disabled(epoch)) return false;
      const Target target = Target::host();
      if (target.isa == mj::Isa::Wasm || !mj::host_can_run(target) ||
          !mj::install_supported()) {
        return false;
      }
      m.lanes = target.lanes;
      m.has_fma = target.has_fma;
      m.dispatch_ok = should_dispatch_for(target.lanes, target.has_fma);
      m.epoch = epoch;
      return true;
    } catch (...) {
      return false;
    }
  });
}

const Tier1OpSlot* get_op_slot(size_t idx, bool for_dispatch) noexcept {
  if (idx >= kNumOps) return nullptr;
  const DispatchMeta* meta = get_meta();
  if (!meta) {
    store_op_disabled(idx, mj::fork_epoch());
    return nullptr;
  }
  if (for_dispatch && !meta->dispatch_ok) {
    store_op_disabled(idx, meta->epoch);
    return nullptr;
  }
  if (const Tier1OpSlot* fast = g_op_caches[idx].get_fast()) {
    if (for_dispatch) store_op_ready(idx, fast);
    return fast;
  }
  const Tier1OpSlot* compiled =
      g_op_caches[idx].get_or_init([idx](uint64_t epoch, Tier1OpSlot& s) {
        try {
          if (env_disabled(epoch)) return false;
          const Target target = Target::host();
          if (target.isa == mj::Isa::Wasm || !mj::host_can_run(target) ||
              !mj::install_supported()) {
            return false;
          }
          if (!kTier1Specs[idx].build(target, s.mem)) return false;
          const uintptr_t entry = reinterpret_cast<uintptr_t>(s.mem.entry());
          if (!entry) return false;
#if STANLI_JIT_TIER1_DISPATCH
          s.slot.fn = entry;
          s.slot.epoch = epoch;
#else
          s.fn = entry;
          s.epoch = epoch;
#endif
          return true;
        } catch (...) {
          return false;
        }
      });
  if (!compiled) {
    store_op_disabled(idx, mj::fork_epoch());
    return nullptr;
  }
  if (meta->dispatch_ok) {
    store_op_ready(idx, compiled);
  } else {
    store_op_disabled(idx, meta->epoch);
    if (for_dispatch) return nullptr;
  }
  return compiled;
}

const Kernels* get_table() noexcept {
  if (const Kernels* fast = g_table_cache.get_fast()) return fast;
  const DispatchMeta* meta = get_meta();
  if (!meta) return nullptr;
  return g_table_cache.get_or_init([](uint64_t epoch, Kernels& t) -> bool {
    try {
      if (env_disabled(epoch)) return false;
      t.epoch = epoch;
      for (size_t i = 0; i < kNumOps; ++i) {
        const Tier1OpSlot* s = get_op_slot(i, /*for_dispatch=*/false);
        if (!s) return false;
#if STANLI_JIT_TIER1_DISPATCH
        kTier1Specs[i].bind(t, s->slot.fn);
#else
        kTier1Specs[i].bind(t, s->fn);
#endif
      }
      return true;
    } catch (...) {
      return false;
    }
  });
}

}  // namespace

namespace detail {

const Kernels* kernels_impl() noexcept { return get_table(); }

uint64_t dispatch_epoch_impl() noexcept {
  const DispatchMeta* meta = get_meta();
  return (meta && meta->dispatch_ok) ? meta->epoch : 0;
}

size_t compiled_count_impl() noexcept {
  size_t count = 0;
  for (size_t i = 0; i < kNumOps; ++i) {
    if (g_op_caches[i].get_fast() != nullptr) ++count;
  }
  return count;
}

#if STANLI_JIT_TIER1_DISPATCH
uintptr_t init_op_slow(Op op, bool for_dispatch) noexcept {
  const Tier1OpSlot* s = get_op_slot(static_cast<size_t>(op), for_dispatch);
  return s ? s->slot.fn : 0;
}
#endif

int target_lanes_impl() noexcept {
  const DispatchMeta* meta = get_meta();
  return meta ? meta->lanes : 0;
}

bool target_has_fma_impl() noexcept {
  const DispatchMeta* meta = get_meta();
  return meta ? meta->has_fma : false;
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
uint64_t dispatch_epoch_impl() noexcept { return 0; }
size_t compiled_count_impl() noexcept { return 0; }
int target_lanes_impl() noexcept { return 0; }
bool target_has_fma_impl() noexcept { return false; }
#if STANLI_JIT_TIER1_DISPATCH
namespace {
std::atomic<uint64_t> g_stub_epoch{1};
}  // namespace
std::atomic<uintptr_t> g_op_ptr[kNumOps];
std::atomic<uint64_t> g_op_epoch[kNumOps];
const std::atomic<uint64_t>* const g_live_epoch_ptr = &g_stub_epoch;
uintptr_t init_op_slow(Op, bool) noexcept { return 0; }
#endif
}  // namespace detail
}  // namespace jit_tier1
}  // namespace stanli
#endif

#endif  // STANLI_JIT_TIER1_IMPL
