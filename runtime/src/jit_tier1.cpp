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

// Vector arithmetic helpers over veclift::Builder.
struct VecKit {
  Builder& b;
  bool use_fma;
  int W;

  VecKit(Builder& builder, const Target& target, bool fma)
      : b(builder), use_fma(fma && target.has_fma), W(target.lanes) {}

  Value vf(double v) { return b.splat(b.cf64(v)); }
  Value vi(int64_t v) { return b.splat(b.ci64(v)); }

  Value madd(Value a, Value c, Value d) {
    return use_fma ? b.fma(a, c, d) : b.add(b.mul(a, c), d);
  }

  // Canonical Layer 2 polymorphic math emitters (F64V, width W).
  Value exp_normal_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).exp_normal(x);
  }
  Value log_normal_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, /*fma=*/false).log_normal(x);
  }
  Value log1p_unit_v(Value u) {
    return mj::math::MathEmitter::vec(b, W, use_fma).log1p_unit(u);
  }
  Value inv_logit_lane_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).inv_logit_lane(x);
  }
  Value log1p_exp_lane_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).log1p_exp_lane(x);
  }
  Value erfc_near_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).erfc_near(x);
  }
  Value erfc_far_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).erfc_far(x, kConstTag);
  }
  Value lgamma_small_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, /*fma=*/false).lgamma_small(x);
  }
  Value lgamma_mid_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, /*fma=*/false).lgamma_mid(x);
  }
  Value lgamma_big_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, /*fma=*/false).lgamma_big(x);
  }
  Value lgamma_pos_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, /*fma=*/false).lgamma_pos(x);
  }
  Value digamma_small_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).digamma_small(x);
  }
  Value digamma_big_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).digamma_big(x);
  }
  Value pow_fast_v(Value x, Value y, Value& out_ok) {
    return mj::math::MathEmitter::vec(b, W, use_fma)
        .pow_fast(x, y, out_ok, kConstTag);
  }
  Value exp_tab_dd_v(Value hi, Value lo, int bias) {
    return mj::math::MathEmitter::vec(b, W, use_fma)
        .exp_tab_dd(hi, lo, bias, kConstTag);
  }
  Value exp_tab_v(Value x) {
    return mj::math::MathEmitter::vec(b, W, use_fma).exp_tab(x, kConstTag);
  }
  void exp_tab_parts_v(Value x, Value& out_s, Value& out_p) {
    const Value tab_ptr = b.ci64(static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)));
    mj::math::MathEmitter::vec(b, W, use_fma)
        .exp_tab_parts(x, tab_ptr, kConstTag, out_s, out_p);
  }
  Value unfused_madd(Value a, Value c, Value d) {
    return b.add(b.mul(a, c), d);
  }
  Value all_ones_m() { return b.bitcast(vi(-1), Type::MV); }
  Value not_m(Value m) { return b.bxor(m, all_ones_m()); }
  Value copysign_v(Value mag, Value sgn) {
    const Value mb = b.band(b.bitcast(mag, Type::I64V),
                            vi(static_cast<int64_t>(0x7FFFFFFFFFFFFFFFULL)));
    const Value sb = b.band(b.bitcast(sgn, Type::I64V),
                            vi(static_cast<int64_t>(0x8000000000000000ULL)));
    return b.bitcast(b.bor(mb, sb), Type::F64V);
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

// Shared loop skeleton for unary block kernels (handles exact in-place in==out
// because inputs are loaded into vector registers before any stores).
STANLI_T1_NOINLINE bool build_block_unary_core(
    const Target& target, mj::OwnedExecMem& mem, bool fma, bool with_fb,
    CbVoid<VecKit&, Value, Value, Value, Value> vec_body,
    CbVoid<VecKit&, Value, Value, Value, Value> scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  const Sig sig =
      with_fb ? Sig{Type::Void,
                    {Type::I64, Type::I64, Type::I32, Type::I64},
                    0b0011}
              : Sig{Type::Void, {Type::I64, Type::I64, Type::I32}, 0b011};
  Builder b(fn, W, sig);
  VecKit vk(b, target, fma);
  const Value in = b.arg(0);
  const Value out = b.arg(1);
  const Value n = b.sext(b.arg(2));
  const Value fb = with_fb ? b.arg(3) : Value{};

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

template <typename VecBody, typename ScalarBody>
bool build_block_unary(const Target& target, mj::OwnedExecMem& mem, bool fma,
                       VecBody vec_body, ScalarBody scalar_body) {
  auto vw = [&](VecKit& vk, Value out, Value i, Value xv, Value) {
    vec_body(vk, out, i, xv);
  };
  auto sw = [&](VecKit& vk, Value out, Value it, Value xs, Value) {
    scalar_body(vk, out, it, xs);
  };
  return build_block_unary_core(
      target, mem, fma, /*with_fb=*/false,
      cb_void<VecKit&, Value, Value, Value, Value>(vw),
      cb_void<VecKit&, Value, Value, Value, Value>(sw));
}

// Same skeleton with a caller-supplied scalar fallback pointer arg(3).
template <typename VecBody, typename ScalarBody>
bool build_block_unary_fb(const Target& target, mj::OwnedExecMem& mem, bool fma,
                          VecBody vec_body, ScalarBody scalar_body) {
  return build_block_unary_core(
      target, mem, fma, /*with_fb=*/true,
      cb_void<VecKit&, Value, Value, Value, Value>(vec_body),
      cb_void<VecKit&, Value, Value, Value, Value>(scalar_body));
}

const Sig kSigLibmUnary{Type::F64, {Type::F64}};
const Sig kSigLibmBinary{Type::F64, {Type::F64, Type::F64}};
const Sig kSigCbUnary{Type::F64, {Type::I64, Type::F64}};

// Shared loop skeleton for binary block kernels (handles exact in-place
// a==out or b==out because inputs are loaded before stores).
STANLI_T1_NOINLINE bool build_block_binary_impl(
    const Target& target, mj::OwnedExecMem& mem, bool fma,
    CbVoid<VecKit&, Value, Value, Value, Value> vec_body,
    CbVoid<VecKit&, Value, Value, Value, Value> scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(
      fn, W,
      Sig{Type::Void, {Type::I64, Type::I64, Type::I64, Type::I32}, 0b0111});
  VecKit vk(b, target, fma);
  const Value pa = b.arg(0);
  const Value pb = b.arg(1);
  const Value out = b.arg(2);
  const Value n = b.sext(b.arg(3));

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
  const Value av = b.load_idx(Type::F64V, pa, i, 3, kInTag);
  const Value bv = b.load_idx(Type::F64V, pb, i, 3, kInTag);
  vec_body(vk, out, i, av, bv);
  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_v, {in_next},
            check_t, {in_next});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value as = b.load_idx(Type::F64, pa, it, 3, kInTag);
  const Value bs = b.load_idx(Type::F64, pb, it, 3, kInTag);
  scalar_body(vk, out, it, as, bs);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

template <typename VecBody, typename ScalarBody>
bool build_block_binary(const Target& target, mj::OwnedExecMem& mem, bool fma,
                        VecBody vec_body, ScalarBody scalar_body) {
  return build_block_binary_impl(
      target, mem, fma, cb_void<VecKit&, Value, Value, Value, Value>(vec_body),
      cb_void<VecKit&, Value, Value, Value, Value>(scalar_body));
}

void emit_cold_lanes_libm2(VecKit& vk, Value out, Value i, Value av, Value bv,
                           Value ok, const void* fn_ptr) {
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
    const Value a = b.extract(av, lane);
    const Value bv_l = b.extract(bv, lane);
    const Value y = b.call(fn_ptr, kSigLibmBinary, {a, bv_l}, /*nomem=*/true);
    b.store_idx(y, out, b.add(i, b.ci64(lane)), 3, kOutTag);
    b.br(next);
    b.set_block(next);
  }
  b.br(cont);
  b.set_block(cont);
}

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

STANLI_T1_NOINLINE void emit_scalar_tail_libm_impl(
    VecKit& vk, Value out, Value it, Value xs,
    CbRet<Value, Builder&, Value> ok_fn, CbRet<Value, VecKit&, Value> fast_fn,
    const void* cold_fn, bool mark_cold) {
  auto& b = vk.b;
  const Value ok = ok_fn(b, xs);
  const Block fast = b.block();
  const Block cold = b.block();
  const Block cont = b.block({Type::F64});
  if (mark_cold) b.set_cold(cold);
  b.br_cond(ok, fast, {}, cold, {});
  b.set_block(fast);
  b.br(cont, {fast_fn(vk, xs)});
  b.set_block(cold);
  b.br(cont, {b.call(cold_fn, kSigLibmUnary, {xs}, /*nomem=*/true)});
  b.set_block(cont);
  b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
}

template <typename OkFn, typename FastFn>
void emit_scalar_tail_libm(VecKit& vk, Value out, Value it, Value xs,
                           OkFn ok_fn, FastFn fast_fn, const void* cold_fn,
                           bool mark_cold = true) {
  emit_scalar_tail_libm_impl(
      vk, out, it, xs, cb_ret<Value, Builder&, Value>(ok_fn),
      cb_ret<Value, VecKit&, Value>(fast_fn), cold_fn, mark_cold);
}

STANLI_T1_NOINLINE void emit_scalar_tail_cb_impl(
    VecKit& vk, Value out, Value it, Value xs, Value fb,
    CbRet<Value, Builder&, Value> ok_fn, CbRet<Value, VecKit&, Value> fast_fn,
    const void* default_fn) {
  auto& b = vk.b;
  const Value ok = ok_fn(b, xs);
  const Block fast = b.block();
  const Block cold = b.block();
  const Block def_b = b.block();
  const Block cb_b = b.block();
  const Block cont = b.block({Type::F64});
  b.set_cold(cold);
  b.br_cond(ok, fast, {}, cold, {});
  b.set_block(fast);
  b.br(cont, {fast_fn(vk, xs)});
  b.set_block(cold);
  b.br_cond(b.cmp(Cond::Eq, fb, b.ci64(0)), def_b, {}, cb_b, {});
  b.set_block(def_b);
  b.br(cont, {b.call(default_fn, kSigLibmUnary, {xs}, /*nomem=*/true)});
  b.set_block(cb_b);
  b.br(cont, {b.call(reinterpret_cast<const void*>(&call_fallback_unary),
                     kSigCbUnary, {fb, xs}, /*nomem=*/true)});
  b.set_block(cont);
  b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
}

template <typename OkFn, typename FastFn>
void emit_scalar_tail_cb(VecKit& vk, Value out, Value it, Value xs, Value fb,
                         OkFn ok_fn, FastFn fast_fn, const void* default_fn) {
  emit_scalar_tail_cb_impl(vk, out, it, xs, fb,
                           cb_ret<Value, Builder&, Value>(ok_fn),
                           cb_ret<Value, VecKit&, Value>(fast_fn), default_fn);
}

// Overflow-safe check that two byte-length-`nb` slices [p1, p1+nb) and
// [p2, p2+nb) do not overlap (handles exact aliasing and partial overlap).
inline Value no_overlap_bytes(Builder& b, Value p1, Value p2, Value nb) {
  return b.band(b.cmp(Cond::Uge, b.sub(p1, p2), nb),
                b.cmp(Cond::Uge, b.sub(p2, p1), nb));
}

// Shared loop skeleton for unary block kernels whose vector body computes an
// `ok` mask: when `in` and `out` do not overlap, accumulates one loop-level
// `ok_acc` mask (zero cold branches inside the hot SIMD loop) and runs a cold
// recovery pass once after the loop if any lane failed. Overlapping calls keep
// the exact per-vector fallback loop.
STANLI_T1_NOINLINE bool build_block_unary_ok_core(
    const Target& target, mj::OwnedExecMem& mem, bool fma, bool with_fb,
    CbRet<Value, VecKit&, Value, Value, Value> fast_ok_body,
    CbVoid<VecKit&, Value, Value, Value, Value> cold_recover,
    CbVoid<VecKit&, Value, Value, Value, Value> alias_body,
    CbVoid<VecKit&, Value, Value, Value, Value> scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  const Sig sig =
      with_fb ? Sig{Type::Void,
                    {Type::I64, Type::I64, Type::I32, Type::I64},
                    0b0011}
              : Sig{Type::Void, {Type::I64, Type::I64, Type::I32}, 0b011};
  Builder b(fn, W, sig);
  VecKit vk(b, target, fma);
  const Value in = b.arg(0);
  const Value out = b.arg(1);
  const Value n = b.sext(b.arg(2));
  const Value fb = with_fb ? b.arg(3) : Value{};

  const Block check_v = b.block();
  const Block pick_fast = b.block();
  const Block loop_fast = b.block({Type::I64, Type::MV});
  const Block check_ok = b.block({Type::I64, Type::MV});
  const Block recover_loop = b.block({Type::I64});
  const Block loop_alias = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), pick_fast, {}, check_t, {b.ci64(0)});

  b.set_block(pick_fast);
  const Value nb = b.shl(n, b.ci64(3));
  b.br_cond(no_overlap_bytes(b, in, out, nb), loop_fast,
            {b.ci64(0), vk.all_ones_m()}, loop_alias, {b.ci64(0)});

  b.set_block(loop_fast);
  const Value i = b.param(loop_fast, 0);
  const Value ok_acc = b.param(loop_fast, 1);
  const Value xv = b.load_idx(Type::F64V, in, i, 3, kInTag);
  const Value ok = fast_ok_body(vk, out, i, xv);
  const Value ok_next = b.band(ok_acc, ok);
  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_fast,
            {in_next, ok_next}, check_ok, {in_next, ok_next});

  b.set_block(check_ok);
  const Value n_vec = b.param(check_ok, 0);
  const Value final_ok = b.param(check_ok, 1);
  b.set_cold(recover_loop);
  b.br_cond(b.all(final_ok), check_t, {n_vec}, recover_loop, {b.ci64(0)});

  b.set_block(recover_loop);
  const Value ri = b.param(recover_loop, 0);
  const Value rxv = b.load_idx(Type::F64V, in, ri, 3, kInTag);
  cold_recover(vk, out, ri, rxv, fb);
  const Value ri_next = b.add(ri, b.ci64(W));
  b.br_cond(b.cmp(Cond::Lt, ri_next, n_vec), recover_loop, {ri_next}, check_t,
            {n_vec});

  b.set_block(loop_alias);
  const Value ai = b.param(loop_alias, 0);
  const Value axv = b.load_idx(Type::F64V, in, ai, 3, kInTag);
  alias_body(vk, out, ai, axv, fb);
  const Value ai_next = b.add(ai, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(ai_next, b.ci64(W)), n), loop_alias,
            {ai_next}, check_t, {ai_next});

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

template <typename FastOkBody, typename ColdRecoverFn, typename AliasBody,
          typename ScalarBody>
bool build_block_unary_ok(const Target& target, mj::OwnedExecMem& mem, bool fma,
                          FastOkBody fast_ok_body, ColdRecoverFn cold_recover,
                          AliasBody alias_body, ScalarBody scalar_body) {
  auto cw = [&](VecKit& vk, Value out, Value i, Value xv, Value) {
    cold_recover(vk, out, i, xv);
  };
  auto aw = [&](VecKit& vk, Value out, Value i, Value xv, Value) {
    alias_body(vk, out, i, xv);
  };
  auto sw = [&](VecKit& vk, Value out, Value it, Value xs, Value) {
    scalar_body(vk, out, it, xs);
  };
  return build_block_unary_ok_core(
      target, mem, fma, /*with_fb=*/false,
      cb_ret<Value, VecKit&, Value, Value, Value>(fast_ok_body),
      cb_void<VecKit&, Value, Value, Value, Value>(cw),
      cb_void<VecKit&, Value, Value, Value, Value>(aw),
      cb_void<VecKit&, Value, Value, Value, Value>(sw));
}

// Same chunk/loop-level `ok_acc` skeleton with scalar fallback pointer arg(3).
template <typename FastOkBody, typename ColdRecoverFn, typename AliasBody,
          typename ScalarBody>
bool build_block_unary_fb_ok(const Target& target, mj::OwnedExecMem& mem,
                             bool fma, FastOkBody fast_ok_body,
                             ColdRecoverFn cold_recover, AliasBody alias_body,
                             ScalarBody scalar_body) {
  return build_block_unary_ok_core(
      target, mem, fma, /*with_fb=*/true,
      cb_ret<Value, VecKit&, Value, Value, Value>(fast_ok_body),
      cb_void<VecKit&, Value, Value, Value, Value>(cold_recover),
      cb_void<VecKit&, Value, Value, Value, Value>(alias_body),
      cb_void<VecKit&, Value, Value, Value, Value>(scalar_body));
}

// Same chunk/loop-level `ok_acc` skeleton for binary block kernels.
STANLI_T1_NOINLINE bool build_block_binary_ok_impl(
    const Target& target, mj::OwnedExecMem& mem, bool fma,
    CbRet<Value, VecKit&, Value, Value, Value, Value> fast_ok_body,
    CbVoid<VecKit&, Value, Value, Value, Value> cold_recover,
    CbVoid<VecKit&, Value, Value, Value, Value> alias_body,
    CbVoid<VecKit&, Value, Value, Value, Value> scalar_body) {
  const int W = target.lanes;
  mj::Function fn;
  Builder b(
      fn, W,
      Sig{Type::Void, {Type::I64, Type::I64, Type::I64, Type::I32}, 0b0111});
  VecKit vk(b, target, fma);
  const Value pa = b.arg(0);
  const Value pb = b.arg(1);
  const Value out = b.arg(2);
  const Value n = b.sext(b.arg(3));

  const Block check_v = b.block();
  const Block pick_fast = b.block();
  const Block loop_fast = b.block({Type::I64, Type::MV});
  const Block check_ok = b.block({Type::I64, Type::MV});
  const Block recover_loop = b.block({Type::I64});
  const Block loop_alias = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), pick_fast, {}, check_t, {b.ci64(0)});

  b.set_block(pick_fast);
  const Value nb = b.shl(n, b.ci64(3));
  const Value no_ov = b.band(no_overlap_bytes(b, pa, out, nb),
                             no_overlap_bytes(b, pb, out, nb));
  b.br_cond(no_ov, loop_fast, {b.ci64(0), vk.all_ones_m()}, loop_alias,
            {b.ci64(0)});

  b.set_block(loop_fast);
  const Value i = b.param(loop_fast, 0);
  const Value ok_acc = b.param(loop_fast, 1);
  const Value av = b.load_idx(Type::F64V, pa, i, 3, kInTag);
  const Value bv = b.load_idx(Type::F64V, pb, i, 3, kInTag);
  const Value ok = fast_ok_body(vk, out, i, av, bv);
  const Value ok_next = b.band(ok_acc, ok);
  const Value in_next = b.add(i, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(in_next, b.ci64(W)), n), loop_fast,
            {in_next, ok_next}, check_ok, {in_next, ok_next});

  b.set_block(check_ok);
  const Value n_vec = b.param(check_ok, 0);
  const Value final_ok = b.param(check_ok, 1);
  b.set_cold(recover_loop);
  b.br_cond(b.all(final_ok), check_t, {n_vec}, recover_loop, {b.ci64(0)});

  b.set_block(recover_loop);
  const Value ri = b.param(recover_loop, 0);
  const Value rav = b.load_idx(Type::F64V, pa, ri, 3, kInTag);
  const Value rbv = b.load_idx(Type::F64V, pb, ri, 3, kInTag);
  cold_recover(vk, out, ri, rav, rbv);
  const Value ri_next = b.add(ri, b.ci64(W));
  b.br_cond(b.cmp(Cond::Lt, ri_next, n_vec), recover_loop, {ri_next}, check_t,
            {n_vec});

  b.set_block(loop_alias);
  const Value ai = b.param(loop_alias, 0);
  const Value aav = b.load_idx(Type::F64V, pa, ai, 3, kInTag);
  const Value abv = b.load_idx(Type::F64V, pb, ai, 3, kInTag);
  alias_body(vk, out, ai, aav, abv);
  const Value ai_next = b.add(ai, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(ai_next, b.ci64(W)), n), loop_alias,
            {ai_next}, check_t, {ai_next});

  b.set_block(check_t);
  const Value it0 = b.param(check_t, 0);
  b.br_cond(b.cmp(Cond::Lt, it0, n), loop_t, {it0}, done, {});

  b.set_block(loop_t);
  const Value it = b.param(loop_t, 0);
  const Value as = b.load_idx(Type::F64, pa, it, 3, kInTag);
  const Value bs = b.load_idx(Type::F64, pb, it, 3, kInTag);
  scalar_body(vk, out, it, as, bs);
  const Value itn = b.add(it, b.ci64(1));
  b.br_cond(b.cmp(Cond::Lt, itn, n), loop_t, {itn}, done, {});

  b.set_block(done);
  b.ret();

  return compile_fn(fn, target, mem, nullptr);
}

template <typename FastOkBody, typename ColdRecoverFn, typename AliasBody,
          typename ScalarBody>
bool build_block_binary_ok(const Target& target, mj::OwnedExecMem& mem,
                           bool fma, FastOkBody fast_ok_body,
                           ColdRecoverFn cold_recover, AliasBody alias_body,
                           ScalarBody scalar_body) {
  return build_block_binary_ok_impl(
      target, mem, fma,
      cb_ret<Value, VecKit&, Value, Value, Value, Value>(fast_ok_body),
      cb_void<VecKit&, Value, Value, Value, Value>(cold_recover),
      cb_void<VecKit&, Value, Value, Value, Value>(alias_body),
      cb_void<VecKit&, Value, Value, Value, Value>(scalar_body));
}

bool build_block_exp(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    return vk.b.cmp(Cond::Le, vk.b.abs(xv), vk.vf(bm::kExpNormalMaxAbs));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value ok = ok_v(vk, xv);
    const Value xs = b.vselect(ok, xv, vk.vf(0.0));
    b.store_idx(vk.exp_normal_v(xs), out, i, 3, kOutTag);
    return ok;
  };
  auto recover_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv),
                         reinterpret_cast<const void*>(&cold_exp));
  };
  return build_block_unary_ok(
      target, mem, /*fma=*/bm::kBlockMathUseFma, fast_v, recover_v,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv),
                             reinterpret_cast<const void*>(&cold_exp));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        emit_scalar_tail_libm(
            vk, out, it, xs,
            [](Builder& b, Value x) {
              return b.cmp(Cond::Le, b.abs(x), b.cf64(bm::kExpNormalMaxAbs));
            },
            [](VecKit& v, Value x) {
              return v.b.extract(v.exp_normal_v(v.b.splat(x)), 0);
            },
            reinterpret_cast<const void*>(&cold_exp));
      });
}

bool build_block_log(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    auto& b = vk.b;
    return b.band(b.cmp(Cond::Ge, xv, vk.vf(bm::kMinNorm)),
                  b.cmp(Cond::Le, xv, vk.vf(bm::kMaxNorm)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value ok = ok_v(vk, xv);
    const Value xs = b.vselect(ok, xv, vk.vf(1.0));
    b.store_idx(vk.log_normal_v(xs), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_unary_ok(
      target, mem, /*fma=*/false, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv),
                             reinterpret_cast<const void*>(&cold_log));
      },
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv),
                             reinterpret_cast<const void*>(&cold_log));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        emit_scalar_tail_libm(
            vk, out, it, xs,
            [](Builder& b, Value x) {
              return b.band(b.cmp(Cond::Ge, x, b.cf64(bm::kMinNorm)),
                            b.cmp(Cond::Le, x, b.cf64(bm::kMaxNorm)));
            },
            [](VecKit& v, Value x) {
              return v.b.extract(v.log_normal_v(v.b.splat(x)), 0);
            },
            reinterpret_cast<const void*>(&cold_log));
      });
}

bool build_block_log1p_unchecked(const Target& target, mj::OwnedExecMem& mem) {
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
        emit_scalar_tail_libm(
            vk, out, it, xs,
            [](Builder& b, Value x) {
              return b.band(b.cmp(Cond::Ge, x, b.cf64(0.0)),
                            b.cmp(Cond::Le, x, b.cf64(1.0)));
            },
            [](VecKit& v, Value x) {
              auto& b = v.b;
              const Value r = b.extract(v.log1p_unit_v(b.splat(x)), 0);
              return b.select(b.cmp(Cond::Eq, x, b.cf64(0.0)), x, r);
            },
            reinterpret_cast<const void*>(&cold_log1p), /*mark_cold=*/false);
      });
}

bool build_block_inv_logit(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    return vk.b.cmp(Cond::Le, vk.b.abs(xv), vk.vf(bm::kExpNormalMaxAbs));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    const Value ok = ok_v(vk, xv);
    vk.b.store_idx(vk.inv_logit_lane_v(xv), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_unary_fb_ok(
      target, mem, /*fma=*/true, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        emit_cold_lanes_cb(
            vk, out, i, xv, ok_v(vk, xv), fb,
            reinterpret_cast<const void*>(&cold_inv_logit_fallback));
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        emit_cold_lanes_cb(
            vk, out, i, xv, fast_v(vk, out, i, xv), fb,
            reinterpret_cast<const void*>(&cold_inv_logit_fallback));
      },
      [](VecKit& vk, Value out, Value it, Value xs, Value fb) {
        emit_scalar_tail_cb(
            vk, out, it, xs, fb,
            [](Builder& b, Value x) {
              return b.cmp(Cond::Le, b.abs(x), b.cf64(bm::kExpNormalMaxAbs));
            },
            [](VecKit& v, Value x) {
              return v.b.extract(v.inv_logit_lane_v(v.b.splat(x)), 0);
            },
            reinterpret_cast<const void*>(&cold_inv_logit_fallback));
      });
}

bool build_block_log1p_exp(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    return vk.b.cmp(Cond::Le, vk.b.abs(xv), vk.vf(bm::kExpNormalMaxAbs));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value ok = ok_v(vk, xv);
    const Value xs = b.vselect(ok, xv, vk.vf(0.0));
    b.store_idx(vk.log1p_exp_lane_v(xs), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_unary_fb_ok(
      target, mem, /*fma=*/true, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        emit_cold_lanes_cb(
            vk, out, i, xv, ok_v(vk, xv), fb,
            reinterpret_cast<const void*>(&cold_log1p_exp_fallback));
      },
      [=](VecKit& vk, Value out, Value i, Value xv, Value fb) {
        emit_cold_lanes_cb(
            vk, out, i, xv, fast_v(vk, out, i, xv), fb,
            reinterpret_cast<const void*>(&cold_log1p_exp_fallback));
      },
      [](VecKit& vk, Value out, Value it, Value xs, Value fb) {
        emit_scalar_tail_cb(
            vk, out, it, xs, fb,
            [](Builder& b, Value x) {
              return b.cmp(Cond::Le, b.abs(x), b.cf64(bm::kExpNormalMaxAbs));
            },
            [](VecKit& v, Value x) {
              return v.b.extract(v.log1p_exp_lane_v(v.b.splat(x)), 0);
            },
            reinterpret_cast<const void*>(&cold_log1p_exp_fallback));
      });
}

bool build_block_erfc(const Target& target, mj::OwnedExecMem& mem) {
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

bool build_block_lgamma(const Target& target, mj::OwnedExecMem& mem) {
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

  auto lgamma_masks = [&](Value xv, Value& in_dom, Value& whole) {
    in_dom = b.band(b.cmp(Cond::Ge, xv, vk.vf(bm::kLgammaLaneMin)),
                    b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
    const Value shift = vk.vf(bm::kRoundShift);
    const Value xv_rounded = b.sub(b.add(xv, shift), shift);
    whole = b.band(b.band(b.cmp(Cond::Ge, xv, vk.vf(1.0)),
                          b.cmp(Cond::Lt, xv, vk.vf(512.0))),
                   b.cmp(Cond::Eq, xv, xv_rounded));
  };

  auto emit_lgamma_fast = [&](Value i, Value xv, Value in_dom) {
    const Value is_small = b.band(in_dom, b.cmp(Cond::Lt, xv, vk.vf(2.0)));
    const Value is_mid = b.band(b.cmp(Cond::Ge, xv, vk.vf(2.0)),
                                b.cmp(Cond::Lt, xv, vk.vf(8.0)));
    const Value is_big = b.band(b.cmp(Cond::Ge, xv, vk.vf(8.0)),
                                b.cmp(Cond::Lt, xv, vk.vf(bm::kLgammaLaneMax)));
    const Block do_small = b.block(), after_small = b.block({Type::F64V});
    const Block do_mid = b.block(), after_mid = b.block({Type::F64V});
    const Block do_big = b.block(), after_big = b.block({Type::F64V});
    b.br_cond(b.any(is_small), do_small, {}, after_small, {vk.vf(0.0)});
    b.set_block(do_small);
    b.br(after_small, {vk.lgamma_small_v(b.vselect(is_small, xv, vk.vf(1.5)))});
    b.set_block(after_small);
    const Value y0 = b.param(after_small, 0);
    b.br_cond(b.any(is_mid), do_mid, {}, after_mid, {y0});
    b.set_block(do_mid);
    const Value ym = vk.lgamma_mid_v(b.vselect(is_mid, xv, vk.vf(4.5)));
    b.br(after_mid, {b.vselect(is_mid, ym, y0)});
    b.set_block(after_mid);
    const Value y1 = b.param(after_mid, 0);
    b.br_cond(b.any(is_big), do_big, {}, after_big, {y1});
    b.set_block(do_big);
    const Value yb = vk.lgamma_big_v(b.vselect(is_big, xv, vk.vf(16.0)));
    b.br(after_big, {b.vselect(is_big, yb, y1)});
    b.set_block(after_big);
    b.store_idx(b.param(after_big, 0), out, i, 3, kOutTag);
  };

  const Block check_v = b.block();
  const Block pick_fast = b.block();
  const Block loop_v = b.block({Type::I64, Type::MV});
  const Block check_ok = b.block({Type::I64, Type::MV});
  const Block recover_loop = b.block({Type::I64});
  const Block loop_alias = b.block({Type::I64});
  const Block check_t = b.block({Type::I64});
  const Block loop_t = b.block({Type::I64});
  const Block done = b.block();

  b.br_cond(b.cmp(Cond::Le, n, b.ci64(0)), done, {}, check_v, {});

  b.set_block(check_v);
  b.br_cond(b.cmp(Cond::Ge, n, b.ci64(W)), pick_fast, {}, check_t, {b.ci64(0)});

  b.set_block(pick_fast);
  const Value nb = b.shl(n, b.ci64(3));
  b.br_cond(no_overlap_bytes(b, in, out, nb), loop_v,
            {b.ci64(0), vk.all_ones_m()}, loop_alias, {b.ci64(0)});

  b.set_block(loop_v);
  const Value i = b.param(loop_v, 0);
  const Value ok_acc = b.param(loop_v, 1);
  const Value xv = b.load_idx(Type::F64V, in, i, 3, kInTag);
  Value in_dom, whole;
  lgamma_masks(xv, in_dom, whole);
  emit_lgamma_fast(i, xv, in_dom);
  const Value lane_ok = b.band(in_dom, vk.not_m(whole));
  const Value ok_next = b.band(ok_acc, lane_ok);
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
  const Value rxv = b.load_idx(Type::F64V, in, ri, 3, kInTag);
  Value r_dom, r_whole;
  lgamma_masks(rxv, r_dom, r_whole);
  emit_lgamma_cold(vk, out, ri, rxv, r_dom, r_whole, tbl, fb);
  const Value ri_next = b.add(ri, b.ci64(W));
  b.br_cond(b.cmp(Cond::Lt, ri_next, n_vec), recover_loop, {ri_next}, check_t,
            {n_vec});

  b.set_block(loop_alias);
  const Value ai = b.param(loop_alias, 0);
  const Value axv = b.load_idx(Type::F64V, in, ai, 3, kInTag);
  Value a_dom, a_whole;
  lgamma_masks(axv, a_dom, a_whole);
  emit_lgamma_fast(ai, axv, a_dom);
  emit_lgamma_cold(vk, out, ai, axv, a_dom, a_whole, tbl, fb);
  const Value ai_next = b.add(ai, b.ci64(W));
  b.br_cond(b.cmp(Cond::Le, b.add(ai_next, b.ci64(W)), n), loop_alias,
            {ai_next}, check_t, {ai_next});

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
// VecliftOps policy wrapping VecKit for shared block_math_formulas.hpp
// ===========================================================================

struct VecliftOps {
  using F = Value;
  using I = Value;
  using M = Value;
  // Runtime FMA flag lives in vk.use_fma; two_prod_err/two_prod_ci use vk
  // directly (kUseFma = true compiles Madd branch when vk.use_fma is true —
  // specialized via template parameter below).
  VecKit& vk;
  bool use_fma;
  static constexpr bool kUseFma = bm::kBlockMathUseFma;
  bool has_fma() const noexcept { return use_fma; }

  VecliftOps(VecKit& v) : vk(v), use_fma(v.use_fma) {}

  Value f(double v) { return vk.vf(v); }
  Value i(int64_t v) { return vk.vi(v); }
  Value add(Value a, Value c) { return vk.b.add(a, c); }
  Value sub(Value a, Value c) { return vk.b.sub(a, c); }
  Value mul(Value a, Value c) { return vk.b.mul(a, c); }
  Value div(Value a, Value c) { return vk.b.div(a, c); }
  Value neg(Value a) { return vk.b.neg(a); }
  Value abs(Value a) { return vk.b.abs(a); }
  Value sqrt(Value a) { return vk.b.sqrt(a); }
  Value madd(Value a, Value c, Value d) { return vk.madd(a, c, d); }
  Value unfused_madd(Value a, Value c, Value d) {
    return vk.unfused_madd(a, c, d);
  }
  Value add_i(Value a, Value c) { return vk.b.add(a, c); }
  Value sub_i(Value a, Value c) { return vk.b.sub(a, c); }
  Value band(Value a, Value c) { return vk.b.band(a, c); }
  Value bor(Value a, Value c) { return vk.b.bor(a, c); }
  Value shl(Value a, int s) { return vk.b.shl(a, vk.b.ci64(s)); }
  Value lshr(Value a, int s) { return vk.b.lshr(a, vk.b.ci64(s)); }
  Value band_m(Value a, Value c) { return vk.b.band(a, c); }
  Value lnot(Value m) { return vk.not_m(m); }
  Value cmp_lt(Value a, Value c) { return vk.b.cmp(Cond::Lt, a, c); }
  Value cmp_le(Value a, Value c) { return vk.b.cmp(Cond::Le, a, c); }
  Value cmp_gt(Value a, Value c) { return vk.b.cmp(Cond::Gt, a, c); }
  Value cmp_ge(Value a, Value c) { return vk.b.cmp(Cond::Ge, a, c); }
  Value cmp_eq(Value a, Value c) { return vk.b.cmp(Cond::Eq, a, c); }
  Value cmp_ne_i(Value a, Value c) {
    return vk.b.cmp(Cond::Ne, vk.b.bitcast(a, Type::F64V),
                    vk.b.bitcast(c, Type::F64V));
  }
  Value sel(Value m, Value a, Value c) { return vk.b.vselect(m, a, c); }
  Value copysign(Value mag, Value sgn) { return vk.copysign_v(mag, sgn); }
  Value f_to_i(Value x) { return vk.b.bitcast(x, Type::I64V); }
  Value i_to_f(Value x) { return vk.b.bitcast(x, Type::F64V); }
  Value i64_to_f64(Value x) {
    Value out = vk.vf(0.0);
    for (int l = 0; l < vk.W; ++l) {
      const Value v = vk.b.i64_to_f64(vk.b.extract(x, l));
      out = (l == 0) ? vk.b.splat(v) : vk.b.insert(out, v, l);
    }
    return out;
  }
  Value log_normal(Value x) { return vk.log_normal_v(x); }
  Value log1p_unit(Value u) { return vk.log1p_unit_v(u); }
  Value log1p_tiny(Value x) {
    return mj::math::MathEmitter::vec(vk.b, vk.W, vk.use_fma).log1p_tiny(x);
  }
  Value lgamma_small(Value x) { return vk.lgamma_small_v(x); }
  Value lgamma_mid(Value x) { return vk.lgamma_mid_v(x); }
  Value lgamma_big(Value x) { return vk.lgamma_big_v(x); }
  Value lgamma_pos(Value x) { return vk.lgamma_pos_v(x); }
  Value exp_tab(Value x) { return vk.exp_tab_v(x); }
  void exp_tab_parts(Value x, Value& s, Value& p) {
    vk.exp_tab_parts_v(x, s, p);
  }
  template <int Bias>
  Value exp_tab_dd(Value hi, Value lo) {
    return vk.exp_tab_dd_v(hi, lo, Bias);
  }
  void log_tab_lookup(Value idx, Value& inv_c, Value& log_hi, Value& log_lo) {
    auto& b = vk.b;
    const Value off = b.shl(b.add(idx, b.shl(idx, b.ci64(1))), b.ci64(3));
    const Value tab_ptr = b.ci64(static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(mj::math_tables::kLogTab)));
    inv_c = vk.vf(0.0);
    log_hi = vk.vf(0.0);
    log_lo = vk.vf(0.0);
    for (int l = 0; l < vk.W; ++l) {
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

// Shared Tier-1 kernel builders parameterized by formulas::*

STANLI_T1_NOINLINE void emit_scalar_tail_libm2_impl(
    VecKit& vk, Value out, Value it, Value as, Value bs,
    CbRet<Value, Builder&, Value, Value> ok_fn,
    CbRet<Value, VecKit&, Value, Value> fast_fn, const void* cold_fn) {
  auto& b = vk.b;
  const Value ok = ok_fn(b, as, bs);
  const Block fast = b.block();
  const Block cold = b.block();
  const Block cont = b.block({Type::F64});
  b.set_cold(cold);
  b.br_cond(ok, fast, {}, cold, {});
  b.set_block(fast);
  b.br(cont, {fast_fn(vk, as, bs)});
  b.set_block(cold);
  b.br(cont, {b.call(cold_fn, kSigLibmBinary, {as, bs}, /*nomem=*/true)});
  b.set_block(cont);
  b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
}

template <typename OkFn, typename FastFn>
void emit_scalar_tail_libm2(VecKit& vk, Value out, Value it, Value as, Value bs,
                            OkFn ok_fn, FastFn fast_fn, const void* cold_fn) {
  emit_scalar_tail_libm2_impl(
      vk, out, it, as, bs, cb_ret<Value, Builder&, Value, Value>(ok_fn),
      cb_ret<Value, VecKit&, Value, Value>(fast_fn), cold_fn);
}

STANLI_T1_NOINLINE bool build_block_unary_total_impl(
    const Target& target, mj::OwnedExecMem& mem, bool fma,
    CbRet<Value, VecKit&, Value> fast_vec_fn) {
  return build_block_unary(
      target, mem, fma,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        vk.b.store_idx(fast_vec_fn(vk, xv), out, i, 3, kOutTag);
      },
      [=](VecKit& vk, Value out, Value it, Value xs) {
        vk.b.store_idx(vk.b.extract(fast_vec_fn(vk, vk.b.splat(xs)), 0), out,
                       it, 3, kOutTag);
      });
}

template <typename FastVecFn>
bool build_block_unary_total(const Target& target, mj::OwnedExecMem& mem,
                             bool fma, FastVecFn fast_vec_fn) {
  return build_block_unary_total_impl(
      target, mem, fma, cb_ret<Value, VecKit&, Value>(fast_vec_fn));
}

STANLI_T1_NOINLINE bool build_block_unary_simple_impl(
    const Target& target, mj::OwnedExecMem& mem, bool fma,
    CbRet<Value, Builder&, Value, bool> ok_fn,
    CbRet<Value, VecKit&, Value> fast_vec_fn, const void* cold_fn) {
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value ok = ok_fn(b, xv, /*is_vec=*/true);
    const Value xs = b.vselect(ok, xv, vk.vf(0.0));
    b.store_idx(fast_vec_fn(vk, xs), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_unary_ok(
      target, mem, fma, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_fn(vk.b, xv, /*is_vec=*/true),
                             cold_fn);
      },
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv), cold_fn);
      },
      [=](VecKit& vk, Value out, Value it, Value xs) {
        emit_scalar_tail_libm(
            vk, out, it, xs,
            [=](Builder& b, Value x) { return ok_fn(b, x, /*is_vec=*/false); },
            [=](VecKit& v, Value x) {
              return v.b.extract(fast_vec_fn(v, v.b.splat(x)), 0);
            },
            cold_fn);
      });
}

template <typename OkFn, typename FastVecFn>
bool build_block_unary_simple(const Target& target, mj::OwnedExecMem& mem,
                              bool fma, OkFn ok_fn, FastVecFn fast_vec_fn,
                              const void* cold_fn) {
  return build_block_unary_simple_impl(
      target, mem, fma, cb_ret<Value, Builder&, Value, bool>(ok_fn),
      cb_ret<Value, VecKit&, Value>(fast_vec_fn), cold_fn);
}

STANLI_T1_NOINLINE bool build_block_unary_hyp_impl(
    const Target& target, mj::OwnedExecMem& mem,
    CbRet<Value, VecKit&, Value> tiny_fn, CbRet<Value, VecKit&, Value> tab_fn,
    const void* cold_fn) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value a = b.abs(xv);
        const Value ok = b.cmp(Cond::Le, a, vk.vf(bm::kExpTabMaxAbs));
        const Value is_tiny = b.cmp(Cond::Lt, a, vk.vf(bm::kExpm1TinyMax));
        const Value is_mid = b.band(ok, vk.not_m(is_tiny));

        const Block all_mid = b.block();
        const Block not_all_mid = b.block();
        const Block all_tiny = b.block();
        const Block mix = b.block();
        const Block do_mid = b.block();
        const Block after_mid = b.block({Type::F64V});
        const Block do_tiny = b.block();
        const Block after_tiny = b.block({Type::F64V});
        const Block cont = b.block();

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
        b.br_cond(b.any(is_mid), do_mid, {}, after_mid, {vk.vf(0.0)});
        b.set_block(do_mid);
        b.br(after_mid, {tab_fn(vk, b.vselect(ok, xv, vk.vf(0.0)))});

        b.set_block(after_mid);
        const Value y0 = b.param(after_mid, 0);
        b.br_cond(b.any(is_tiny), do_tiny, {}, after_tiny, {y0});
        b.set_block(do_tiny);
        const Value xt = b.vselect(is_tiny, xv, vk.vf(0.0));
        b.br(after_tiny, {b.vselect(is_tiny, tiny_fn(vk, xt), y0)});

        b.set_block(after_tiny);
        b.store_idx(b.param(after_tiny, 0), out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok, cold_fn);
        b.br(cont);

        b.set_block(cont);
      },
      [=](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value a = b.abs(xs);
        const Value ok = b.cmp(Cond::Le, a, b.cf64(bm::kExpTabMaxAbs));
        const Block fast = b.block();
        const Block tiny = b.block();
        const Block mid = b.block();
        const Block cold = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(ok, fast, {}, cold, {});
        b.set_block(fast);
        b.br_cond(b.cmp(Cond::Lt, a, b.cf64(bm::kExpm1TinyMax)), tiny, {}, mid,
                  {});
        b.set_block(tiny);
        b.br(cont, {b.extract(tiny_fn(vk, b.splat(xs)), 0)});
        b.set_block(mid);
        b.br(cont, {b.extract(tab_fn(vk, b.splat(xs)), 0)});
        b.set_block(cold);
        b.br(cont, {b.call(cold_fn, kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

template <typename TinyFn, typename TabFn>
bool build_block_unary_hyp(const Target& target, mj::OwnedExecMem& mem,
                           TinyFn tiny_fn, TabFn tab_fn, const void* cold_fn) {
  return build_block_unary_hyp_impl(
      target, mem, cb_ret<Value, VecKit&, Value>(tiny_fn),
      cb_ret<Value, VecKit&, Value>(tab_fn), cold_fn);
}

// ===========================================================================
// erfc_slope, erf_slope, erf, digamma, lbeta (via shared block_math_formulas)
// ===========================================================================

bool build_block_erfc_slope(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_total(target, mem, /*fma=*/bm::kBlockMathUseFma,
                                 [](VecKit& vk, Value xv) {
                                   VecliftOps o(vk);
                                   return bm::formulas::erfc_slope(o, xv);
                                 });
}

bool build_block_erf_slope(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_total(target, mem, /*fma=*/bm::kBlockMathUseFma,
                                 [](VecKit& vk, Value xv) {
                                   VecliftOps o(vk);
                                   return bm::formulas::erf_slope(o, xv);
                                 });
}

bool build_block_erf(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value a = b.abs(xv);
        const Value is_near = b.cmp(Cond::Lt, a, vk.vf(bm::kErfNearMax));
        const Value is_mid = b.band(b.cmp(Cond::Ge, a, vk.vf(bm::kErfNearMax)),
                                    b.cmp(Cond::Lt, a, vk.vf(bm::kErfOneMax)));
        const Value one = vk.vf(1.0);

        const Block all_near = b.block();
        const Block not_all_near = b.block();
        const Block all_mid = b.block();
        const Block mix = b.block();
        const Block do_near = b.block();
        const Block after_near = b.block({Type::F64V});
        const Block do_mid = b.block();
        const Block after_mid = b.block({Type::F64V});
        const Block cont = b.block();

        b.br_cond(b.all(is_near), all_near, {}, not_all_near, {});
        b.set_block(all_near);
        b.store_idx(bm::formulas::erf_near(o, xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(not_all_near);
        b.br_cond(b.all(is_mid), all_mid, {}, mix, {});
        b.set_block(all_mid);
        b.store_idx(vk.copysign_v(b.sub(one, vk.erfc_far_v(a)), xv), out, i, 3,
                    kOutTag);
        b.br(cont);

        b.set_block(mix);
        const Value far_v =
            b.vselect(b.cmp(Cond::Eq, a, a), vk.copysign_v(one, xv), xv);
        b.br_cond(b.any(is_near), do_near, {}, after_near, {far_v});
        b.set_block(do_near);
        const Value xn = b.vselect(is_near, xv, vk.vf(0.0));
        b.br(after_near,
             {b.vselect(is_near, bm::formulas::erf_near(o, xn), far_v)});

        b.set_block(after_near);
        const Value y0 = b.param(after_near, 0);
        b.br_cond(b.any(is_mid), do_mid, {}, after_mid, {y0});
        b.set_block(do_mid);
        const Value am = b.vselect(is_mid, a, vk.vf(2.0));
        const Value ym = vk.copysign_v(b.sub(one, vk.erfc_far_v(am)), xv);
        b.br(after_mid, {b.vselect(is_mid, ym, y0)});

        b.set_block(after_mid);
        b.store_idx(b.param(after_mid, 0), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(cont);
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value a = b.abs(xs);
        const Value xv = b.splat(xs);
        const Block near_b = b.block();
        const Block not_near = b.block();
        const Block mid_b = b.block();
        const Block far_b = b.block();
        const Block cont = b.block({Type::F64});

        b.br_cond(b.cmp(Cond::Lt, a, b.cf64(bm::kErfNearMax)), near_b, {},
                  not_near, {});
        b.set_block(near_b);
        b.br(cont, {b.extract(bm::formulas::erf_near(o, xv), 0)});
        b.set_block(not_near);
        b.br_cond(b.cmp(Cond::Lt, a, b.cf64(bm::kErfOneMax)), mid_b, {}, far_b,
                  {});
        b.set_block(mid_b);
        b.br(cont,
             {b.extract(
                 vk.copysign_v(b.sub(vk.vf(1.0), vk.erfc_far_v(b.abs(xv))), xv),
                 0)});
        b.set_block(far_b);
        const Value fv =
            b.select(b.cmp(Cond::Eq, a, a),
                     b.extract(vk.copysign_v(vk.vf(1.0), xv), 0), xs);
        b.br(cont, {fv});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_digamma(const Target& target, mj::OwnedExecMem& mem) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto ok_v = [](VecKit& vk, Value xv) {
    auto& b = vk.b;
    return b.band(b.cmp(Cond::Gt, xv, vk.vf(0.0)),
                  b.cmp(Cond::Lt, xv, vk.vf(kInf)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value pos_fin = ok_v(vk, xv);
    const Value is_small = b.band(pos_fin, b.cmp(Cond::Lt, xv, vk.vf(2.0)));
    const Value is_big = b.band(pos_fin, b.cmp(Cond::Ge, xv, vk.vf(2.0)));

    const Block do_small = b.block();
    const Block after_small = b.block({Type::F64V});
    const Block do_big = b.block();
    const Block after_big = b.block({Type::F64V});

    b.br_cond(b.any(is_small), do_small, {}, after_small, {vk.vf(0.0)});
    b.set_block(do_small);
    b.br(after_small,
         {vk.digamma_small_v(b.vselect(is_small, xv, vk.vf(1.5)))});

    b.set_block(after_small);
    const Value y0 = b.param(after_small, 0);
    b.br_cond(b.any(is_big), do_big, {}, after_big, {y0});
    b.set_block(do_big);
    const Value yb = vk.digamma_big_v(b.vselect(is_big, xv, vk.vf(4.0)));
    b.br(after_big, {b.vselect(is_big, yb, y0)});

    b.set_block(after_big);
    b.store_idx(b.param(after_big, 0), out, i, 3, kOutTag);
    return pos_fin;
  };
  return build_block_unary_ok(
      target, mem, /*fma=*/bm::kBlockMathUseFma, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv),
                             reinterpret_cast<const void*>(&cold_digamma));
      },
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv),
                             reinterpret_cast<const void*>(&cold_digamma));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Value pos_fin = b.band(b.cmp(Cond::Gt, xs, b.cf64(0.0)),
                                     b.cmp(Cond::Lt, xs, b.cf64(kInf)));
        const Block fast = b.block();
        const Block sm = b.block();
        const Block bg = b.block();
        const Block cold = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold);
        b.br_cond(pos_fin, fast, {}, cold, {});
        b.set_block(fast);
        b.br_cond(b.cmp(Cond::Lt, xs, b.cf64(2.0)), sm, {}, bg, {});
        b.set_block(sm);
        b.br(cont, {b.extract(vk.digamma_small_v(b.splat(xs)), 0)});
        b.set_block(bg);
        b.br(cont, {b.extract(vk.digamma_big_v(b.splat(xs)), 0)});
        b.set_block(cold);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&cold_digamma),
                           kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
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
    const Value a_lt_b = b.cmp(Cond::Lt, av, bv);
    const Value x = b.vselect(a_lt_b, av, bv);
    const Value y = b.vselect(a_lt_b, bv, av);
    const Value xy = b.add(x, y);
    return b.band(pos_fin,
                  b.band(b.cmp(Cond::Lt, xy, vk.vf(kInf)),
                         b.cmp(Cond::Ge, x, vk.vf(bm::kLgammaLaneMin))));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value av, Value bv) {
    auto& b = vk.b;
    VecliftOps o(vk);
    const Value a_lt_b = b.cmp(Cond::Lt, av, bv);
    const Value x = b.vselect(a_lt_b, av, bv);
    const Value y = b.vselect(a_lt_b, bv, av);
    const Value ok = ok_v(vk, av, bv);
    const Value ten = vk.vf(bm::kLbetaStirlingUseful);
    const Value is_both_big = b.band(ok, b.cmp(Cond::Ge, x, ten));
    const Value is_small_y = b.band(ok, b.cmp(Cond::Lt, y, ten));
    const Value is_mixed =
        b.band(ok, b.band(b.cmp(Cond::Lt, x, ten), b.cmp(Cond::Ge, y, ten)));

    const Block do_bb = b.block(), after_bb = b.block({Type::F64V});
    const Block do_sy = b.block(), after_sy = b.block({Type::F64V});
    const Block do_mx = b.block(), after_mx = b.block({Type::F64V});

    b.br_cond(b.any(is_both_big), do_bb, {}, after_bb, {vk.vf(0.0)});
    b.set_block(do_bb);
    b.br(after_bb,
         {bm::formulas::lbeta_both_big(o, b.vselect(is_both_big, x, ten),
                                       b.vselect(is_both_big, y, ten))});

    b.set_block(after_bb);
    const Value y0 = b.param(after_bb, 0);
    b.br_cond(b.any(is_small_y), do_sy, {}, after_sy, {y0});
    b.set_block(do_sy);
    const Value rsy =
        bm::formulas::lbeta_small_y(o, b.vselect(is_small_y, x, vk.vf(2.0)),
                                    b.vselect(is_small_y, y, vk.vf(3.0)));
    b.br(after_sy, {b.vselect(is_small_y, rsy, y0)});

    b.set_block(after_sy);
    const Value y1 = b.param(after_sy, 0);
    b.br_cond(b.any(is_mixed), do_mx, {}, after_mx, {y1});
    b.set_block(do_mx);
    const Value rmx = bm::formulas::lbeta_mixed(
        o, b.vselect(is_mixed, x, vk.vf(2.0)), b.vselect(is_mixed, y, ten));
    b.br(after_mx, {b.vselect(is_mixed, rmx, y1)});

    b.set_block(after_mx);
    b.store_idx(b.param(after_mx, 0), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_binary_ok(
      target, mem, /*fma=*/bm::kBlockMathUseFma, fast_v,
      [=](VecKit& vk, Value out, Value i, Value av, Value bv) {
        emit_cold_lanes_libm2(vk, out, i, av, bv, ok_v(vk, av, bv),
                              reinterpret_cast<const void*>(&cold_lbeta));
      },
      [=](VecKit& vk, Value out, Value i, Value av, Value bv) {
        emit_cold_lanes_libm2(vk, out, i, av, bv, fast_v(vk, out, i, av, bv),
                              reinterpret_cast<const void*>(&cold_lbeta));
      },
      [](VecKit& vk, Value out, Value it, Value as, Value bs) {
        auto& b = vk.b;
        const Value y = b.call(reinterpret_cast<const void*>(&cold_lbeta),
                               kSigLibmBinary, {as, bs}, /*nomem=*/true);
        b.store_idx(y, out, it, 3, kOutTag);
      });
}

// ===========================================================================
// Remaining 15 + logit + phi Tier-1 kernels (all via block_math_formulas.hpp)
// ===========================================================================

bool build_block_log1m_unchecked(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_simple(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](Builder& b, Value x, bool is_vec) {
        const Value m1 = is_vec ? b.splat(b.cf64(-1.0)) : b.cf64(-1.0);
        const Value p1 = is_vec ? b.splat(b.cf64(1.0)) : b.cf64(1.0);
        return b.band(b.cmp(Cond::Ge, x, m1), b.cmp(Cond::Lt, x, p1));
      },
      [](VecKit& vk, Value xs) {
        VecliftOps o(vk);
        return bm::formulas::log1m_fast(o, xs);
      },
      reinterpret_cast<const void*>(&cold_log1m));
}

bool build_block_expm1(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_hyp(
      target, mem,
      [](VecKit& vk, Value x) {
        VecliftOps o(vk);
        return bm::formulas::expm1_tiny(o, x);
      },
      [](VecKit& vk, Value x) {
        VecliftOps o(vk);
        return bm::formulas::expm1_tab(o, x);
      },
      reinterpret_cast<const void*>(&cold_expm1));
}

bool build_block_tanh(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value a = b.abs(xv);
        const Value is_tiny = b.cmp(Cond::Lt, a, vk.vf(bm::kExpm1TinyMax));
        const Value is_mid = b.cmp(Cond::Ge, a, vk.vf(bm::kExpm1TinyMax));
        const Block all_mid = b.block();
        const Block not_mid = b.block();
        const Block all_tiny = b.block();
        const Block mix = b.block();
        const Block cont = b.block();

        b.br_cond(b.all(is_mid), all_mid, {}, not_mid, {});
        b.set_block(all_mid);
        b.store_idx(bm::formulas::tanh_tab(o, xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(not_mid);
        b.br_cond(b.all(is_tiny), all_tiny, {}, mix, {});
        b.set_block(all_tiny);
        b.store_idx(bm::formulas::tanh_tiny(o, xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(mix);
        const Value not_nan = b.cmp(Cond::Eq, a, a);
        const Value rv = b.vselect(
            is_tiny, bm::formulas::tanh_tiny(o, xv),
            bm::formulas::tanh_tab(o, b.vselect(not_nan, xv, vk.vf(0.0))));
        b.store_idx(b.vselect(not_nan, rv, xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(cont);
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value a = b.abs(xs);
        const Value xv = b.splat(xs);
        const Block tiny = b.block();
        const Block not_tiny = b.block();
        const Block mid = b.block();
        const Block nan_b = b.block();
        const Block cont = b.block({Type::F64});
        b.br_cond(b.cmp(Cond::Lt, a, b.cf64(bm::kExpm1TinyMax)), tiny, {},
                  not_tiny, {});
        b.set_block(tiny);
        b.br(cont, {b.extract(bm::formulas::tanh_tiny(o, xv), 0)});
        b.set_block(not_tiny);
        b.br_cond(b.cmp(Cond::Eq, a, a), mid, {}, nan_b, {});
        b.set_block(mid);
        b.br(cont, {b.extract(bm::formulas::tanh_tab(o, xv), 0)});
        b.set_block(nan_b);
        b.br(cont, {xs});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_tanh_slope(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_simple(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](Builder& b, Value x, bool is_vec) {
        const Value lim = is_vec ? b.splat(b.cf64(350.0)) : b.cf64(350.0);
        return b.cmp(Cond::Le, b.abs(x), lim);
      },
      [](VecKit& vk, Value xs) {
        VecliftOps o(vk);
        return bm::formulas::tanh_slope(o, xs);
      },
      reinterpret_cast<const void*>(&cold_tanh_slope));
}

bool build_block_pow(const Target& target, mj::OwnedExecMem& mem) {
  // pow's fast-domain check depends on log_dd_pow (and |x - 1| < 2^-7 occurs
  // routinely in real models), so keep a per-vector cold check instead of a
  // loop-level recover_loop that would double-evaluate pow_fast_v on the whole
  // array.
  return build_block_binary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value av, Value bv) {
        Value ok;
        vk.b.store_idx(vk.pow_fast_v(av, bv, ok), out, i, 3, kOutTag);
        emit_cold_lanes_libm2(vk, out, i, av, bv, ok,
                              reinterpret_cast<const void*>(&cold_pow));
      },
      [](VecKit& vk, Value out, Value it, Value as, Value bs) {
        auto& b = vk.b;
        Value ok;
        const Value fast_y = mj::math::MathEmitter::scalar(b, vk.use_fma)
                                 .pow_fast(as, bs, ok, kConstTag);
        const Block fast_b = b.block(), cold_b = b.block(),
                    cont = b.block({Type::F64});
        b.set_cold(cold_b);
        b.br_cond(ok, fast_b, {}, cold_b, {});
        b.set_block(fast_b);
        b.br(cont, {fast_y});
        b.set_block(cold_b);
        b.br(cont, {b.call(reinterpret_cast<const void*>(&cold_pow),
                           kSigLibmBinary, {as, bs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

bool build_block_logit(const Target& target, mj::OwnedExecMem& mem) {
  auto ok_v = [](VecKit& vk, Value xv) {
    auto& b = vk.b;
    const Value q = b.div(xv, b.sub(vk.vf(1.0), xv));
    return b.band(b.cmp(Cond::Ge, q, vk.vf(bm::kMinNorm)),
                  b.cmp(Cond::Le, q, vk.vf(bm::kMaxNorm)));
  };
  auto fast_v = [](VecKit& vk, Value out, Value i, Value xv) {
    auto& b = vk.b;
    const Value q = b.div(xv, b.sub(vk.vf(1.0), xv));
    const Value ok = b.band(b.cmp(Cond::Ge, q, vk.vf(bm::kMinNorm)),
                            b.cmp(Cond::Le, q, vk.vf(bm::kMaxNorm)));
    b.store_idx(vk.log_normal_v(b.vselect(ok, q, vk.vf(1.0))), out, i, 3,
                kOutTag);
    return ok;
  };
  return build_block_unary_ok(
      target, mem, /*fma=*/false, fast_v,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, ok_v(vk, xv),
                             reinterpret_cast<const void*>(&cold_logit));
      },
      [=](VecKit& vk, Value out, Value i, Value xv) {
        emit_cold_lanes_libm(vk, out, i, xv, fast_v(vk, out, i, xv),
                             reinterpret_cast<const void*>(&cold_logit));
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        emit_scalar_tail_libm(
            vk, out, it, xs,
            [](Builder& b, Value x) {
              const Value q = b.div(x, b.sub(b.cf64(1.0), x));
              return b.band(b.cmp(Cond::Ge, q, b.cf64(bm::kMinNorm)),
                            b.cmp(Cond::Le, q, b.cf64(bm::kMaxNorm)));
            },
            [](VecKit& v, Value x) {
              const Value q = v.b.div(x, v.b.sub(v.b.cf64(1.0), x));
              return v.b.extract(v.log_normal_v(v.b.splat(q)), 0);
            },
            reinterpret_cast<const void*>(&cold_logit));
      });
}

bool build_block_phi(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        const Value arg = b.mul(vk.vf(-bm::kPhiInvSqrtTwo), xv);
        const Value is_near =
            b.cmp(Cond::Lt, b.abs(arg), vk.vf(bm::kErfcNearMax));
        const Block near_b = b.block();
        const Block not_all_near = b.block();
        const Block far_b = b.block();
        const Block mix_b = b.block();
        const Block store_b = b.block({Type::F64V});

        b.br_cond(b.all(is_near), near_b, {}, not_all_near, {});
        b.set_block(near_b);
        b.br(store_b, {vk.erfc_near_v(arg)});
        b.set_block(not_all_near);
        b.br_cond(b.any(is_near), mix_b, {}, far_b, {});
        b.set_block(far_b);
        b.br(store_b, {vk.erfc_far_v(arg)});
        b.set_block(mix_b);
        b.br(store_b,
             {b.vselect(is_near, vk.erfc_near_v(arg), vk.erfc_far_v(arg))});
        b.set_block(store_b);
        const Value y0 = b.mul(vk.vf(0.5), b.param(store_b, 0));
        const Value y = b.vselect(
            b.cmp(Cond::Lt, xv, vk.vf(bm::kPhiUnderflowX)), vk.vf(0.0),
            b.vselect(b.cmp(Cond::Gt, xv, vk.vf(bm::kPhiOverflowX)), vk.vf(1.0),
                      y0));
        b.store_idx(y, out, i, 3, kOutTag);
      },
      [](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        const Block lo_b = b.block();
        const Block not_lo = b.block();
        const Block hi_b = b.block();
        const Block mid_b = b.block();
        const Block near_b = b.block();
        const Block far_b = b.block();
        const Block cont = b.block({Type::F64});
        b.br_cond(b.cmp(Cond::Lt, xs, b.cf64(bm::kPhiUnderflowX)), lo_b, {},
                  not_lo, {});
        b.set_block(lo_b);
        b.br(cont, {b.cf64(0.0)});
        b.set_block(not_lo);
        b.br_cond(b.cmp(Cond::Gt, xs, b.cf64(bm::kPhiOverflowX)), hi_b, {},
                  mid_b, {});
        b.set_block(hi_b);
        b.br(cont, {b.cf64(1.0)});
        b.set_block(mid_b);
        const Value arg = b.mul(b.cf64(-bm::kPhiInvSqrtTwo), xs);
        const Value argv = b.splat(arg);
        b.br_cond(b.cmp(Cond::Lt, b.abs(arg), b.cf64(bm::kErfcNearMax)), near_b,
                  {}, far_b, {});
        b.set_block(near_b);
        b.br(cont, {b.mul(b.cf64(0.5), b.extract(vk.erfc_near_v(argv), 0))});
        b.set_block(far_b);
        b.br(cont, {b.mul(b.cf64(0.5), b.extract(vk.erfc_far_v(argv), 0))});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

using TrigRedV = bm::formulas::TrigRed<VecliftOps>;

STANLI_T1_NOINLINE bool build_block_trig_impl(
    const Target& target, mj::OwnedExecMem& mem,
    CbRet<Value, VecliftOps&, Value> small_fn,
    CbRet<Value, VecliftOps&, Value, const TrigRedV&, Value> fast_fn,
    CbRet<Value, VecliftOps&, const TrigRedV&> ok_extra_fn,
    const void* cold_fn) {
  return build_block_unary(
      target, mem, /*fma=*/bm::kBlockMathUseFma,
      [=](VecKit& vk, Value out, Value i, Value xv) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value small = b.cmp(Cond::Le, b.abs(xv), vk.vf(bm::kTrigPiO4));
        const Block small_b = b.block();
        const Block red_b = b.block();
        const Block cont = b.block();

        b.br_cond(b.all(small), small_b, {}, red_b, {});
        b.set_block(small_b);
        b.store_idx(small_fn(o, xv), out, i, 3, kOutTag);
        b.br(cont);

        b.set_block(red_b);
        const Value range_ok =
            b.cmp(Cond::Le, b.abs(xv), vk.vf(bm::kTrigFastMax));
        const Value vx = b.vselect(range_ok, xv, vk.vf(0.0));
        const TrigRedV t = bm::formulas::trig_reduce(o, vx);
        const Value ok =
            b.band(b.band(range_ok, bm::formulas::trig_fast_ok(o, vx, t)),
                   ok_extra_fn(o, t));
        b.store_idx(fast_fn(o, vx, t, ok), out, i, 3, kOutTag);
        emit_cold_lanes_libm(vk, out, i, xv, ok, cold_fn);
        b.br(cont);

        b.set_block(cont);
      },
      [=](VecKit& vk, Value out, Value it, Value xs) {
        auto& b = vk.b;
        VecliftOps o(vk);
        const Value xv = b.splat(xs);
        const Value range_ok =
            b.cmp(Cond::Le, b.abs(xs), b.cf64(bm::kTrigFastMax));
        const Block try_b = b.block();
        const Block cold_b = b.block();
        const Block cont = b.block({Type::F64});
        b.set_cold(cold_b);
        b.br_cond(range_ok, try_b, {}, cold_b, {});
        b.set_block(try_b);
        const TrigRedV t = bm::formulas::trig_reduce(o, xv);
        const Value ok =
            b.band(bm::formulas::trig_fast_ok(o, xv, t), ok_extra_fn(o, t));
        const Block fast_b = b.block();
        b.br_cond(b.all(ok), fast_b, {}, cold_b, {});
        b.set_block(fast_b);
        b.br(cont, {b.extract(fast_fn(o, xv, t, ok), 0)});
        b.set_block(cold_b);
        b.br(cont, {b.call(cold_fn, kSigLibmUnary, {xs}, /*nomem=*/true)});
        b.set_block(cont);
        b.store_idx(b.param(cont, 0), out, it, 3, kOutTag);
      });
}

template <typename SmallFn, typename FastFn, typename OkExtraFn>
bool build_block_trig(const Target& target, mj::OwnedExecMem& mem,
                      SmallFn small_fn, FastFn fast_fn, OkExtraFn ok_extra_fn,
                      const void* cold_fn) {
  return build_block_trig_impl(
      target, mem, cb_ret<Value, VecliftOps&, Value>(small_fn),
      cb_ret<Value, VecliftOps&, Value, const TrigRedV&, Value>(fast_fn),
      cb_ret<Value, VecliftOps&, const TrigRedV&>(ok_extra_fn), cold_fn);
}

#undef STANLI_T1_NOINLINE

bool build_block_sin(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_trig(
      target, mem,
      [](VecliftOps& o, Value r) {
        const Value r2 = o.mul(r, r);
        const Value sv =
            bm::formulas::sin_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
        return o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r, sv);
      },
      [](VecliftOps& o, Value vx, const TrigRedV& t, Value) {
        return bm::formulas::sin_fast(o, vx, t);
      },
      [](VecliftOps& o, const TrigRedV&) { return o.vk.all_ones_m(); },
      reinterpret_cast<const void*>(&cold_sin));
}

bool build_block_cos(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_trig(
      target, mem,
      [](VecliftOps& o, Value r) {
        const Value r2 = o.mul(r, r);
        return bm::formulas::cos_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
      },
      [](VecliftOps& o, Value, const TrigRedV& t, Value) {
        return bm::formulas::cos_fast(o, t);
      },
      [](VecliftOps& o, const TrigRedV&) { return o.vk.all_ones_m(); },
      reinterpret_cast<const void*>(&cold_cos));
}

bool build_block_cos_slope(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_trig(
      target, mem,
      [](VecliftOps& o, Value r) {
        const Value r2 = o.mul(r, r);
        const Value sv =
            bm::formulas::sin_estrin(o, r, r2, o.mul(r2, r2), o.f(0.0));
        return o.neg(
            o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r, sv));
      },
      [](VecliftOps& o, Value vx, const TrigRedV& t, Value) {
        return o.neg(bm::formulas::sin_fast(o, vx, t));
      },
      [](VecliftOps& o, const TrigRedV&) { return o.vk.all_ones_m(); },
      reinterpret_cast<const void*>(&cold_cos_slope));
}

bool build_block_tan(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_trig(
      target, mem,
      [](VecliftOps& o, Value r) {
        const Value r2 = o.mul(r, r);
        const Value r4 = o.mul(r2, r2);
        const Value sv = bm::formulas::sin_estrin(o, r, r2, r4, o.f(0.0));
        const Value cv = bm::formulas::cos_estrin(o, r, r2, r4, o.f(0.0));
        return o.sel(o.cmp_lt(o.abs(r), o.f(bm::kTrigNearZeroMax)), r,
                     o.div(sv, cv));
      },
      [](VecliftOps& o, Value vx, const TrigRedV& t, Value ok) {
        const Value z = o.f(0.0);
        const TrigRedV ts{o.sel(ok, t.r_hi, z), o.sel(ok, t.r_lo, z),
                          o.sel(ok, t.p2_abs, z),
                          o.f_to_i(o.sel(ok, o.i_to_f(t.q), z))};
        return bm::formulas::tan_fast(o, o.sel(ok, vx, z), ts);
      },
      [](VecliftOps& o, const TrigRedV& t) {
        const Value pole = o.band_m(o.cmp_ne_i(o.band(t.q, o.i(1)), o.i(0)),
                                    o.cmp_lt(o.abs(t.r_hi), o.f(1e-6)));
        return o.lnot(pole);
      },
      reinterpret_cast<const void*>(&cold_tan));
}

bool build_block_atan(const Target& target, mj::OwnedExecMem& mem) {
  return build_block_unary_total(target, mem, /*fma=*/bm::kBlockMathUseFma,
                                 [](VecKit& vk, Value xv) {
                                   VecliftOps o(vk);
                                   return bm::formulas::atan_full(o, xv);
                                 });
}

bool build_block_atan2(const Target& target, mj::OwnedExecMem& mem) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto ok_pred = [](Builder& b, Value y, Value x, bool is_vec) {
    const Value z = is_vec ? b.splat(b.cf64(0.0)) : b.cf64(0.0);
    const Value inf = is_vec ? b.splat(b.cf64(kInf)) : b.cf64(kInf);
    const Value ay = b.abs(y), ax = b.abs(x);
    return b.band(b.band(b.cmp(Cond::Gt, ay, z), b.cmp(Cond::Gt, ax, z)),
                  b.band(b.cmp(Cond::Lt, ay, inf), b.cmp(Cond::Lt, ax, inf)));
  };
  auto fast_v = [=](VecKit& vk, Value out, Value i, Value yv, Value xv) {
    auto& b = vk.b;
    VecliftOps o(vk);
    const Value ok = ok_pred(b, yv, xv, /*is_vec=*/true);
    const Value ys = b.vselect(ok, yv, vk.vf(1.0));
    const Value xs = b.vselect(ok, xv, vk.vf(1.0));
    b.store_idx(bm::formulas::atan2_fast(o, ys, xs), out, i, 3, kOutTag);
    return ok;
  };
  return build_block_binary_ok(
      target, mem, /*fma=*/bm::kBlockMathUseFma, fast_v,
      [=](VecKit& vk, Value out, Value i, Value yv, Value xv) {
        emit_cold_lanes_libm2(vk, out, i, yv, xv,
                              ok_pred(vk.b, yv, xv, /*is_vec=*/true),
                              reinterpret_cast<const void*>(&cold_atan2));
      },
      [=](VecKit& vk, Value out, Value i, Value yv, Value xv) {
        emit_cold_lanes_libm2(vk, out, i, yv, xv, fast_v(vk, out, i, yv, xv),
                              reinterpret_cast<const void*>(&cold_atan2));
      },
      [=](VecKit& vk, Value out, Value it, Value ys, Value xs) {
        emit_scalar_tail_libm2(
            vk, out, it, ys, xs,
            [=](Builder& b, Value y, Value x) {
              return ok_pred(b, y, x, /*is_vec=*/false);
            },
            [](VecKit& v, Value y, Value x) {
              VecliftOps o(v);
              return v.b.extract(
                  bm::formulas::atan2_fast(o, v.b.splat(y), v.b.splat(x)), 0);
            },
            reinterpret_cast<const void*>(&cold_atan2));
      });
}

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
