// Unit tests: every op on edge-case inputs (NaN, -0.0, infinities,
// subnormals, integer wrap, signed/unsigned compares), addressing modes,
// allocas, calls with stack arguments, values live across calls, high
// register pressure, nested loops, large frames, Win64 unwind data, fork
// reinstall, and the IR verifier and printer. Each case runs in the
// interpreter and natively on every runnable target (optimizer off, on,
// and under register-allocation stress); W = 4 runs natively on AVX2
// machines and W = 8 in the interpreter only.
#ifndef _WIN32
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cfenv>
#include <cstddef>
#include <functional>

#include "../src/regalloc.hpp"
#include "../src/a64_enc.hpp"
#include "../src/x64_enc.hpp"
#include "fuzz_gen.hpp"
#include "wasm_node.hpp"

using namespace vlt;

namespace {

int g_fail = 0, g_cases = 0, g_runs = 0;
std::vector<std::string> g_targets;

const uint64_t kSpecialF[] = {
    0x0000000000000000ull,  // +0
    0x8000000000000000ull,  // -0
    0x3FF0000000000000ull,  // 1
    0xBFF0000000000000ull,  // -1
    0x3FE0000000000000ull,  // 0.5
    0xBFE0000000000000ull,  // -0.5
    0x3FF8000000000000ull,  // 1.5
    0x4004000000000000ull,  // 2.5
    0xC004000000000000ull,  // -2.5
    0x7FF0000000000000ull,  // +inf
    0xFFF0000000000000ull,  // -inf
    0x7FF8000000000000ull,  // NaN
    0x0000000000000001ull,  // min subnormal
    0x800FFFFFFFFFFFFFull,  // -max subnormal
    0x7FEFFFFFFFFFFFFFull,  // max
    0x43E0000000000000ull,  // 2^63
    0xC3E0000000000000ull,  // -2^63
    0x41E0000000000000ull,  // 2^31
    0xC1E0000000200000ull,  // -2^31 - 1
    0x41DFFFFFFFC00000ull,  // 2^31 - 1
    0x4330000000000001ull,  // 2^52 + 1
    0x3FDFFFFFFFFFFFFFull,  // 0.49999999999999994
    0x400921FB54442D18ull,  // pi
    0xC1D0000000000000ull,  // -2^30
};
const uint64_t kSpecialI[] = {
    0,
    1,
    2,
    3,
    7,
    31,
    32,
    63,
    64,
    0xFFFFFFFFull,
    0x7FFFFFFFull,
    0x80000000ull,
    0xFFFFFFFF80000000ull,
    0x8000000000000000ull,
    0x7FFFFFFFFFFFFFFFull,
    0xFFFFFFFFFFFFFFFFull,
    0xFFFFFFFFFFFFFFFEull,
    0x123456789ABCDEF0ull,
    0xFEDCBA9876543210ull,
    100,
    0xFFFFFFFFFFFFFF9Cull,
};
constexpr int kNF = sizeof(kSpecialF) / 8, kNI = sizeof(kSpecialI) / 8;

// in: [0, 64) f64 specials, [64, 128) ints. out: 256 words; [0, 128)
// hold f64 results (compared modulo NaN payload), [128, 256) integers.
Buffers make_buffers() {
  Buffers b;
  b.in.resize(128);
  for (int i = 0; i < 64; ++i) b.in[(size_t)i] = kSpecialF[i % kNF];
  for (int i = 0; i < 64; ++i) b.in[64 + (size_t)i] = kSpecialI[i % kNI];
  b.out.assign(256, 0x5A5A5A5A5A5A5A5Aull);
  b.out_is_f64.assign(256, 0);
  for (int i = 0; i < 128; ++i) b.out_is_f64[(size_t)i] = 1;
  return b;
}

void check_sig(const std::string& what, const BuildFn& body, const Sig& sig,
               int lanes, const std::vector<uint64_t>& extra = {}) {
  ++g_cases;
  const int bad =
      differential(body, sig, lanes, make_buffers(), helper_thunks(), what,
                   &g_runs, &g_targets, extra);
  if (bad) ++g_fail;
}
void check_ms(const std::string& what, const BuildFn& body,
              Type ret = Type::Void, int lanes = 2,
              const std::vector<int>& opt_modes = {0, 1, 2, 3}) {
  ++g_cases;
  const int bad = differential(body, Sig{ret, {Type::I64, Type::I64}}, lanes,
                               make_buffers(), helper_thunks(), what, &g_runs,
                               &g_targets, {}, opt_modes);
  if (bad) ++g_fail;
}
void check(const std::string& what, const std::function<void(Builder&)>& body,
           Type ret = Type::Void, int lanes = 2,
           const std::vector<int>& opt_modes = {0, 1, 2, 3}) {
  check_ms(what, [&](Builder& b, bool) { body(b); }, ret, lanes, opt_modes);
}

// AArch64-only >1 MB code tests: emit_x64 has no far-branch retry, so on
// non-AArch64 hosts keep interpreter/optimizer verification plus one
// representative native run per host-runnable ABI (x64-sse2) and one verified
// AAPCS64 cross-compile checking >1 MiB automatic far-branch retry; on
// AArch64 run natively at opt=0 (automatic retry) and opt=3 (explicit
// far_branches=true + regalloc stress).
void check_a64_far(const std::string& what,
                   const std::function<void(Builder&)>& body,
                   Type ret = Type::Void) {
#if defined(__aarch64__)
  check(what, body, ret, 2, {0, 3});
#else
  ++g_cases;
  const Sig sig{ret, {Type::I64, Type::I64}};
  const Buffers buf = make_buffers();
  Function fn;
  build_fn(fn, [&](Builder& b, bool) { body(b); }, sig, 2, false);
  std::string err;
  if (!verify(fn, &err)) {
    std::printf("%s: verify failed: %s\n", what.c_str(), err.c_str());
    ++g_fail;
    return;
  }
  std::vector<uint64_t> in = buf.in, ref_out = buf.out;
  uint64_t args[2] = {(uint64_t)(uintptr_t)in.data(),
                      (uint64_t)(uintptr_t)ref_out.data()};
  uint64_t ref = 0;
  if (!interp(fn, 2, args, &ref, &err, helper_thunks())) {
    std::printf("%s: interp failed: %s\n", what.c_str(), err.c_str());
    ++g_fail;
    return;
  }
  {
    Function f2 = fn;
    optimize(f2);
    if (!verify(f2, &err)) {
      std::printf("%s: optimized IR verify failed: %s\n", what.c_str(),
                  err.c_str());
      ++g_fail;
      return;
    }
    close_loops(f2);
    if (!verify(f2, &err)) {
      std::printf("%s: close_loops IR verify failed: %s\n", what.c_str(),
                  err.c_str());
      ++g_fail;
      return;
    }
    std::vector<uint64_t> in3 = buf.in, out3 = buf.out;
    uint64_t args3[2] = {(uint64_t)(uintptr_t)in3.data(),
                         (uint64_t)(uintptr_t)out3.data()};
    uint64_t r3 = 0;
    if (!interp(f2, 2, args3, &r3, &err, helper_thunks()) ||
        (ret != Type::Void && canon(r3) != canon(ref)) || out3 != ref_out) {
      std::printf("%s: optimizer/close_loops changed interp result\n",
                  what.c_str());
      ++g_fail;
      return;
    }
  }
  // One representative native run per runnable ABI at opt=0 (preserves >1 MB).
  {
    ExecBatch batch;
    bool seen_sysv = false, seen_win = false;
    for (const Target& t : runnable_targets(2)) {
      if (t.abi == Abi::SysV && seen_sysv) continue;
      if (t.abi == Abi::Win64 && seen_win) continue;
      if (t.abi == Abi::SysV) seen_sysv = true;
      if (t.abi == Abi::Win64) seen_win = true;
      CompileOptions co;
      co.optimize = false;
      co.verify_each = true;
      Code code;
      if (!compile(fn, t, code, &err, co)) {
        std::printf("%s [%s]: compile failed: %s\n", what.c_str(), t.name(),
                    err.c_str());
        ++g_fail;
        continue;
      }
      ExecBatch::Entry e;
      e.sig = sig;
      e.args = {0, 0};
      e.in_orig = buf.in;
      e.init_out = buf.out;
      e.ref_out = ref_out;
      e.out_is_f64 = buf.out_is_f64;
      e.ref = ref;
      e.salt = 0;
      e.group_id = 0;
      e.what = what;
      e.target_name = t.name();
      e.opt = 0;
      e.runs = &g_runs;
      e.names = &g_targets;
      batch.add(std::move(code), std::move(e));
    }
    batch.flush();
    if (batch.total_bad) ++g_fail;
  }
  const Target t = Target::a64_neon(Abi::AAPCS64);
  CompileOptions co;
  co.optimize = false;
  co.far_branches = false;
  co.verify_each = true;
  Code code;
  if (!compile(fn, t, code, &err, co)) {
    std::printf("%s [%s]: compile failed: %s\n", what.c_str(), t.name(),
                err.c_str());
    ++g_fail;
    return;
  }
  if (code.bytes.size() <= (1u << 20)) {
    std::printf("%s [%s]: expected >1 MB code, got %zu bytes\n", what.c_str(),
                t.name(), code.bytes.size());
    ++g_fail;
  }
#endif
}
void expect(bool ok, const std::string& what) {
  ++g_cases;
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++g_fail;
  }
}

// Operand i (0..63) of type t from the input buffer.
Value ld(Builder& b, Type t, int i) {
  Value in = b.arg(0);
  switch (t) {
    case Type::F64:
      return b.load(t, in, 8 * (i % 64));
    case Type::I32:
    case Type::I64:
      return b.load(t, in, 8 * (64 + i % 64));
    case Type::F64V:
      return b.load(t, in, 8 * (i % (65 - b.lanes())));
    default:
      return b.load(Type::I64V, in, 8 * (64 + i % (65 - b.lanes())));
  }
}
// Stores v to the output slot for result number o (f64 words in the f64
// half, everything else in the integer half; vectors take W words).
void st(Builder& b, Value v, int o) {
  Value out = b.arg(1);
  const Type t = b.type(v);
  const int W = b.lanes();
  switch (t) {
    case Type::F64:
      b.store(v, out, 8 * (o % 128));
      break;
    case Type::I32:
    case Type::I64:
      b.store(v, out, 8 * (128 + o % 128));
      break;
    case Type::F64V:
      b.store(v, out, 8 * (o * W % 128));
      break;
    case Type::MV:
      b.store(b.bitcast(v, Type::I64V), out, 8 * (128 + o * W % 128));
      break;
    default:
      b.store(v, out, 8 * (128 + o * W % 128));
      break;
  }
}
int slots(Type t, int W) { return is_vector(t) ? 128 / W : 120; }

// Runs op over every (i, j) pair of n specials, a program per chunk.
void pairs(const std::string& name, Type t, Type rt, int n, int W,
           const std::function<Value(Builder&, Value, Value)>& op) {
  std::vector<std::pair<int, int>> ps;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) ps.push_back({i, j});
  const size_t per = (size_t)slots(rt, W);
  for (size_t s = 0; s < ps.size(); s += per)
    check(
        name + " " + type_name(t) + " W=" + std::to_string(W) + " #" +
            std::to_string(s / per),
        [&](Builder& b) {
          int o = 0;
          for (size_t k = s; k < std::min(ps.size(), s + per); ++k)
            st(b, op(b, ld(b, t, ps[k].first), ld(b, t, ps[k].second)), o++);
          b.ret();
        },
        Type::Void, W);
}
void unary(const std::string& name, Type t, int n, int W,
           const std::function<Value(Builder&, Value, int)>& op) {
  check(
      name + " " + type_name(t) + " W=" + std::to_string(W),
      [&](Builder& b) {
        for (int i = 0; i < std::min(n, slots(t, W)); ++i)
          st(b, op(b, ld(b, t, i), i), i);
        b.ret();
      },
      Type::Void, W);
}

Value binop(Builder& b, Op op, Value x, Value y) {
  switch (op) {
    case Op::Add:
      return b.add(x, y);
    case Op::Sub:
      return b.sub(x, y);
    case Op::Mul:
      return b.mul(x, y);
    case Op::Div:
      return b.div(x, y);
    case Op::And:
      return b.band(x, y);
    case Op::Or:
      return b.bor(x, y);
    case Op::Xor:
      return b.bxor(x, y);
    case Op::Shl:
      return b.shl(x, y);
    case Op::Lshr:
      return b.lshr(x, y);
    default:
      return b.ashr(x, y);
  }
}

void test_arith() {
  for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div})
    for (int W : {2, 4, 8}) {
      if (W == 2)
        pairs(
            op_name(op), Type::F64, Type::F64, kNF, 2,
            [op](Builder& b, Value x, Value y) { return binop(b, op, x, y); });
      pairs(op_name(op), Type::F64V, Type::F64V, 24, W,
            [op](Builder& b, Value x, Value y) { return binop(b, op, x, y); });
    }
  for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div, Op::And, Op::Or, Op::Xor,
                Op::Shl, Op::Lshr, Op::Ashr})
    for (Type t : {Type::I32, Type::I64})
      pairs(op_name(op), t, t, kNI, 2,
            [op](Builder& b, Value x, Value y) { return binop(b, op, x, y); });
  for (Op op : {Op::Add, Op::Sub, Op::And, Op::Or, Op::Xor})
    for (int W : {2, 4, 8})
      pairs(op_name(op), Type::I64V, Type::I64V, 16, W,
            [op](Builder& b, Value x, Value y) { return binop(b, op, x, y); });
  // i64v shifts by constant counts (masked to 6 bits).
  for (int W : {2, 4, 8})
    for (Op op : {Op::Shl, Op::Lshr})
      unary(std::string(op_name(op)) + " const", Type::I64V, 18, W,
            [op](Builder& b, Value x, int i) {
              const int64_t counts[] = {0, 1, 7, 31, 32, 63, 64, 65, -1};
              return binop(b, op, x, b.ci64(counts[i % 9]));
            });
  // Mask logic.
  for (int W : {2, 4})
    for (Op op : {Op::And, Op::Or, Op::Xor})
      pairs(std::string(op_name(op)) + " mv", Type::F64V, Type::MV, 6, W,
            [op](Builder& b, Value x, Value y) {
              return binop(b, op, b.cmp(Cond::Lt, x, y),
                           b.cmp(Cond::Uno, x, y));
            });
}

void test_unary() {
  for (Op op : {Op::Neg, Op::Abs, Op::Sqrt, Op::Floor, Op::Ceil, Op::Trunc,
                Op::Round, Op::RoundEven})
    for (Type t : {Type::F64, Type::F64V})
      for (int W : {2, 4, 8}) {
        if (t == Type::F64 && W != 2) continue;
        auto f = [op](Builder& b, Value x) {
          switch (op) {
            case Op::Neg:
              return b.neg(x);
            case Op::Abs:
              return b.abs(x);
            case Op::Sqrt:
              return b.sqrt(x);
            case Op::Floor:
              return b.floor(x);
            case Op::Ceil:
              return b.ceil(x);
            case Op::Trunc:
              return b.trunc(x);
            case Op::Round:
              return b.round(x);
            default:
              return b.round_even(x);
          }
        };
        unary(op_name(op), t, 64, W,
              [&](Builder& b, Value x, int) { return f(b, x); });
        // Rounding near the halfway points and at large magnitudes.
        check(
            std::string(op_name(op)) + " grid " + type_name(t) +
                " W=" + std::to_string(W),
            [&](Builder& b) {
              int o = 0;
              for (int k = -24; k <= 24 && o < slots(t, W); ++k)
                for (double d :
                     {0.0, 0.25, 0.4999999999999999, 0.5, 0.5000000000000001}) {
                  if (o >= slots(t, W)) break;
                  const double big = k % 7 == 0 ? 4503599627370496.0 : 0.0;
                  // Added at run time so that the optimizer cannot fold it.
                  Value x = b.add(
                      b.cf64(k * 0.5 + (k < 0 ? -d : d) + (k < 0 ? -big : big)),
                      ld(b, Type::F64, 0));
                  if (t == Type::F64V) x = b.splat(x);
                  st(b, f(b, x), o++);
                }
              b.ret();
            },
            Type::Void, W);
      }
  for (Type t : {Type::I32, Type::I64})
    unary("neg", t, kNI, 2, [](Builder& b, Value x, int) { return b.neg(x); });
}

void test_fma() {
  for (int k = 0; k < 4; ++k)
    for (Type t : {Type::F64, Type::F64V})
      for (int W : {2, 4, 8}) {
        if (t == Type::F64 && W != 2) continue;
        check(
            std::string("fma ") + std::to_string(k) + " " + type_name(t) +
                " W=" + std::to_string(W),
            [&](Builder& b) {
              // Seeded here: bodies run again for the Win64 variant.
              Rng r(77 + (uint64_t)k);
              const int n = std::min(slots(t, W), 64);
              for (int i = 0; i < n; ++i) {
                // Signed zeros and exact cancellation separate a fused
                // negation from a negated result.
                const int x = (int)r.below(kNF), y = (int)r.below(kNF),
                          z = (int)r.below(kNF);
                Value a = ld(b, t, x), c = ld(b, t, z);
                Value bb = i % 5 == 0 ? b.neg(a) : ld(b, t, y);
                if (i % 7 == 0) c = b.mul(a, bb);
                st(b, b.fma(a, bb, c, (FmaKind)k), i);
              }
              b.ret();
            },
            Type::Void, W);
      }
}

void test_cmp_select() {
  for (int c = 0; c < 10; ++c)
    for (Type t : {Type::I32, Type::I64})
      pairs(std::string("cmp ") + cond_name((Cond)c), t, Type::I32, kNI, 2,
            [c](Builder& b, Value x, Value y) { return b.cmp((Cond)c, x, y); });
  const Cond fc[] = {Cond::Eq, Cond::Ne, Cond::Lt,  Cond::Le,
                     Cond::Gt, Cond::Ge, Cond::Ord, Cond::Uno};
  for (Cond c : fc) {
    pairs(std::string("cmp ") + cond_name(c), Type::F64, Type::I32, kNF, 2,
          [c](Builder& b, Value x, Value y) { return b.cmp(c, x, y); });
    for (int W : {2, 4, 8})
      pairs(std::string("cmp ") + cond_name(c), Type::F64V, Type::MV, 24, W,
            [c](Builder& b, Value x, Value y) { return b.cmp(c, x, y); });
    // A compare that feeds a branch.
    check(std::string("cmp branch ") + cond_name(c), [&](Builder& b) {
      for (int i = 0; i < 12; ++i) {
        Value x = ld(b, Type::F64, i), y = ld(b, Type::F64, (i * 5 + 3) % kNF);
        Block t = b.block(), f = b.block(), j = b.block({Type::I64});
        b.br_cond(b.cmp(c, x, y), t, {}, f, {});
        b.set_block(t);
        b.br(j, {b.ci64(1000 + i)});
        b.set_block(f);
        b.br(j, {b.ci64(-i)});
        b.set_block(j);
        st(b, b.param(j, 0), i);
      }
      b.ret();
    });
  }
  for (Type t :
       {Type::I32, Type::I64, Type::F64, Type::F64V, Type::I64V, Type::MV})
    for (int W : {2, 4}) {
      if (!is_vector(t) && W != 2) continue;
      check(
          std::string("select ") + type_name(t) + " W=" + std::to_string(W),
          [&](Builder& b) {
            const Type src = t == Type::MV ? Type::F64V : t;
            for (int i = 0; i < 12; ++i) {
              Value x = ld(b, src, i), y = ld(b, src, i + 5);
              if (t == Type::MV) {
                x = b.cmp(Cond::Lt, x, y);
                y = b.cmp(Cond::Ord, y, y);
              }
              Value c = b.cmp(Cond::Ult, ld(b, Type::I32, i),
                              ld(b, Type::I32, i + 3));
              st(b, b.select(c, x, y), i);
              st(b, b.select(c, x, x), 12 + i);
            }
            b.ret();
          },
          Type::Void, W);
    }
  for (Type t : {Type::F64V, Type::I64V, Type::MV})
    for (int W : {2, 4, 8})
      check(
          std::string("vselect ") + type_name(t) + " W=" + std::to_string(W),
          [&](Builder& b) {
            for (int i = 0; i < slots(t, W); ++i) {
              const Type src = t == Type::MV ? Type::F64V : t;
              Value m = b.cmp(i % 2 ? Cond::Lt : Cond::Ne, ld(b, Type::F64V, i),
                              ld(b, Type::F64V, i + 7));
              Value x = ld(b, src, i + 1), y = ld(b, src, i + 2);
              if (t == Type::MV) {
                x = b.cmp(Cond::Gt, x, y);
                y = b.cmp(Cond::Uno, y, y);
              }
              st(b, b.vselect(m, x, y), i);
            }
            b.ret();
          },
          Type::Void, W);
}

void test_conversions() {
  using U = std::function<Value(Builder&, Value, int)>;
  unary("f64_to_i32", Type::F64, 64, 2,
        U([](Builder& b, Value x, int) { return b.f64_to_i32(x); }));
  unary("f64_to_i64", Type::F64, 64, 2,
        U([](Builder& b, Value x, int) { return b.f64_to_i64(x); }));
  unary("i32_to_f64", Type::I32, kNI, 2,
        U([](Builder& b, Value x, int) { return b.i32_to_f64(x); }));
  unary("i64_to_f64", Type::I64, kNI, 2,
        U([](Builder& b, Value x, int) { return b.i64_to_f64(x); }));
  unary("sext", Type::I32, kNI, 2,
        U([](Builder& b, Value x, int) { return b.sext(x); }));
  unary("zext", Type::I32, kNI, 2,
        U([](Builder& b, Value x, int) { return b.zext(x); }));
  unary("narrow", Type::I64, kNI, 2,
        U([](Builder& b, Value x, int) { return b.narrow(x); }));
  unary("bitcast f64>i64", Type::F64, 64, 2, U([](Builder& b, Value x, int) {
          return b.bitcast(b.select(b.cmp(Cond::Ord, x, x), x, b.cf64(0)),
                           Type::I64);
        }));
  unary("bitcast i64>f64", Type::I64, kNI, 2,
        U([](Builder& b, Value x, int) { return b.bitcast(x, Type::F64); }));
  for (int W : {2, 4, 8}) {
    unary("bitcast i64v>f64v", Type::I64V, 16, W,
          U([](Builder& b, Value x, int) {
            return b.bitcast(b.bitcast(x, Type::F64V), Type::I64V);
          }));
    unary("bitcast mv>i64v", Type::F64V, 16, W, U([](Builder& b, Value x, int) {
            return b.bitcast(b.cmp(Cond::Lt, x, b.splat(b.cf64(1.0))),
                             Type::I64V);
          }));
  }
  check("f64_to_int limits", [](Builder& b) {
    int o = 0;
    for (double d : {2147483647.0, 2147483647.5, 2147483648.0, -2147483648.0,
                     -2147483648.5, -2147483649.0, 9223372036854774784.0,
                     9223372036854775808.0, -9223372036854775808.0,
                     -9223372036854777856.0, -0.0, 0.99999, -0.99999}) {
      st(b, b.f64_to_i32(b.cf64(d)), o++);
      st(b, b.f64_to_i64(b.cf64(d)), o++);
      st(b, b.f64_to_i32(b.add(b.cf64(d), ld(b, Type::F64, 0))),
         o++);  // not folded
      st(b, b.f64_to_i64(b.add(b.cf64(d), ld(b, Type::F64, 0))), o++);
    }
    b.ret();
  });
}

void test_lanes() {
  for (int W : {2, 4, 8}) {
    const std::string w = " W=" + std::to_string(W);
    check(
        "splat/extract/insert" + w,
        [W](Builder& b) {
          int o = 0;
          for (int i = 0; i < 3; ++i) {
            Value f = ld(b, Type::F64, i * 9), n = ld(b, Type::I64, i * 4);
            st(b, b.splat(f), o++);
            st(b, b.splat(n), o++);
            Value v = ld(b, Type::F64V, i * 5), u = ld(b, Type::I64V, i * 3);
            for (int k = 0; k < W; ++k) {
              st(b, b.extract(v, k), 64 + o);
              st(b, b.extract(u, k), 64 + o);
              st(b, b.insert(v, f, k), o++);
              st(b, b.insert(u, n, k), o++);
            }
          }
          b.ret();
        },
        Type::Void, W);
    check(
        "hadd" + w,
        [](Builder& b) {
          for (int i = 0; i < 40; ++i) st(b, b.hadd(ld(b, Type::F64V, i)), i);
          b.ret();
        },
        Type::Void, W);
    check(
        "any/all" + w,
        [](Builder& b) {
          for (int i = 0; i < 40; ++i) {
            Value m = b.cmp(i % 3 ? Cond::Lt : Cond::Ord, ld(b, Type::F64V, i),
                            ld(b, Type::F64V, i + 1));
            st(b, b.any(m), 2 * i);
            st(b, b.all(m), 2 * i + 1);
          }
          Value one = b.add(b.splat(b.cf64(1.0)), ld(b, Type::F64V, 0));
          st(b, b.all(b.cmp(Cond::Eq, one, one)), 100);
          st(b, b.any(b.cmp(Cond::Uno, one, one)), 101);
          b.ret();
        },
        Type::Void, W);
  }
}

void test_memory() {
  check("addressing", [](Builder& b) {
    Value in = b.arg(0), out = b.arg(1);
    int o = 0;
    // [base + disp]: zero, small, negative, large (disp32).
    Value mid = b.add(in, b.ci64(512));
    for (int32_t d : {0, 8, -8, -512, 504})
      st(b, b.load(Type::F64, mid, d), o++);
    Value far = b.add(in, b.ci64(-1000000));
    st(b, b.load(Type::F64, far, 1000000 + 16), o++);
    st(b, b.load(Type::I64, b.add(far, b.ci64(512)), 1000000), o++);
    // i32 from the high half of a word, and an unaligned f64.
    st(b, b.load(Type::I32, in, 8 * 64 + 4), o++);
    st(b, b.load(Type::F64, in, 8 * 70 + 4), 70);
    // [base + idx << s] for every scale, positive and negative indices.
    for (int s = 0; s < 4; ++s)
      for (int64_t idx : {0, 3, -2}) {
        Value i = b.ci64(idx * (8 >> s));
        st(b, b.load_idx(Type::F64, mid, i, s), o++);
        st(b,
           b.load_idx(Type::I64, b.add(mid, b.ci64(256)),
                      b.add(i, b.band(ld(b, Type::I64, 0), b.ci64(0))), s),
           o++);
      }
    // Stores in every form and type.
    Value ob = b.add(out, b.ci64(8 * 200));
    b.store(ld(b, Type::I64, 17), ob, 0);
    b.store(ld(b, Type::I32, 18), ob, 12);
    b.store_idx(ld(b, Type::I64, 19), ob, b.ci64(2), 3);
    b.store_idx(ld(b, Type::I32, 20), ob, b.ci64(28), 0);
    b.store_idx(ld(b, Type::F64, 9), b.add(out, b.ci64(8 * 90)),
                ld(b, Type::I64, 2), 3);
    b.store(ld(b, Type::F64V, 3), out, 8 * 100);
    b.store_idx(ld(b, Type::I64V, 4), ob, b.ci64(4), 3);
    b.ret();
  });
  for (int W : {2, 4, 8})
    check_ms(
        "allocas W=" + std::to_string(W),
        [W](Builder& b, bool ms) {
          Value p = b.alloca_(64, 16), q = b.alloca_(24, 8),
                r = b.alloca_(4, 4);
          b.store(ld(b, Type::F64V, 1), p, 0);
          b.store(ld(b, Type::I64, 2), q, 8);
          b.store(ld(b, Type::I32, 3), r, 0);
          b.store(ld(b, Type::F64, 4), p, 8 * W);
          // Forwarded loads, then a call (which cannot see private allocas).
          st(b, b.load(Type::F64V, p, 0), 0);
          st(b, b.load(Type::I64, q, 8), 1);
          Value v = b.load(Type::I32, r, 0);
          const Helper& h = helpers()[6];
          b.call(ms ? h.ms : h.sysv, h.sig, {b.ci64(1)});
          st(b, v, 2);
          st(b, b.load(Type::F64, p, 8 * W), 3);
          st(b, b.load_idx(Type::F64, p, b.ci64(1), 3), 4);
          b.ret();
        },
        Type::Void, W);
}

Value call_h(Builder& b, bool ms, int h, const std::vector<Value>& args) {
  const Helper& H = helpers()[(size_t)h];
  return b.call(ms ? H.ms : H.sysv, H.sig, args);
}

void test_calls() {
  check_ms("call mix12 (stack args)", [](Builder& b, bool ms) {
    for (int k = 0; k < 3; ++k) {
      std::vector<Value> a;
      const std::vector<Type>& ts = helpers()[3].sig.args;
      for (size_t i = 0; i < ts.size(); ++i)
        a.push_back(ld(b, ts[i], (int)(i * 3 + (size_t)k)));
      st(b, call_h(b, ms, 3, a), k);
    }
    b.ret();
  });
  check_ms("call d10 and i10", [](Builder& b, bool ms) {
    std::vector<Value> d, n;
    for (int i = 0; i < 10; ++i) {
      d.push_back(ld(b, Type::F64, i + 2));
      n.push_back(ld(b, Type::I32, i + 4));
    }
    st(b, call_h(b, ms, 4, d), 0);
    st(b, call_h(b, ms, 5, n), 1);
    b.ret();
  });
  for (int W : {2, 4})
    check_ms(
        "live across calls W=" + std::to_string(W),
        [](Builder& b, bool ms) {
          std::vector<Value> fs, is, vs;
          for (int i = 0; i < 24; ++i) fs.push_back(ld(b, Type::F64, i));
          for (int i = 0; i < 24; ++i) is.push_back(ld(b, Type::I64, i));
          for (int i = 0; i < 10; ++i) vs.push_back(ld(b, Type::F64V, i));
          Value c = call_h(b, ms, 7,
                           {fs[3]});  // clobbers every caller-saved register
          c = b.add(c, call_h(b, ms, 0, {fs[1], fs[2]}));
          Value n = call_h(b, ms, 1, {is[1], is[2]});
          for (int i = 0; i < 24; ++i) {
            st(b, b.add(fs[(size_t)i], c), i);
            st(b, b.add(is[(size_t)i], n), i);
          }
          for (int i = 0; i < 10; ++i) st(b, vs[(size_t)i], 4 + i);
          b.ret();
        },
        Type::Void, W);
  check_ms(
      "calls in a loop",
      [](Builder& b, bool ms) {
        Value acc0 = ld(b, Type::F64, 2), n0 = b.ci64(0);
        Block loop = b.block({Type::F64, Type::I64}),
              done = b.block({Type::F64});
        b.br(loop, {acc0, n0});
        b.set_block(loop);
        Value acc = b.param(loop, 0), n = b.param(loop, 1);
        Value acc2 = call_h(b, ms, 0, {acc, b.i64_to_f64(n)});
        call_h(b, ms, 6, {n});
        Value n2 = b.add(n, b.ci64(1));
        b.br_cond(b.cmp(Cond::Lt, n2, b.ci64(9)), loop, {acc2, n2}, done,
                  {acc2});
        b.set_block(done);
        b.ret(b.param(done, 0));
      },
      Type::F64);
  for (Type rt : {Type::I32, Type::I64, Type::F64})
    check_ms(
        std::string("call result ") + type_name(rt),
        [rt](Builder& b, bool ms) {
          Value r =
              rt == Type::F64
                  ? call_h(b, ms, 0, {ld(b, Type::F64, 6), ld(b, Type::F64, 2)})
              : rt == Type::I64
                  ? call_h(b, ms, 1, {ld(b, Type::I64, 5), ld(b, Type::I64, 9)})
                  : call_h(b, ms, 2,
                           {ld(b, Type::I32, 3), ld(b, Type::F64, 2),
                            ld(b, Type::I64, 4)});
          b.ret(r);
        },
        rt);
}

void test_pressure_loops() {
  for (int W : {2, 4})
    check(
        "pressure W=" + std::to_string(W),
        [](Builder& b) {
          std::vector<Value> f, n, v;
          for (int i = 0; i < 48; ++i)
            f.push_back(b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 3)));
          for (int i = 0; i < 48; ++i)
            n.push_back(b.mul(ld(b, Type::I64, i), ld(b, Type::I64, i + 1)));
          for (int i = 0; i < 20; ++i)
            v.push_back(b.add(ld(b, Type::F64V, i), ld(b, Type::F64V, i + 2)));
          Value sf = b.cf64(0), sn = b.ci64(0), sv = b.splat(b.cf64(0));
          for (int i = 47; i >= 0; --i) {
            sf = b.add(sf, f[(size_t)i]);
            sn = b.bxor(sn, n[(size_t)i]);
          }
          for (int i = 0; i < 20; ++i) sv = b.sub(sv, v[(size_t)i]);
          st(b, sf, 0);
          st(b, sn, 0);
          st(b, sv, 1);
          b.ret();
        },
        Type::Void, W);
  // for i in 0..6: for j in 0..i: acc = fma(in[i + 2], in[j], acc); cnt += i ^
  // j
  check("nested loops", [](Builder& b) {
    Block outer = b.block({Type::I64, Type::F64, Type::I64}),
          inner = b.block({Type::I64, Type::I64, Type::F64, Type::I64}),
          next = b.block({Type::I64, Type::F64, Type::I64}),
          done = b.block({Type::F64, Type::I64});
    b.br(outer, {b.ci64(0), b.cf64(0), b.ci64(0)});
    b.set_block(outer);
    Value i = b.param(outer, 0), acc = b.param(outer, 1),
          cnt = b.param(outer, 2);
    b.br(inner, {i, b.ci64(0), acc, cnt});
    b.set_block(inner);
    Value ii = b.param(inner, 0), j = b.param(inner, 1), a = b.param(inner, 2),
          c = b.param(inner, 3);
    Value x = b.load_idx(Type::F64, b.arg(0), b.add(ii, b.ci64(2)), 3);
    Value y = b.load_idx(Type::F64, b.arg(0), j, 3);
    Value a2 = b.fma(x, y, a);
    Value c2 = b.add(c, b.bxor(ii, j));
    Value j2 = b.add(j, b.ci64(1));
    b.br_cond(b.cmp(Cond::Le, j2, ii), inner, {ii, j2, a2, c2}, next,
              {ii, a2, c2});
    b.set_block(next);
    Value i2 = b.add(b.param(next, 0), b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(7)), outer,
              {i2, b.param(next, 1), b.param(next, 2)}, done,
              {b.param(next, 1), b.param(next, 2)});
    b.set_block(done);
    st(b, b.param(done, 0), 0);
    st(b, b.param(done, 1), 0);
    b.ret();
  });
  // Swapping block parameters (a parallel-move cycle) in a loop.
  check("param swap cycle", [](Builder& b) {
    Block l = b.block({Type::F64, Type::F64, Type::I64, Type::I64, Type::I64}),
          d = b.block();
    b.br(l, {ld(b, Type::F64, 2), ld(b, Type::F64, 6), ld(b, Type::I64, 3),
             ld(b, Type::I64, 4), b.ci64(0)});
    b.set_block(l);
    Value x = b.param(l, 0), y = b.param(l, 1), p = b.param(l, 2),
          q = b.param(l, 3), k = b.param(l, 4);
    st(b, b.add(x, b.load(Type::F64, b.arg(1), 0)), 0);
    st(b, b.add(p, b.load(Type::I64, b.arg(1), 8 * 128)), 0);
    Value k2 = b.add(k, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, k2, b.ci64(5)), l, {y, x, q, p, k2}, d, {});
    b.set_block(d);
    st(b, y, 1);
    st(b, q, 1);
    b.ret();
  });
}

// Loop-carried values keep their registers: each loop below runs with no
// move on any edge that runs every trip (Code::edge_cost weighs a move
// by how often its edge runs, 8 per loop level and 1/64 in cold blocks,
// so the entry and exit moves stay below one trip's 8).
// - accumulators: acc' = x * x + acc, where the product (operand a) dies
//   at the add as well as acc; acc' must take acc's register.
// - header test: the exit reads the header's parameters, which would
//   keep them live through the body (close_loops passes them on).
// - cold join: a join in the loop whose cold predecessor is laid out
//   first; the join parameter must take the hot argument's register.
// The first and last read nothing after the loop, so that each needs one
// of these mechanisms.
// Then loops whose values do interfere (a swap, a counter read after its
// increment), and the shapes close_loops leaves alone or chains.
BuildFn loop_accumulators() {
  return [](Builder& b, bool) {
    Block l = b.block(
              {Type::I64, Type::F64V, Type::F64V, Type::F64V, Type::F64V}),
          d = b.block();
    Value z = b.splat(b.cf64(0));
    b.br(l, {b.ci64(0), z, z, z, z});
    b.set_block(l);
    Value i = b.param(l, 0);
    std::vector<Value> next = {Value{}};
    for (int k = 0; k < 4; ++k) {
      Value x = b.load_idx(Type::F64V, b.arg(0), b.add(i, b.ci64(k + 4)), 3);
      next.push_back(b.add(b.mul(x, x), b.param(l, 1 + k)));
    }
    st(b, b.add(next[1], next[2]), 0);
    st(b, b.add(next[3], next[4]), 1);
    // The counter is incremented last: i dies there, so i + 1 can take
    // its register.
    next[0] = b.add(i, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, next[0], b.ci64(9)), l, next, d, {});
    b.set_block(d);
    b.ret();
  };
}
BuildFn loop_header_test() {
  return [](Builder& b, bool) {
    Block h = b.block({Type::I64, Type::F64, Type::F64, Type::I64}),
          body = b.block(), d = b.block();
    b.br(h, {b.ci64(0), b.cf64(0), b.cf64(1), b.ci64(0)});
    b.set_block(h);
    Value i = b.param(h, 0), s = b.param(h, 1), q = b.param(h, 2),
          n = b.param(h, 3);
    b.br_cond(b.cmp(Cond::Lt, i, b.ci64(7)), body, {}, d, {});
    b.set_block(body);
    Value x = b.load_idx(Type::F64, b.arg(0), i, 3);
    Value m = b.load_idx(Type::I64, b.arg(0), b.add(i, b.ci64(64)), 3);
    b.br(h, {b.add(i, b.ci64(1)), b.add(s, x), b.add(b.mul(x, x), q),
             b.bxor(n, m)});
    b.set_block(d);
    st(b, s, 0);
    st(b, q, 1);
    st(b, n, 0);
    b.ret();
  };
}
BuildFn loop_cold_join() {
  return [](Builder& b, bool) {
    Block h = b.block({Type::I64, Type::F64, Type::F64}), body = b.block(),
          cold = b.block(), hot = b.block(),
          join = b.block({Type::F64, Type::F64}), d = b.block();
    b.set_cold(cold);
    b.br(h, {b.ci64(0), b.cf64(0), b.cf64(0)});
    b.set_block(h);
    Value i = b.param(h, 0), a = b.param(h, 1), c = b.param(h, 2);
    b.br_cond(b.cmp(Cond::Lt, i, b.ci64(20)), body, {}, d, {});
    b.set_block(body);
    Value x = b.load_idx(Type::F64, b.arg(0), i, 3);
    b.br_cond(b.cmp(Cond::Lt, x, b.cf64(-1e300)), cold, {}, hot, {});
    b.set_block(cold);
    b.br(join, {b.mul(a, x), b.mul(c, x)});
    b.set_block(hot);
    b.br(join, {b.add(a, x), b.sub(c, x)});
    b.set_block(join);
    Value a2 = b.param(join, 0), c2 = b.param(join, 1);
    st(b, a2, 0);
    st(b, c2, 1);
    b.br(h, {b.add(i, b.ci64(1)), a2, c2});
    b.set_block(d);
    b.ret();
  };
}

void test_loop_copies() {
  const struct {
    const char* name;
    BuildFn body;
  } loops[] = {{"accumulators", loop_accumulators()},
               {"header test", loop_header_test()},
               {"cold join", loop_cold_join()}};
  for (const auto& l : loops) {
    check_ms(std::string("loop copies: ") + l.name, l.body);
    check_ms(std::string("loop copies: ") + l.name + " W=4", l.body, Type::Void,
             4);
    for (const Target& t :
         {Target::a64_neon(Abi::AAPCS64), Target::a64_neon(Abi::Apple64),
          Target::x64_sse2(Abi::SysV), Target::x64_sse41(Abi::Win64),
          Target::x64_avx2(Abi::SysV), Target::x64_avx2(Abi::Win64)}) {
      Function fn;
      build_fn(fn, l.body, Sig{Type::Void, {Type::I64, Type::I64}},
               t.f64_lanes(), false);
      Code code;
      std::string err;
      expect(compile(fn, t, code, &err), "compile: " + err);
      expect(code.edge_cost < 8,
             std::string("no move on a hot loop edge: ") + l.name + " on " +
                 t.name() + " (edge cost " + std::to_string(code.edge_cost) +
                 ", " + std::to_string(code.edge_moves) + " moves)");
    }
  }

  // Values that do interfere: a parallel-move swap and a counter read
  // after its increment.
  check("loop copies: swap", [](Builder& b) {
    Block h = b.block({Type::I64, Type::F64, Type::F64}), d = b.block();
    b.br(h, {b.ci64(0), ld(b, Type::F64, 2), ld(b, Type::F64, 5)});
    b.set_block(h);
    Value i = b.param(h, 0), x = b.param(h, 1), y = b.param(h, 2);
    Value i2 = b.add(i, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(5)), h, {i2, b.add(y, x), x}, d, {});
    b.set_block(d);
    st(b, x, 0);
    st(b, y, 1);
    b.ret();
  });
  check("loop copies: counter read after increment", [](Builder& b) {
    Block h = b.block({Type::I64, Type::F64}), d = b.block();
    b.br(h, {b.ci64(0), b.cf64(0)});
    b.set_block(h);
    Value i = b.param(h, 0), s = b.param(h, 1);
    Value i2 = b.add(i, b.ci64(1));
    Value s2 = b.add(s, b.load_idx(Type::F64, b.arg(0), i, 3));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(6)), h, {i2, s2}, d, {});
    b.set_block(d);
    st(b, s2, 0);
    st(b, i, 0);
    b.ret();
  });

  // close_loops: a value read after two nested loops leaves through both
  // exits; a block that two exit edges enter, and a join after two exits,
  // keep reading the loop's own value.
  auto nested = [](Builder& b, bool) {
    // do { for (i = 0; i < 3; ++i) s += x[i + j]; } while (++j < 4)
    Block outer = b.block({Type::I64, Type::F64}),
          inner = b.block({Type::I64, Type::F64}), body = b.block(),
          latch = b.block(), d = b.block();
    b.br(outer, {b.ci64(0), b.cf64(0)});
    b.set_block(outer);
    Value j = b.param(outer, 0);
    b.br(inner, {b.ci64(0), b.param(outer, 1)});
    b.set_block(inner);
    Value i = b.param(inner, 0), s = b.param(inner, 1);
    b.br_cond(b.cmp(Cond::Lt, i, b.ci64(3)), body, {}, latch, {});
    b.set_block(body);
    Value x = b.load_idx(Type::F64, b.arg(0), b.add(i, j), 3);
    b.br(inner, {b.add(i, b.ci64(1)), b.add(s, x)});
    b.set_block(latch);
    Value j2 = b.add(j, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, j2, b.ci64(4)), outer, {j2, s}, d, {});
    b.set_block(d);
    st(b, s, 0);
    st(b, b.mul(s, s), 1);
    b.ret();
  };
  // A loop left early (to e1, at i == e) or at its end (to e2), both then
  // to j; and a loop whose two exit edges enter one block x, from h2 (at
  // k == e) or from b2. e = 5 takes the early exits, e = 99 the others.
  auto two_exits = [](int e) {
    return [e](Builder& b, bool) {
      Block h = b.block({Type::I64, Type::F64}), body = b.block(),
            e1 = b.block(), e2 = b.block(), j = b.block();
      b.br(h, {b.ci64(0), b.cf64(0)});
      b.set_block(h);
      Value i = b.param(h, 0), s = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, b.ci64(9)), body, {}, e2, {});
      b.set_block(body);
      Value s2 = b.add(s, b.load_idx(Type::F64, b.arg(0), i, 3));
      b.br_cond(b.cmp(Cond::Eq, i, b.ci64(e)), e1, {}, h,
                {b.add(i, b.ci64(1)), s2});
      b.set_block(e1);
      st(b, s2, 2);
      b.br(j);
      b.set_block(e2);
      b.br(j);
      b.set_block(j);
      st(b, s, 0);
      Block h2 = b.block({Type::I64, Type::I64}), b2 = b.block(), x = b.block();
      b.br(h2, {b.ci64(0), b.ci64(1)});
      b.set_block(h2);
      Value k = b.param(h2, 0), p = b.param(h2, 1);
      Value m = b.load_idx(Type::I64, b.arg(0), b.add(k, b.ci64(64)), 3);
      Value p2 = b.mul(p, m);
      Value k2 = b.add(k, b.ci64(1));
      b.br_cond(b.cmp(Cond::Eq, k2, b.ci64(e)), x, {}, b2, {});
      b.set_block(b2);
      b.br_cond(b.cmp(Cond::Lt, k2, b.ci64(30)), h2, {k2, p2}, x, {});
      b.set_block(x);
      st(b, b.add(p, k), 1);
      b.ret();
    };
  };
  // A constant and an alloca built in a loop and used after it stay as
  // they are: a vector shift takes only a constant count.
  check("close_loops: constant and alloca from a loop", [](Builder& b) {
    Block h = b.block({Type::I64}), d = b.block();
    b.br(h, {b.ci64(0)});
    b.set_block(h);
    Value i = b.param(h, 0);
    Value k = b.ci64(3);
    Value a = b.alloca_(16);
    b.store(i, a, 0);
    Value i2 = b.add(i, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(4)), h, {i2}, d, {});
    b.set_block(d);
    st(b, b.shl(ld(b, Type::I64V, 1), k), 0);
    st(b, b.load(Type::I64, a, 0), 1);
    b.ret();
  });
  check_ms("close_loops: nested", nested);
  check_ms("close_loops: two exits, early", two_exits(5));
  check_ms("close_loops: two exits, late", two_exits(99));
  {
    Function fn;
    build_fn(fn, nested, Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    close_loops(fn);
    std::string err;
    expect(verify(fn, &err), "close_loops nested: verify: " + err);
    // s goes from the inner loop to the latch, then out to d.
    expect(fn.blocks[4].params.size() == 1 && fn.blocks[5].params.size() == 1,
           "close_loops nested: one parameter in each exit\n" + dump(fn));
  }
  {
    Function fn;
    build_fn(fn, two_exits(5), Sig{Type::Void, {Type::I64, Type::I64}}, 2,
             false);
    close_loops(fn);
    std::string err;
    expect(verify(fn, &err), "close_loops two exits: verify: " + err);
    // e1 reads s2 (defined in the loop): one parameter. e2 reads
    // nothing; the join j, which no exit dominates, reads s itself. Both
    // exit edges of h2's loop enter x, so x has none.
    expect(fn.blocks[3].params.size() == 1 && fn.blocks[4].params.empty() &&
               fn.blocks[5].params.empty() && fn.blocks[8].params.empty(),
           "close_loops two exits: parameters\n" + dump(fn));
  }
  {
    // Two calls that share one argument record in extra (verify allows
    // it), each in its own exit of a loop and both reading the loop's i:
    // each must come to read its own exit's parameter.
    Function fn;
    build_fn(
        fn,
        [](Builder& b, bool) {
          Block h = b.block({Type::I64}), body = b.block(), x = b.block(),
                y = b.block();
          b.br(h, {b.ci64(0)});
          b.set_block(h);
          Value i = b.param(h, 0);
          b.br_cond(b.cmp(Cond::Lt, i, b.ci64(4)), body, {}, x, {});
          b.set_block(body);
          Value i2 = b.add(i, b.ci64(1));
          b.br_cond(b.cmp(Cond::Eq, i2, b.ci64(7)), y, {}, h, {i2});
          b.set_block(x);
          st(b, call_h(b, false, 1, {i, i}), 0);
          b.ret();
          b.set_block(y);
          st(b, call_h(b, false, 1, {i, i}), 1);
          b.ret();
        },
        Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    uint32_t calls[2], nc = 0;
    for (uint32_t id = 0; id < (uint32_t)fn.insts.size(); ++id)
      if (fn.insts[id].op == Op::Call && nc < 2) calls[nc++] = id;
    expect(nc == 2, "close_loops shared call record: two calls");
    if (nc == 2) {
      fn.insts[calls[1]].a = fn.insts[calls[0]].a;
      const uint32_t at = fn.insts[calls[0]].a;
      const uint32_t target[2] = {fn.extra[at], fn.extra[at + 1]};
      std::string err;
      expect(verify(fn, &err), "close_loops shared call record: input: " + err);
      close_loops(fn);
      for (uint32_t c : calls) {
        const uint32_t a = fn.insts[c].a;
        expect(fn.extra[a] == target[0] && fn.extra[a + 1] == target[1],
               "close_loops shared call record: the call keeps its target");
      }
      expect(verify(fn, &err), "close_loops shared call record: verify: " +
                                   err + "\n" + dump(fn));
    }
  }
  // A branch to T(v) or F(): the hints for T's parameter must read only
  // the edge into T (F's edge has no arguments).
  check("hints: branch with arguments on one edge only", [](Builder& b) {
    Block t = b.block({Type::I64}), f = b.block();
    Value v = ld(b, Type::I64, 1);
    b.br_cond(b.cmp(Cond::Lt, v, b.ci64(0)), t, {v}, f, {});
    b.set_block(t);
    st(b, b.param(t, 0), 0);
    b.ret();
    b.set_block(f);
    st(b, b.add(v, b.ci64(1)), 0);
    b.ret();
  });
}

// Cold blocks: slow paths that rejoin the hot code, inside a loop and with
// many values live across them, a cold block that only cold blocks reach,
// and a cold exit. They are laid out after the hot code, with their
// allocation next to the block that branches to them.
void test_cold_blocks() {
  for (int W : {2, 4})
    check_ms(
        "cold slow paths W=" + std::to_string(W),
        [](Builder& b, bool ms) {
          std::vector<Value> live;
          for (int i = 0; i < 20; ++i) live.push_back(ld(b, Type::F64, i));
          Value vv = ld(b, Type::F64V, 1);
          Block head = b.block({Type::I64, Type::F64}), body = b.block(),
                slow = b.block(), slow2 = b.block(),
                join = b.block({Type::F64}), done = b.block();
          b.set_cold(slow);
          b.br(head, {b.ci64(0), b.cf64(0)});
          b.set_block(head);
          Value k = b.param(head, 0), acc = b.param(head, 1);
          b.br_cond(b.cmp(Cond::Lt, k, b.ci64(6)), body, {}, done, {});
          b.set_block(body);
          Value x = b.load_idx(Type::F64, b.arg(0), k, 3);
          // Slow when x < 0: a helper call that clobbers every caller-saved
          // register, then (only cold blocks reach slow2) one more.
          b.br_cond(b.cmp(Cond::Lt, x, b.cf64(0)), slow, {}, join,
                    {b.mul(x, live[(size_t)(0)])});
          b.set_block(slow);
          Value c = call_h(b, ms, 7, {x});
          b.br(slow2);
          b.set_block(slow2);
          b.br(join, {b.add(c, call_h(b, ms, 0, {x, live[1]}))});
          b.set_block(join);
          Value t = b.add(acc, b.param(join, 0));
          b.br(head, {b.add(k, b.ci64(1)), t});
          b.set_block(done);
          Value s = acc;
          for (Value v : live) s = b.add(s, v);
          st(b, s, 0);
          st(b, b.add(vv, b.splat(acc)), 1);
          b.ret();
        },
        Type::Void, W);
  check("cold return", [](Builder& b) {
    Block bad = b.block(), ok = b.block();
    b.set_cold(bad);
    Value x = ld(b, Type::F64, 3);
    b.br_cond(b.cmp(Cond::Gt, x, b.cf64(0)), bad, {}, ok, {});
    b.set_block(bad);
    st(b, b.sqrt(x), 0);
    b.ret();
    b.set_block(ok);
    st(b, b.neg(x), 0);
    b.ret();
  });
}

// A compare that only a conditional branch reads becomes a compare and a
// branch: every condition on f64 (NaN among the inputs) and integers,
// branching on true and on false (the block layouts differ).
void test_branch_on_compare() {
  const Cond fconds[] = {Cond::Eq, Cond::Ne, Cond::Lt,  Cond::Le,
                         Cond::Gt, Cond::Ge, Cond::Ord, Cond::Uno};
  const Cond iconds[] = {Cond::Eq, Cond::Ne,  Cond::Lt,  Cond::Le,  Cond::Gt,
                         Cond::Ge, Cond::Ult, Cond::Ule, Cond::Ugt, Cond::Uge};
  for (Type t : {Type::F64, Type::I32, Type::I64}) {
    const Cond* cs = t == Type::F64 ? fconds : iconds;
    const int nc = t == Type::F64 ? 8 : 10;
    for (int k = 0; k < nc; ++k)
      for (bool yes_first : {true, false})
        check(std::string("branch on ") + cond_name(cs[k]) + " " +
                  type_name(t) + (yes_first ? " yes-first" : " no-first"),
              [&, k, yes_first, t](Builder& b) {
                // f64 slot 11 is NaN; pairs 4 and 5 compare a slot with
                // itself.
                const int xs[] = {1, 11, 8, 15, 22, 11};
                const int ys[] = {2, 7, 11, 17, 22, 11};
                for (int pair = 0; pair < 6; ++pair) {
                  const Value x = ld(b, t, xs[pair]);
                  const Value y = ld(b, t, ys[pair]);
                  Block yes, no;
                  if (yes_first) {
                    yes = b.block();
                    no = b.block();
                  } else {
                    no = b.block();
                    yes = b.block();
                  }
                  const Block join = b.block({Type::F64});
                  b.br_cond(b.cmp(cs[k], x, y), yes, {}, no, {});
                  b.set_block(yes);
                  b.br(join, {b.cf64(1.0)});
                  b.set_block(no);
                  b.br(join, {b.cf64(2.0)});
                  b.set_block(join);
                  st(b, b.param(join, 0), pair);
                }
                b.ret();
              });
  }
}

// A compare that only the Select right after it reads: x64 compares and
// branches on the flags. Every f64 condition, on +0 against -0, NaN on
// either side and equal operands, selecting the compared values themselves
// (the result may take an operand's register), other values, immediates,
// and with eight results live at once.
void test_select_on_compare() {
  const Cond fconds[] = {Cond::Eq, Cond::Ne, Cond::Lt,  Cond::Le,
                         Cond::Gt, Cond::Ge, Cond::Ord, Cond::Uno};
  // f64 slots: 0 +0, 1 -0, 11 NaN, 7 2.5, 9 +inf.
  const int xs[] = {0, 1, 11, 7, 7, 11, 9, 0};
  const int ys[] = {1, 0, 7, 11, 7, 11, 9, 0};
  for (Cond c : fconds)
    for (int form = 0; form < 5; ++form)
      check(std::string("select on ") + cond_name(c) + " form " +
                std::to_string(form),
            [&, c, form](Builder& b) {
              std::vector<Value> held;
              for (int pair = 0; pair < 8; ++pair) {
                const Value x = ld(b, Type::F64, xs[pair]);
                const Value y = ld(b, Type::F64, ys[pair]);
                const Value k = b.cmp(c, x, y);
                Value r;
                switch (form) {
                  case 0:
                    r = b.select(k, x, y);
                    break;
                  case 1:
                    r = b.select(k, ld(b, Type::F64, 6), ld(b, Type::F64, 3));
                    break;
                  case 2:
                    r = b.select(k, x, b.cf64(-3.5));
                    break;
                  case 3:
                    r = b.select(k, b.cf64(4.25), y);
                    break;
                  default:
                    r = b.select(k, y, x);
                    break;
                }
                if (form == 4)
                  held.push_back(b.add(r, x));
                else
                  st(b, r, pair);
              }
              for (size_t i = 0; i < held.size(); ++i) st(b, held[i], (int)i);
              b.ret();
            });
}

// A Select of every type on a scalar compare of every type that only it
// reads: the compare sets the flags and the select reads them (on x86-64
// an integer Select on an f64 Eq or Ne does not fuse). Operands are the
// compared values where the types match (so the result may take a dying
// compare operand's register), other values, constant 0 and another
// constant, with ten results live at once; the harness adds spills. The
// last two pairs compare +0 and NaN (or 0x80000000) with a constant (-2
// for integers, so that signed and unsigned conditions differ). Every condition
// that the verifier allows for the compare's type is covered. Fused code is
// smaller than the same select on a compare result that it must test.
void test_select_on_any_compare() {
  const Type cts[] = {Type::I32, Type::I64, Type::F64};
  const Type rts[] = {Type::I32,  Type::I64,  Type::F64,
                      Type::F64V, Type::I64V, Type::MV};
  const std::vector<Cond> fconds = {Cond::Eq, Cond::Ne, Cond::Lt,  Cond::Le,
                                    Cond::Gt, Cond::Ge, Cond::Ord, Cond::Uno};
  const std::vector<Cond> iconds = {Cond::Eq,  Cond::Ne, Cond::Lt,  Cond::Le,
                                    Cond::Gt,  Cond::Ge, Cond::Ult, Cond::Ule,
                                    Cond::Ugt, Cond::Uge};
  // f64 slots: 0 +0, 1 -0, 11 NaN, 7 2.5, 9 +inf; pairs 2, 3, 5 and 9
  // hold a NaN. Integer pairs 4 and 5 compare a value with itself; slot 11
  // is 0x80000000, negative as an i32. ys[8] and ys[9] are unused.
  const int xs[] = {0, 1, 11, 7, 7, 11, 3, 0, 0, 11};
  const int ys[] = {1, 0, 7, 11, 7, 11, 2, 9, 0, 0};
  for (Type ct : cts)
    for (Type rt : rts)
      for (Cond c : ct == Type::F64 ? fconds : iconds) {
        // A value of type rt from slot i (masks from a vector compare).
        auto val = [rt](Builder& b, int i) {
          if (rt != Type::MV) return ld(b, rt, i);
          return b.cmp(i % 2 ? Cond::Lt : Cond::Ord, ld(b, Type::F64V, i),
                       ld(b, Type::F64V, i + 3));
        };
        auto zero = [rt](Builder& b) {
          switch (rt) {
            case Type::I32:
              return b.ci32(0);
            case Type::I64:
              return b.ci64(0);
            case Type::F64:
              return b.cf64(0.0);
            default:
              if (rt == Type::F64V) return b.splat(b.cf64(0.0));
              const Value z = b.splat(b.ci64(0));
              return rt == Type::MV ? b.bitcast(z, rt) : z;
          }
        };
        auto other = [rt](Builder& b) {
          switch (rt) {
            case Type::I32:
              return b.ci32(-5);
            case Type::I64:
              return b.ci64(0x123456789);
            case Type::F64:
              return b.cf64(-3.5);
            default:
              if (rt == Type::F64V) return b.splat(b.cf64(4.25));
              const Value z = b.splat(b.ci64(-1));
              return rt == Type::MV ? b.bitcast(z, rt) : z;
          }
        };
        for (int W : {2, 4}) {
          if (!is_vector(rt) && W != 2) continue;
          check(
              std::string("select ") + type_name(rt) + " on " + type_name(ct) +
                  " " + cond_name(c) + " W=" + std::to_string(W),
              [&](Builder& b) {
                std::vector<Value> held;
                for (int pair = 0; pair < 10; ++pair) {
                  const Value x = ld(b, ct, xs[pair]);
                  const Value y = pair < 8          ? ld(b, ct, ys[pair])
                                  : ct == Type::I32 ? b.ci32(-2)
                                  : ct == Type::I64 ? b.ci64(-2)
                                                    : b.cf64(2.5);
                  // The Select's operands come first: the compare
                  // fuses only with the instruction right after it.
                  Value u, v;
                  switch (pair % 4) {
                    case 0:
                      u = rt == ct ? x : val(b, pair);
                      v = rt == ct ? y : val(b, 9);
                      break;
                    case 1:
                      u = zero(b);
                      v = val(b, pair + 1);
                      break;
                    case 2:
                      u = val(b, pair + 2);
                      v = pair < 4 ? zero(b) : other(b);
                      break;
                    default:
                      u = rt == ct ? y : val(b, 5);
                      v = rt == ct ? x : val(b, pair);
                      break;
                  }
                  const Value r = b.select(b.cmp(c, x, y), u, v);
                  held.push_back(r);
                }
                for (size_t i = 0; i < held.size(); ++i) st(b, held[i], (int)i);
                b.ret();
              },
              Type::Void, W);
        }
      }
  // Code size: the same instructions with a load between the compare and
  // the Select (which keeps them apart) and before the compare (fused).
  for (const Target& t :
       {Target::a64_neon(Abi::AAPCS64), Target::x64_sse41(Abi::SysV),
        Target::x64_avx2(Abi::Win64)})
    for (Type ct : cts)
      for (Type rt : {Type::I64, Type::F64, Type::F64V}) {
        size_t bytes[2] = {0, 0};
        for (int apart = 0; apart < 2; ++apart) {
          Function fn;
          build_fn(
              fn,
              [&](Builder& b, bool) {
                const Value u = ld(b, rt, 3), v = ld(b, rt, 4);
                const Value x = ld(b, ct, 1), y = ld(b, ct, 2);
                Value w;
                if (!apart) w = ld(b, Type::I64, 5);
                const Value k = b.cmp(Cond::Lt, x, y);
                if (apart) w = ld(b, Type::I64, 5);
                st(b, b.select(k, u, v), 0);
                st(b, w, 1);
                b.ret();
              },
              Sig{Type::Void, {Type::I64, Type::I64}}, t.f64_lanes(), false);
          Code code;
          std::string err;
          expect(compile(fn, t, code, &err), "compile: " + err);
          bytes[apart] = code.bytes.size();
        }
        expect(bytes[0] < bytes[1], std::string("fused select is smaller: ") +
                                        type_name(rt) + " on " + type_name(ct) +
                                        " on " + t.name() + " (" +
                                        std::to_string(bytes[0]) + " vs " +
                                        std::to_string(bytes[1]) + " bytes)");
      }
}

// Integer operands that the emitters encode as immediates, at the edges
// of each form's range, next to values just past them.
// --- values built again at their uses (Loc::Imm) ----------------------------

// n i64 values live at once, then their sum: more than there are general
// registers on any target.
void gp_burst(Builder& b, int n, int o) {
  std::vector<Value> t;
  for (int j = 0; j < n; ++j) t.push_back(ld(b, Type::I64, 1 + j));
  Value s = t[0];
  for (int j = 1; j < n; ++j) s = b.add(s, t[(size_t)j]);
  st(b, s, o);
}
// The same for vectors (F64V).
void vec_burst(Builder& b, int n, int o) {
  std::vector<Value> t;
  for (int j = 0; j < n; ++j) t.push_back(ld(b, Type::F64V, j));
  Value s = t[0];
  for (int j = 1; j < n; ++j) s = b.add(s, t[(size_t)j]);
  st(b, s, o);
}

const Target kRematTargets[] = {
    Target::x64_sse2(Abi::SysV), Target::x64_avx2(Abi::Win64),
    Target::a64_neon(Abi::AAPCS64), Target::a64_neon(Abi::Apple64)};

// Allocates fn for t (no optimizer, as compile() with optimize off).
bool alloc_for(const Function& fn, const Target& t, Allocation& a) {
  std::string err;
  const bool ok = allocate(fn, reg_info(t), 0, a, &err);
  expect(ok, std::string("allocate on ") + t.name() + ": " + err);
  return ok;
}

// Under register pressure an alloca, a splat of a constant and Add(base,
// k) are built again at each use instead of taking stack slots, when base
// outlives the Add. Where base dies with the Add or before it, or the Add
// is passed to a block or a call, the Add keeps a slot: base's register
// may hold something else by then, or a parallel move may overwrite it.
void test_remat() {
  for (int W : {2, 4}) {
    Value slot, live, splat, zsplat, isplat, dead, same_end, to_block, to_call;
    // Big allocas first: `slot` then sits past add's 12-bit immediate on
    // a64, and is built with a move and an add of sp.
    auto body = [&](Builder& b, bool ms) {
      const Value base = b.arg(0);
      const Value big = b.alloca_(70000, 16);
      slot = b.alloca_(24, 8);
      b.store(ld(b, Type::F64, 2), slot, 0);
      b.store(ld(b, Type::F64, 3), slot, 16);
      b.store(ld(b, Type::F64, 4), big, 69992);
      live = b.add(base, b.ci64(8 * 5));
      splat = b.splat(b.cf64(2.5));
      zsplat = b.splat(b.cf64(0.0));             // xorpd; fmov from xzr
      isplat = b.splat(b.ci64(-0x123456789LL));  // i64 lanes
      const Value t = ld(b, Type::I64, 3), t2 = ld(b, Type::I64, 4);
      dead = b.add(t, b.ci64(100));      // t dies here
      same_end = b.add(t2, b.ci64(-7));  // t2 dies with it
      to_block = b.add(base, b.ci64(16));
      to_call = b.add(base, b.ci64(24));
      gp_burst(b, 40, 0);
      vec_burst(b, 40, 1);
      st(b, b.load(Type::F64, slot, 0), 2);
      st(b, b.load(Type::F64, slot, 16), 3);
      st(b, b.load(Type::F64, big, 69992), 4);
      st(b, b.load(Type::F64, live, 0), 5);
      st(b, b.mul(ld(b, Type::F64V, 9), splat), 6);
      st(b, b.sub(zsplat, ld(b, Type::F64V, 10)), 12);
      st(b, b.add(ld(b, Type::I64V, 11), isplat), 13);
      st(b, dead, 7);
      st(b, b.add(same_end, t2), 8);
      const Block next = b.block({Type::I64});
      b.br(next, {to_block});
      b.set_block(next);
      st(b, b.load(Type::F64, b.param(next, 0), 0), 9);
      // h_ll(a, 0) is 3a: pointers differ from run to run, so only the
      // difference of two results is stored.
      st(b,
         b.sub(call_h(b, ms, 1, {to_call, b.ci64(0)}),
               call_h(b, ms, 1, {base, b.ci64(0)})),
         10);
      st(b, b.load(Type::F64, base, 8 * 7), 11);  // base lives to here
      b.ret();
    };
    check_ms("remat under pressure W=" + std::to_string(W), body, Type::Void,
             W);
    for (const Target& t : kRematTargets) {
      if (t.f64_lanes() != W) continue;
      Function fn;
      build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, W, false);
      Allocation a;
      if (!alloc_for(fn, t, a)) continue;
      auto kind = [&](Value v) { return a.loc[v.id].kind; };
      const std::string on = std::string(" on ") + t.name();
      expect(kind(slot) == Loc::Imm, "alloca built at its uses" + on);
      // Both x86-64 and AArch64 build any constant splat in one instruction.
      expect(kind(splat) == Loc::Imm && kind(zsplat) == Loc::Imm &&
                 kind(isplat) == Loc::Imm,
             "splats of f64, zero and i64 constants built" + on);
      expect(kind(live) == Loc::Imm, "add of a live base built" + on);
      expect(kind(dead) != Loc::Imm, "add of a dead base not built" + on);
      expect(kind(same_end) != Loc::Imm,
             "add whose base dies with it not built" + on);
      expect(kind(to_block) != Loc::Imm, "branch argument not built" + on);
      expect(kind(to_call) != Loc::Imm, "call argument not built" + on);
      // Code for every target, even where this host cannot run it.
      for (bool opt : {false, true}) {
        Code code;
        std::string err;
        CompileOptions co;
        co.optimize = opt;
        expect(compile(fn, t, code, &err, co),
               "compile remat" + on + (opt ? " opt: " : ": ") + err);
        if (t.isa != Isa::A64 || opt) continue;
        // add xd, sp, xd (uxtx): an alloca beyond the immediate built in its
        // destination register alone.
        bool own = false;
        for (size_t i = 0; i + 4 <= code.bytes.size(); i += 4) {
          uint32_t w;
          std::memcpy(&w, &code.bytes[i], 4);
          own |= (w & 0xFFE0FFE0u) == 0x8B2063E0u && (w & 31) == (w >> 16 & 31);
        }
        expect(own, "a64 alloca beyond the immediate in one register" + on);
      }
    }
  }

  // After a call, codegen reloads a value saved around it, unless no
  // instruction reads the value before the next call. A use of an Add that
  // is built again (or folded into an address) reads that Add's base, so
  // it counts as a read of base. Here 12 values that cross more calls take
  // the callee-saved registers, so base lives in a register that the calls
  // do not preserve, saved once where it is defined; in the loop, the only
  // read of base between the two calls is through p.
  Value base, p;
  auto after_call = [&](Builder& b, bool ms) {
    const Value in = b.arg(0);
    std::vector<Value> hot;
    for (int i = 0; i < 12; ++i) hot.push_back(ld(b, Type::I64, 30 + i));
    auto loop = [&](int which) {
      Block head = b.block({Type::I64, Type::I64}), body = b.block(),
            done = b.block({Type::I64});
      b.br(head, {b.ci64(0), b.ci64(which)});
      b.set_block(head);
      const Value n = b.param(head, 0), acc = b.param(head, 1);
      b.br_cond(b.cmp(Cond::Lt, n, b.ci64(4)), body, {}, done, {acc});
      b.set_block(body);
      Value a = acc;
      if (which == 0) {
        a = b.bxor(a, call_h(b, ms, 1, {n, b.ci64(5)}));
      } else {
        // h_clobber overwrites every register that a call may change.
        const Value c1 = call_h(b, ms, 7, {b.i64_to_f64(n)});
        const Value x = b.load(Type::I64, p, 0);  // reads base
        const Value c2 = call_h(b, ms, 1, {x, b.f64_to_i64(c1)});
        a = b.bxor(b.bxor(a, c2), b.load(Type::I64, base, 8 * 65));
        a = b.add(a, b.load(Type::I64, base, 8 * 66));
        for (int r = 0; r < 3; ++r)
          for (const Value h : hot) a = b.bxor(b.add(a, h), h);
      }
      b.br(head, {b.add(n, b.ci64(1)), a});
      b.set_block(done);
      return b.param(done, 0);
    };
    st(b, loop(0), 0);
    // base = in + 0, with the 0 loaded: not an Add of an immediate.
    base = b.add(in, ld(b, Type::I64, 0));
    p = b.add(base, b.ci64(8 * 64));
    st(b, loop(1), 1);
    for (int i = 0; i < 12; ++i) st(b, hot[(size_t)i], 2 + i);
    st(b, b.load(Type::I64, base, 8 * 67), 20);  // base outlives p
    b.ret();
  };
  check_ms("remat add after a call", after_call);
  // The case needs base in a register that the calls do not preserve,
  // which the plain allocation does not give here (base wins a callee-saved
  // one): try allocation stress seeds until one reaches it, then run that
  // code against the interpreter.
  for (const Target& t : runnable_targets(2)) {
    const bool ms = t.abi == Abi::Win64 && Target::host_abi() != Abi::Win64;
    const Sig sig{Type::Void, {Type::I64, Type::I64}};
    Function ref_fn, fn;
    build_fn(ref_fn, after_call, sig, 2, false);
    build_fn(fn, after_call, sig, 2, ms);
    Function closed = fn;  // as compile() allocates it
    close_loops(closed);
    uint64_t seed = 0;
    for (uint64_t s = 1; s < 4000 && !seed; ++s) {
      Allocation a;
      std::string err;
      if (allocate(closed, reg_info(t), 0, a, &err, s) &&
          a.loc[p.id].kind == Loc::Imm && a.loc[base.id].kind == Loc::Reg &&
          a.save_slot[base.id] >= 0 && a.save_at_def[base.id])
        seed = s;
    }
    const std::string on = std::string(" on ") + t.name();
    expect(seed != 0, "a stress seed saves base once around the calls" + on);
    if (!seed) continue;
    CompileOptions co;
    co.optimize = false;
    co.regalloc_stress = seed;
    Code code;
    std::string err;
    if (!compile(fn, t, code, &err, co)) {
      expect(false, "compile remat add after a call" + on + ": " + err);
      continue;
    }
    const Buffers bu = make_buffers();
    std::vector<uint64_t> in = bu.in, want = bu.out, in2 = bu.in, got = bu.out;
    const uint64_t args[2] = {(uint64_t)(uintptr_t)in.data(),
                              (uint64_t)(uintptr_t)want.data()};
    uint64_t r = 0;
    const bool ran = interp(ref_fn, 2, args, &r, &err, helper_thunks()) &&
                     run_code(code, sig,
                              {(uint64_t)(uintptr_t)in2.data(),
                               (uint64_t)(uintptr_t)got.data()},
                              &r, &err, seed);
    expect(ran && got == want, "remat add after a call, stress seed " +
                                   std::to_string(seed) + on +
                                   (ran ? "" : ": " + err));
  }

  // Chains: an Add of an Add, and an Add of an alloca, all built again.
  check("remat chains", [](Builder& b) {
    const Value base = b.arg(0);
    const Value s = b.alloca_(64, 16);
    for (int i = 0; i < 8; ++i) b.store(ld(b, Type::F64, 10 + i), s, 8 * i);
    const Value a1 = b.add(base, b.ci64(8 * 2));
    const Value a2 = b.add(a1, b.ci64(8 * 3));
    const Value s1 = b.add(s, b.ci64(8));
    const Value s2 = b.add(s1, b.ci64(16));
    gp_burst(b, 40, 0);
    st(b, b.load(Type::F64, a2, 0), 1);
    st(b, b.load_idx(Type::F64, s2, ld(b, Type::I64, 2), 3), 2);
    st(b, b.load(Type::F64, s1, 8), 3);
    st(b, b.load(Type::F64, a1, 0), 4);
    st(b, b.load(Type::F64, base, 0), 5);
    b.ret();
  });
}

// x86-64 folds Adds that it builds again into the memory operand of a
// load or store: [base + k1 + (j + k2) << 3] as [base + j * 8 + k1 + 8 k2]
// when that displacement fits in 32 bits, and the plain operands when it
// does not. Each case passes j so that the address is element e of the
// input (or output). Runs natively on every target; the x86-64 code is
// also checked for the folded displacement.
void test_x64_addr_fold() {
  struct Case {
    int32_t k1, k2;
    bool fits;
  };
  const Case cases[] = {
      {8, 268435454, true},     // 8 + 8 * k2 = 2^31 - 8
      {16, 268435455, false},   // 2^31 + 8: past INT32_MAX
      {8, -268435456, true},    // 8 - 2^31
      {-8, -268435456, false},  // -2^31 - 8: past INT32_MIN
      {-2147483647 - 1, 0, true}, {2147483647 - 7, 1, false}, {24, 3, true},
  };
  const int e = 5;
  for (const Case& c : cases) {
    const int64_t j = e - (int64_t)c.k2 - c.k1 / 8;
    Value p, q, ps, qs;
    auto body = [&](Builder& b, bool) {
      const Value in = b.arg(0), out = b.arg(1), jv = b.arg(2);
      p = b.add(in, b.ci64(c.k1));
      q = b.add(jv, b.ci64(c.k2));
      ps = b.add(out, b.ci64(c.k1));
      qs = b.add(jv, b.ci64(c.k2 + 1));  // output word e + 1
      gp_burst(b, 40, 0);
      const Value x = b.load_idx(Type::F64, p, q, 3);
      st(b, x, 1);
      b.store_idx(b.add(x, x), ps, qs, 3);
      // A vector and an i64 through the same folded addresses: lanes e and
      // e + 1 of the input, and the i64 bits of word e.
      st(b, b.load_idx(Type::F64V, p, q, 3), 4);
      st(b, b.load_idx(Type::I64, p, q, 3), 5);
      // in, out and j outlive the Adds.
      st(b, b.load(Type::F64, in, 8 * 6), 2);
      st(b, b.sub(jv, b.ci64(j)), 3);
      b.ret();
    };
    const std::string what = "x64 address fold k1=" + std::to_string(c.k1) +
                             " k2=" + std::to_string(c.k2);
    const Sig sig{Type::Void, {Type::I64, Type::I64, Type::I64}};
    check_sig(what, body, sig, 2, {(uint64_t)j});
    const int32_t disp = (int32_t)(uint32_t)((uint64_t)(int64_t)c.k1 +
                                             8 * (uint64_t)(int64_t)c.k2);
    for (const Target& t :
         {Target::x64_sse2(Abi::SysV), Target::x64_avx2(Abi::Win64)}) {
      Function fn;
      build_fn(fn, body, sig, t.f64_lanes(), false);
      Allocation a;
      if (!alloc_for(fn, t, a)) continue;
      const std::string on = what + " on " + t.name();
      expect(a.loc[p.id].kind == Loc::Imm && a.loc[q.id].kind == Loc::Imm &&
                 a.loc[ps.id].kind == Loc::Imm && a.loc[qs.id].kind == Loc::Imm,
             "address Adds built at their uses: " + on);
      Code code;
      std::string err;
      CompileOptions co;
      co.optimize = false;
      if (!compile(fn, t, code, &err, co)) {
        expect(false, "compile " + on + ": " + err);
        continue;
      }
      uint8_t d[4];
      std::memcpy(d, &disp, 4);
      const bool found = std::search(code.bytes.begin(), code.bytes.end(), d,
                                     d + 4) != code.bytes.end();
      // A displacement outside int8 is encoded as 4 bytes.
      if (c.fits && (disp < -128 || disp > 127))
        expect(found, "folded displacement in the code: " + on);
    }
  }
  // An alloca as the base of an indexed access: [rsp + j * 8 + off].
  check_sig("x64 alloca fold",
            [](Builder& b, bool) {
              const Value s = b.alloca_(64, 16), jv = b.arg(2);
              for (int i = 0; i < 8; ++i)
                b.store_idx(ld(b, Type::F64, 20 + i), s, b.add(jv, b.ci64(i)),
                            3);
              gp_burst(b, 40, 0);
              st(b, b.load_idx(Type::F64, s, b.add(jv, b.ci64(3)), 3), 1);
              st(b, b.load_idx(Type::F64, b.add(s, b.ci64(16)), jv, 3), 2);
              st(b, jv, 3);
              b.ret();
            },
            Sig{Type::Void, {Type::I64, Type::I64, Type::I64}}, 2, {0});
}

// An address Add that only loads and stores use is folded into them on
// x86-64 even without register pressure: it takes no register and no code
// (Loc::Imm), and its base lives to the last access. An Add that is also
// stored as a value, or that another instruction reads, keeps a register.
// AArch64 folds none.
void test_x64_addr_fold_alloc() {
  Value only_mem, idx_only, stored, other;
  auto body = [&](Builder& b, bool) {
    const Value in = b.arg(0), out = b.arg(1);
    only_mem = b.add(in, b.ci64(8 * 3));
    const Value i = ld(b, Type::I64, 1);  // 1
    idx_only = b.add(i, b.ci64(2));
    stored = b.add(out, b.ci64(8 * 200));
    other = b.add(in, b.ci64(8 * 4));
    const Value x = b.load(Type::F64, only_mem, 8);
    b.store(x, out, 8 * 5);
    b.store(b.load_idx(Type::F64, in, idx_only, 3), only_mem, 0);
    b.store(stored, out, 8 * 200);  // a pointer as a stored value
    st(b, b.sub(other, in), 6);
    b.ret();
  };
  for (const Target& t : kRematTargets) {
    Function fn;
    build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, t.f64_lanes(),
             false);
    Allocation a;
    if (!alloc_for(fn, t, a)) continue;
    const std::string on = std::string(" on ") + t.name();
    const bool x64 = t.isa == Isa::X64;
    expect((a.loc[only_mem.id].kind == Loc::Imm) == x64 &&
               (a.loc[idx_only.id].kind == Loc::Imm) == x64,
           "address Adds folded only on x86-64" + on);
    expect(
        a.loc[stored.id].kind == Loc::Reg && a.loc[other.id].kind == Loc::Reg,
        "an Add read as a value keeps a register" + on);
  }
}

// x86-64 memory operands with a base, an index and a displacement: rsp
// and r12 as a base need a SIB byte, rbp and r13 a displacement even when
// it is zero, and r12 and r13 as an index need REX.X. Then the AArch64
// vector immediates. Bytes from llvm-mc.
void test_x64_mem_encodings() {
  using namespace veclift::x64;
  struct Case {
    const char* what;
    bool vex;
    std::function<void(Asm&)> f;
    std::vector<uint8_t> want;
  };
  const Case cases[] = {
      {"movsd xmm1, [rsp + 8*r12 + 16]",
       false,
       [](Asm& a) { a.movsd_load(1, mem_idx(RSP, R12, 3, 16)); },
       {0xf2, 0x42, 0x0f, 0x10, 0x4c, 0xe4, 0x10}},
      {"movsd xmm1, [rbp + 8*rax]",
       false,
       [](Asm& a) { a.movsd_load(1, mem_idx(RBP, RAX, 3)); },
       {0xf2, 0x0f, 0x10, 0x4c, 0xc5, 0x00}},
      {"movsd xmm1, [r13 + 8*rcx]",
       false,
       [](Asm& a) { a.movsd_load(1, mem_idx(R13, RCX, 3)); },
       {0xf2, 0x41, 0x0f, 0x10, 0x4c, 0xcd, 0x00}},
      {"movsd xmm1, [r12 + 8*r13 + 2147483647]",
       false,
       [](Asm& a) { a.movsd_load(1, mem_idx(R12, R13, 3, INT32_MAX)); },
       {0xf2, 0x43, 0x0f, 0x10, 0x8c, 0xec, 0xff, 0xff, 0xff, 0x7f}},
      {"mov rax, [r12 - 2147483648]",
       false,
       [](Asm& a) { a.load(true, RAX, mem(R12, INT32_MIN)); },
       {0x49, 0x8b, 0x84, 0x24, 0x00, 0x00, 0x00, 0x80}},
      {"mov rax, [r13]",
       false,
       [](Asm& a) { a.load(true, RAX, mem(R13, 0)); },
       {0x49, 0x8b, 0x45, 0x00}},
      {"lea rdx, [rsp + 128]",
       false,
       [](Asm& a) { a.lea(RDX, mem(RSP, 128)); },
       {0x48, 0x8d, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00}},
      {"movsd xmm9, [r13 + r12 - 1]",
       false,
       [](Asm& a) { a.movsd_load(9, mem_idx(R13, R12, 0, -1)); },
       {0xf2, 0x47, 0x0f, 0x10, 0x4c, 0x25, 0xff}},
      {"mov [rsp + 4*r13 - 129], r11",
       false,
       [](Asm& a) { a.store(true, mem_idx(RSP, R13, 2, -129), R11); },
       {0x4e, 0x89, 0x9c, 0xac, 0x7f, 0xff, 0xff, 0xff}},
      {"vmovsd xmm1, [r12 + 8*r13 + 8]",
       true,
       [](Asm& a) { a.movsd_load(1, mem_idx(R12, R13, 3, 8)); },
       {0xc4, 0x81, 0x7b, 0x10, 0x4c, 0xec, 0x08}},
      {"vmovupd [r13 + 8*r12], xmm10",
       true,
       [](Asm& a) { a.movupd_store(mem_idx(R13, R12, 3), 10, false); },
       {0xc4, 0x01, 0x79, 0x11, 0x54, 0xe5, 0x00}},
      {"movzx eax, byte ptr [r12 + r13 + 3]",
       false,
       [](Asm& a) { a.load8z(RAX, mem_idx(R12, R13, 0, 3)); },
       {0x43, 0x0f, 0xb6, 0x44, 0x2c, 0x03}},
      {"movzx r9d, word ptr [rdi + 2*rsi]",
       false,
       [](Asm& a) { a.load16z(R9, mem_idx(RDI, RSI, 1)); },
       {0x44, 0x0f, 0xb7, 0x0c, 0x77}},
      {"mov byte ptr [rdx + 5], sil",
       false,
       [](Asm& a) { a.store8(mem(RDX, 5), RSI); },
       {0x40, 0x88, 0x72, 0x05}},
      {"mov word ptr [rbp + 4*rcx - 2], r11w",
       false,
       [](Asm& a) { a.store16(mem_idx(RBP, RCX, 2, -2), R11); },
       {0x66, 0x44, 0x89, 0x5c, 0x8d, 0xfe}},
  };
  for (const Case& c : cases) {
    Asm a;
    a.vex = c.vex;
    c.f(a);
    expect(a.b == c.want, std::string("x64 encoding: ") + c.what);
  }
  // The AArch64 splats that a move builds in one instruction.
  struct A64Case {
    const char* what;
    std::function<void(a64::Asm&)> f;
    uint32_t want;
  };
  uint32_t half = 0, m2 = 0, one = 0;
  expect(a64::fp_imm8(0x3FE0000000000000ull, &half) &&
             a64::fp_imm8(0xC000000000000000ull, &m2) &&
             a64::fp_imm8(0x3FF0000000000000ull, &one) &&
             !a64::fp_imm8(0x400921FB54442D18ull, &one),
         "a64 fmov immediates");
  const A64Case a64_cases[] = {
      {"movi v3.2d, #0", [](a64::Asm& a) { a.movi_2d_zero(3); }, 0x6f00e403},
      {"fmov v3.2d, #0.5", [&](a64::Asm& a) { a.fmov_2d(3, half); },
       0x6f03f403},
      {"fmov v17.2d, #-2.0", [&](a64::Asm& a) { a.fmov_2d(17, m2); },
       0x6f04f411},
      {"fmov v31.2d, #1.0", [](a64::Asm& a) { a.fmov_2d(31, 0x70); },
       0x6f03f61f},
      {"ldrb w3, [x4, #5]",
       [](a64::Asm& a) { a.mem_imm(a64::Asm::B1, true, 3, 4, 5); }, 0x39401483},
      {"strb w3, [x4, x5]",
       [](a64::Asm& a) { a.mem_reg(a64::Asm::B1, false, 3, 4, 5, false); },
       0x38256883},
      {"ldrh w3, [x4, #6]",
       [](a64::Asm& a) { a.mem_imm(a64::Asm::H2, true, 3, 4, 6); }, 0x79400c83},
      {"strh w3, [x4, x5, lsl #1]",
       [](a64::Asm& a) { a.mem_reg(a64::Asm::H2, false, 3, 4, 5, true); },
       0x78257883},
      {"ldurb w3, [x4, #-1]",
       [](a64::Asm& a) { a.mem_imm(a64::Asm::B1, true, 3, 4, -1); },
       0x385ff083},
      {"ldurh w3, [x4, #1]",
       [](a64::Asm& a) { a.mem_imm(a64::Asm::H2, true, 3, 4, 1); }, 0x78401083},
  };
  for (const A64Case& c : a64_cases) {
    a64::Asm a;
    c.f(a);
    expect(a.w.size() == 1 && a.w[0] == c.want,
           std::string("a64 encoding: ") + c.what);
  }
}

void test_const_operands() {
  const int64_t ks[] = {0,
                        1,
                        -1,
                        7,
                        4095,
                        -4095,
                        4096,
                        -4096,
                        65536,
                        INT32_MAX,
                        INT32_MIN,
                        (int64_t)1 << 40,
                        -((int64_t)1 << 40)};
  for (Type t : {Type::I32, Type::I64}) {
    const int w = t == Type::I64 ? 64 : 32;
    auto c = [&](Builder& b, int64_t k) {
      return t == Type::I64 ? b.ci64(k) : b.ci32((int32_t)k);
    };
    check(std::string("add/sub const ") + type_name(t), [&](Builder& b) {
      int o = 0;
      for (int64_t k : ks) {
        st(b, b.add(ld(b, t, o), c(b, k)), o);
        st(b, b.sub(ld(b, t, o + 1), c(b, k)), o + 1);
        o += 2;
      }
      b.ret();
    });
    check(std::string("shift const ") + type_name(t), [&](Builder& b) {
      int o = 0;
      for (int k : {0, 1, 5, 31, w - 1}) {
        st(b, b.shl(ld(b, t, o), c(b, k)), o);
        st(b, b.lshr(ld(b, t, o + 1), c(b, k)), o + 1);
        st(b, b.ashr(ld(b, t, o + 2), c(b, k)), o + 2);
        o += 3;
      }
      b.ret();
    });
    // Inputs (kSpecialI slots) equal to, or next to, the constants below.
    const int xs[] = {0, 1, 2, 4, 10, 11, 12, 15, 16, 19, 20};
    const int64_t kc[] = {0, 1, -1, 7, 4095, -4095, INT32_MAX, INT32_MIN};
    const Cond cs[] = {Cond::Eq, Cond::Ne,  Cond::Lt,  Cond::Le,  Cond::Gt,
                       Cond::Ge, Cond::Ult, Cond::Ule, Cond::Ugt, Cond::Uge};
    for (Cond cc : cs)
      for (bool branch : {false, true})
        check(std::string("cmp const ") + cond_name(cc) + " " + type_name(t) +
                  (branch ? " branch" : ""),
              [&](Builder& b) {
                int o = 0;
                for (int64_t k : kc)
                  for (int i : xs) {
                    const Value x = ld(b, t, i);
                    if (!branch) {
                      st(b, b.cmp(cc, x, c(b, k)), o++);
                      continue;
                    }
                    const Block yes = b.block(), no = b.block();
                    const Block join = b.block({Type::I32});
                    b.br_cond(b.cmp(cc, x, c(b, k)), yes, {}, no, {});
                    b.set_block(yes);
                    b.br(join, {b.ci32(1)});
                    b.set_block(no);
                    b.br(join, {b.ci32(2)});
                    b.set_block(join);
                    st(b, b.param(join, 0), o++);
                  }
                b.ret();
              });
  }
}

// A conditional branch over more than 1 MB of code: a64 emits the function
// again with far branches. The second compare has two uses, so it is not
// fused into its branch.
void test_far_branches() {
  for (bool fused : {true, false})
    check_a64_far(
        std::string("branch over 1 MB") + (fused ? " fused" : ""),
        [fused](Builder& b) {
          for (int pair = 0; pair < 2; ++pair) {
            const Value c = b.cmp(Cond::Lt, ld(b, Type::F64, 1 + pair * 10),
                                  ld(b, Type::F64, 2));
            const Block no = b.block(), yes = b.block();
            const Block join = b.block({Type::F64});
            b.br_cond(c, yes, {}, no, {});
            b.set_block(no);
            Value acc = ld(b, Type::F64, 0);
            for (int i = 0; i < 300000; ++i)
              acc = b.add(acc, ld(b, Type::F64, i));
            b.br(join, {acc});
            b.set_block(yes);
            const Value one = b.cf64(1.0);
            b.br(join, {fused ? one : b.add(one, b.select(c, one, one))});
            b.set_block(join);
            st(b, b.param(join, 0), pair);
          }
          b.ret();
        });
}

// f64 constants that no fmov/xor builds: many distinct ones and repeats,
// all live at once (more than the registers, so the allocator must
// rematerialize them), and one whose a64 literal pool lands more than
// 1 MB away, so the function is emitted again with the constant inline.
void test_f64_constants() {
  for (int n : {3, 40})
    check("f64 constants live x" + std::to_string(n), [n](Builder& b) {
      std::vector<Value> ks, xs;
      for (int i = 0; i < n; ++i) ks.push_back(b.cf64(0.1 * (i % 17) + 1e-3));
      for (int i = 0; i < n; ++i)
        xs.push_back(b.mul(ld(b, Type::F64, i), ks[i]));
      Value acc = b.cf64(-2.5e-300);
      for (int i = 0; i < n; ++i) acc = b.add(acc, b.mul(xs[i], ks[n - 1 - i]));
      st(b, acc, 0);
      b.ret();
    });
  check_a64_far("f64 constant before 1 MB", [](Builder& b) {
    const Value k = b.cf64(0.3);
    st(b, b.mul(ld(b, Type::F64, 1), k), 1);
    Value acc = ld(b, Type::F64, 0);
    for (int i = 0; i < 300000; ++i)
      acc = b.add(acc, ld(b, Type::F64, i % 100));
    st(b, b.add(acc, b.cf64(0.7)), 0);
    b.ret();
  });
  check_a64_far("f64v splat constant before 1 MB", [](Builder& b) {
    const Value k = b.splat(b.cf64(0.3));
    const Value v = b.load(Type::F64V, b.arg(0), 0);
    b.store(b.mul(v, k), b.arg(1), 0);
    Value acc = ld(b, Type::F64, 0);
    for (int i = 0; i < 300000; ++i)
      acc = b.add(acc, ld(b, Type::F64, i % 100));
    st(b, b.add(acc, b.cf64(0.7)), 0);
    b.ret();
  });
  // Guarded F64ToI64 must keep the INT64_MIN fixup if either comparison
  // escapes the matched Or (raw fcvtzs flips c2 on NaN and c1 on >= 2^63).
  for (int esc : {0, 1}) {
    const double probes[] = {
        std::numeric_limits<double>::quiet_NaN(),
        9223372036854775808.0,  // 2^63
        -1.0,
        3.5,
        3.0,
        10.0,
    };
    for (int pi = 0; pi < 6; ++pi) {
      const double rv = probes[pi];
      check("guard cmp escape esc=" + std::to_string(esc) +
                " p=" + std::to_string(pi),
            [esc, rv](Builder& b) {
              const Value raw = b.cf64(rv);
              const Value x = b.f64_to_i64(raw);
              const Value c1 = b.cmp(Cond::Ne, b.i64_to_f64(x), raw);
              const Value c2 = b.cmp(Cond::Uge, x, b.ci64(10));
              const Block bad = b.block(), ok = b.block();
              b.br_cond(b.bor(c1, c2), bad, {}, ok, {});
              b.set_block(bad);
              st(b, b.add(esc == 0 ? c1 : c2, b.ci32(100)), 1);
              b.ret();
              b.set_block(ok);
              st(b, x, 2);
              b.ret();
            });
    }
  }
}

// Int to f64 conversions while many f64 values are live: x64 zeroes the
// destination register before cvtsi2sd, which must not clobber a value that
// is still needed, and the converted scalar must not depend on what the
// register held before.
void test_int_to_f64_live() {
  for (int n : {4, 24})
    check("int to f64 with live f64 x" + std::to_string(n), [n](Builder& b) {
      std::vector<Value> xs;
      for (int i = 0; i < n; ++i)
        xs.push_back(b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 1)));
      Value acc = b.cf64(0.0);
      for (int i = 0; i < n; ++i) {
        const Value c32 = b.i32_to_f64(ld(b, Type::I32, 2 * i));
        const Value c64 = b.i64_to_f64(ld(b, Type::I64, i + 3));
        acc = b.add(acc, b.add(b.mul(xs[i], c32), c64));
      }
      for (int i = 0; i < n; ++i) acc = b.add(acc, xs[n - 1 - i]);
      st(b, acc, 0);
      b.ret();
    });
}

// TrapIf: a conditional return of a constant, with no CFG edge. Stores
// before a trap that fires stay visible; the first trap that fires sets
// the result. Conditions from compares that the backends fuse into the
// branch, compares read again later, and plain i32 values.
void test_trap_if() {
  for (Type rt : {Type::I32, Type::I64}) {
    const std::string tn = type_name(rt);
    for (int fuse = 0; fuse < 2; ++fuse)
      check(
          "trap_if " + tn + (fuse ? " fused" : " unfused"),
          [&](Builder& b) {
            const Cond fc[] = {Cond::Eq, Cond::Lt,  Cond::Ge,
                               Cond::Ne, Cond::Uno, Cond::Ord};
            const Cond ic[] = {Cond::Eq, Cond::Ne, Cond::Lt, Cond::Ugt};
            int o = 0;
            for (int i = 0; i < 40; ++i) {
              Value c;
              if (i % 2 == 0)
                c = b.cmp(fc[i % 6], ld(b, Type::F64, i), ld(b, Type::F64, 3));
              else
                c = b.cmp(ic[i % 4], ld(b, Type::I64, i), ld(b, Type::I64, 5));
              st(b, ld(b, Type::F64, i), o++);
              b.trap_if(c, i % 3 == 0 ? -(i + 1) : i + 100);
              if (!fuse) st(b, c, 64 + o);
            }
            b.ret(rt == Type::I32 ? b.ci32(7) : b.ci64(7));
          },
          rt);
  }
  check(
      "trap_if never taken, then a plain i32 condition",
      [](Builder& b) {
        Value acc = b.cf64(0.0);
        for (int i = 0; i < 20; ++i) {
          acc = b.add(acc, ld(b, Type::F64, i));
          b.trap_if(b.cmp(Cond::Ne, ld(b, Type::I64, 0), ld(b, Type::I64, 0)),
                    i);
        }
        st(b, acc, 0);
        b.trap_if(ld(b, Type::I32, 9), 5);
        b.ret(b.ci32(0));
      },
      Type::I32);
  // A trap stub more than 1 MB from the trap (a64 far branches).
  check_a64_far(
      "trap_if over 1 MB",
      [](Builder& b) {
        b.trap_if(b.cmp(Cond::Lt, ld(b, Type::F64, 1), ld(b, Type::F64, 2)), 3);
        Value acc = ld(b, Type::F64, 0);
        for (int i = 0; i < 300000; ++i)
          acc = b.add(acc, ld(b, Type::F64, i % 64));
        st(b, acc, 0);
        b.ret(b.ci32(0));
      },
      Type::I32);
  // 5000 guards in one block: no failure block, no CFG edges.
  const auto guards = [](Builder& b) {
    Value acc = b.cf64(0.0);
    for (int i = 0; i < 5000; ++i) {
      acc = b.add(acc, b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 7)));
      b.trap_if(b.cmp(Cond::Uno, acc, acc), 1);
    }
    st(b, acc, 0);
    b.ret(b.ci32(0));
  };
  check("5000 trap_if guards", guards, Type::I32);
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::I32, {Type::I64, Type::I64}});
    guards(b);
    expect(fn.blocks.size() == 1, "5000 trap_if guards stay in one block");
    std::string err;
    expect(verify(fn, &err), "5000 trap_if guards verify: " + err);
    const std::string d = dump(fn);
    expect(d.find("TrapIf v") != std::string::npos && d.find(", 1\n"),
           "dump shows TrapIf");
  }
  // verify: the function must return an integer; the condition is i32.
  for (int k = 0; k < 2; ++k) {
    Function fn;
    Builder b(fn, 2, Sig{k ? Type::I32 : Type::Void, {Type::I64, Type::I64}});
    b.trap_if(k ? ld(b, Type::I64, 0) : ld(b, Type::I32, 0), 1);
    if (k)
      b.ret(b.ci32(0));
    else
      b.ret();
    std::string err;
    expect(!verify(fn, &err) && !err.empty(),
           k ? "verify rejects an i64 TrapIf condition"
             : "verify rejects TrapIf in a void function");
  }
  // The optimizer drops a trap on the constant 0 and keeps the others.
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::I32, {Type::I64, Type::I64}});
    b.trap_if(b.ci32(0), 1);
    b.trap_if(b.ci32(1), 2);
    b.ret(b.ci32(0));
    optimize(fn);
    int n = 0;
    for (uint32_t id : fn.blocks[0].insts) n += fn.insts[id].op == Op::TrapIf;
    expect(n == 1, "opt drops only the never-taken TrapIf");
  }
}

// Hot calls in a loop with many values live across them and used only
// after the loop: the allocator may keep such values in their stack slots
// rather than save them around every call.
void test_hot_calls() {
  for (int W : {2, 4})
    check_ms(
        "hot calls, long-lived values W=" + std::to_string(W),
        [](Builder& b, bool ms) {
          std::vector<Value> live;
          for (int i = 0; i < 24; ++i) live.push_back(ld(b, Type::F64, i));
          Value vv = ld(b, Type::F64V, 1);
          Block head = b.block({Type::I64, Type::F64}), body = b.block(),
                done = b.block();
          b.br(head, {b.ci64(0), b.cf64(0)});
          b.set_block(head);
          Value k = b.param(head, 0), acc = b.param(head, 1);
          b.br_cond(b.cmp(Cond::Lt, k, b.ci64(5)), body, {}, done, {});
          b.set_block(body);
          Value x = b.load_idx(Type::F64, b.arg(0), k, 3);
          Value c = call_h(b, ms, 7, {x});
          Value d = call_h(b, ms, 0, {c, live[2]});
          b.br(head, {b.add(k, b.ci64(1)), b.add(acc, d)});
          b.set_block(done);
          Value s = acc;
          for (Value v : live) s = b.add(s, v);
          st(b, s, 0);
          st(b, b.add(vv, b.splat(acc)), 1);
          b.ret();
        },
        Type::Void, W);
}

// Whether pick_intervals finds a best set, by brute force over every
// subset (n <= 12).
bool pick_intervals_optimal(const std::vector<int32_t>& s,
                            const std::vector<int32_t>& e,
                            const std::vector<double>& w, int k,
                            std::string* why) {
  const int n = (int)s.size();
  int32_t lo = 0, hi = 0;
  for (int i = 0; i < n; ++i) {
    lo = std::min(lo, std::min(s[i], e[i]));
    hi = std::max(hi, std::max(s[i], e[i]));
  }
  auto fits = [&](uint32_t mask) {
    for (int32_t x = lo - 1; x <= hi; ++x) {  // overlap over (x, x + 1)
      int c = 0;
      for (int i = 0; i < n; ++i)
        if ((mask >> i) & 1u) c += s[i] <= x && e[i] >= x + 1;
      if (c > k) return false;
    }
    for (int i = 0; i < n; ++i)
      if (((mask >> i) & 1u) && (s[i] >= e[i] || w[i] <= 0)) return false;
    return true;
  };
  double best = 0;
  for (uint32_t m = 0; m < (1u << n); ++m) {
    if (!fits(m)) continue;
    double t = 0;
    for (int i = 0; i < n; ++i)
      if ((m >> i) & 1u) t += w[i];
    best = std::max(best, t);
  }
  const std::vector<uint8_t> p = pick_intervals(s, e, w, k);
  uint32_t pm = 0;
  double got = 0;
  for (int i = 0; i < n; ++i)
    if (p[(size_t)i]) {
      pm |= 1u << i;
      got += w[i];
    }
  if (fits(pm) && got == best) return true;
  *why = std::to_string(got) + " vs " + std::to_string(best);
  return false;
}

// pick_intervals against brute force: random sets of up to 11 intervals
// (touching ones and empty ones among them), k = 1..4. Then sets of two to
// four groups of intervals that do not overlap each other, which
// pick_intervals solves one at a time: some groups only touch the next
// one, some hold no more intervals than k, and the intervals come in
// random order.
void test_pick_intervals() {
  Rng r(11);
  std::string why;
  for (int it = 0; it < 3000; ++it) {
    const int n = 1 + (int)r.below(11), k = 1 + (int)r.below(4);
    std::vector<int32_t> s(n), e(n);
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) {
      s[i] = (int32_t)r.below(12);
      e[i] = s[i] + (int32_t)r.below(8) - (r.coin(10) ? 2 : 0);
      w[i] = r.coin(10) ? 0.0 : (double)(1 + r.below(40)) / 4;
    }
    if (!pick_intervals_optimal(s, e, w, k, &why)) {
      expect(false, "pick_intervals is optimal (case " + std::to_string(it) +
                        ": " + why + ")");
      return;
    }
  }
  expect(true, "pick_intervals is optimal");
  for (int it = 0; it < 3000; ++it) {
    const int k = 1 + (int)r.below(3), groups = 2 + (int)r.below(3);
    std::vector<int32_t> s, e;
    std::vector<double> w;
    int32_t at = 0;
    for (int g = 0; g < groups; ++g) {
      const int cnt = 1 + (int)r.below(12 / groups);
      int32_t hi = at;
      for (int c = 0; c < cnt; ++c) {
        const int32_t a = at + (int32_t)r.below(5);
        const int32_t z = a + (r.coin(10) ? 0 : 1 + (int32_t)r.below(6));
        s.push_back(a);
        e.push_back(z);
        w.push_back(r.coin(10) ? 0.0 : (double)(1 + r.below(40)) / 4);
        hi = std::max(hi, z);
      }
      at = r.coin(50) ? hi : hi + 1 + (int32_t)r.below(3);
    }
    for (size_t i = s.size(); i > 1; --i) {
      const size_t j = r.below((uint32_t)i);
      std::swap(s[i - 1], s[j]);
      std::swap(e[i - 1], e[j]);
      std::swap(w[i - 1], w[j]);
    }
    if (!pick_intervals_optimal(s, e, w, k, &why)) {
      expect(false, "pick_intervals is optimal on separate groups (case " +
                        std::to_string(it) + ": " + why + ")");
      return;
    }
  }
  expect(true, "pick_intervals is optimal on separate groups");
}

// Values that cross calls compete for the callee-saved registers. Four
// long-lived values are each used three times per trip of a loop and live
// through two more loops, each with a call per trip and as many values
// across it as there are callee-saved registers. Giving the long values
// registers saves 4 x 17 (a store and a reload around each loop's
// calls), but costs 4 values of each later loop theirs (4 x 2 x 16), so
// they must not get them. a64: 8 (d8-d15); Win64: 10 (xmm6-15).
void test_callee_saved_choice() {
  auto body = [](int nloc) {
    return [nloc](Builder& b, bool ms) {
      std::vector<Value> lng;
      for (int i = 0; i < 4; ++i) lng.push_back(ld(b, Type::F64, 40 + i));
      auto loop = [&](const std::function<void(Value)>& trip) {
        Block head = b.block({Type::I64}), body = b.block(), done = b.block();
        b.br(head, {b.ci64(0)});
        b.set_block(head);
        Value k = b.param(head, 0);
        b.br_cond(b.cmp(Cond::Lt, k, b.ci64(3)), body, {}, done, {});
        b.set_block(body);
        trip(k);
        b.br(head, {b.add(k, b.ci64(1))});
        b.set_block(done);
      };
      loop([&](Value k) {
        Value x = b.load_idx(Type::F64, b.arg(0), k, 3);
        for (int i = 0; i < 4; ++i) {
          Value y = b.mul(b.add(x, lng[(size_t)i]), lng[(size_t)i]);
          b.store_idx(b.sub(y, lng[(size_t)i]), b.arg(1),
                      b.add(k, b.ci64(8 * i)), 3);
        }
      });
      for (int rep = 0; rep < 2; ++rep)
        loop([&](Value k) {
          std::vector<Value> loc;
          for (int i = 0; i < nloc; ++i)
            loc.push_back(
                b.load_idx(Type::F64, b.arg(0), b.add(k, b.ci64(i + 1)), 3));
          Value c = call_h(b, ms, 7, {b.load_idx(Type::F64, b.arg(0), k, 3)});
          for (int i = 0; i < nloc; ++i) c = b.add(c, loc[(size_t)i]);
          b.store_idx(c, b.arg(1), b.add(k, b.ci64(40 + 4 * rep)), 3);
        });
      Value t = lng[0];
      for (int i = 1; i < 4; ++i) t = b.add(t, lng[(size_t)i]);
      st(b, t, 60);
      b.ret();
    };
  };
  for (int nloc : {8, 10}) {
    check_ms("callee-saved choice, " + std::to_string(nloc) + " per loop",
             body(nloc));
    const Target t = nloc == 8 ? Target::a64_neon(Abi::AAPCS64)
                               : Target::x64_sse2(Abi::Win64);
    Function fn;
    build_fn(fn, body(nloc), Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    Code code;
    std::string err;
    CompileOptions co;
    co.optimize = false;
    const bool ok = compile(fn, t, code, &err, co);
    // The long values pay 4 x 17 = 68. On Win64 only xmm0-2 are
    // caller-saved, so two of them stay in their slots and pay 26 instead
    // of 17. The greedy choice cost 128 on a64 and 232 on Win64.
    const double best = nloc == 8 ? 68 : 86;
    expect(ok && code.call_cost <= best + 0.5,
           std::string("callee-saved registers go to the hot loops on ") +
               t.name() + " (call cost " + std::to_string(code.call_cost) +
               ")");
  }
}

// A value defined once before a loop and read twice per trip after the
// loop's call: its save slot is written once, where it is defined, and it
// is reloaded after each call (8 + 1), not stored before each call too
// (8 + 8). x86-64 SysV saves no vector register.
void test_save_at_def() {
  auto body = [](Builder& b, bool ms) {
    Value v = ld(b, Type::F64, 5);
    Block head = b.block({Type::I64}), body = b.block(), done = b.block();
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    Value k = b.param(head, 0);
    b.br_cond(b.cmp(Cond::Lt, k, b.ci64(4)), body, {}, done, {});
    b.set_block(body);
    Value c = call_h(b, ms, 7, {b.load_idx(Type::F64, b.arg(0), k, 3)});
    // Two calls in a row: v's reload after the first is not needed.
    c = call_h(b, ms, 0, {c, b.load_idx(Type::F64, b.arg(0), k, 3)});
    b.store_idx(b.mul(b.add(c, v), v), b.arg(1), k, 3);
    b.br(head, {b.add(k, b.ci64(1))});
    b.set_block(done);
    st(b, v, 9);
    b.ret();
  };
  check_ms("saved where defined, reloaded after calls", body);
  Function fn;
  build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
  Code code;
  std::string err;
  CompileOptions co;
  co.optimize = false;
  const bool ok = compile(fn, Target::x64_sse2(Abi::SysV), code, &err, co);
  expect(ok && code.call_cost <= 17.5,
         "a value is saved once where it is defined (call cost " +
             std::to_string(code.call_cost) + ")");
}

// A value used all along keeps its register through a burst of short
// values that outnumber the registers. By weight over length it would be
// the one to spill (it lives longest), and each of its later uses would
// load it; spilling one short value more costs two accesses. Program A
// reads one base value in every segment, program B loads a fresh one per
// segment instead; A should cost about one short value more than B.
void test_keep_long_values() {
  auto body = [](bool shared) {
    return [shared](Builder& b, bool) {
      Value base = ld(b, Type::I64, 0);
      std::vector<Value> t;  // the burst: 40 values live at once
      for (int j = 0; j < 40; ++j) t.push_back(ld(b, Type::I64, 1 + j));
      Value s = t[0];
      for (int j = 1; j < 40; ++j) s = b.add(s, t[(size_t)j]);
      st(b, s, 0);
      for (int r = 0; r < 20; ++r) {
        Value bv = shared ? base : ld(b, Type::I64, 0);
        Value x = b.add(ld(b, Type::I64, 50 + r), bv);
        x = b.mul(x, bv);
        st(b, b.sub(x, bv), 1 + r);
        // f64 work that lengthens the segment without using registers of
        // the integer class.
        Value f = ld(b, Type::F64, r);
        for (int i = 0; i < 30; ++i) f = b.add(b.mul(f, f), b.cf64(0.5));
        st(b, f, r);
      }
      b.ret();
    };
  };
  check_ms("long value through a burst", body(true));
  for (const Target& t :
       {Target::x64_avx2(Abi::SysV), Target::a64_neon(Abi::AAPCS64)}) {
    double cost[2];
    for (int shared = 0; shared < 2; ++shared) {
      Function fn;
      build_fn(fn, body(shared != 0), Sig{Type::Void, {Type::I64, Type::I64}},
               t.f64_lanes(), false);
      Code code;
      std::string err;
      CompileOptions co;
      co.optimize = false;
      expect(compile(fn, t, code, &err, co), "compile: " + err);
      cost[shared] = code.spill_cost;
    }
    expect(cost[1] <= cost[0] + 4.5,
           std::string("a long-lived value keeps its register on ") + t.name() +
               " (spill cost " + std::to_string(cost[1]) +
               ", with fresh loads " + std::to_string(cost[0]) + ")");
  }
}

// A value that lives across a call, has no register that the call
// preserves, and is used less often than the call runs, is cheaper in its
// stack slot than in a register that is saved around each call. It must
// not take a register from a value that never crosses a call. Here k
// values fill the FP registers (k = how many there are), then three such
// values start, so that more values are live than there are registers.
// Each of the k values is used twice before a loop with a call per trip
// (weight 3). Each of the three is used five times after that loop
// (weight 6, while saving it around the calls costs 8 + 1). Vectors: a
// call on AArch64 preserves only the low 64 bits of v8-v15, and on SysV
// it preserves no FP register at all. The three values go to their slots
// (6 each), and every one of the k values keeps its register: 18 memory
// accesses. Before the fix, the allocator spilled three of the k values
// (3 each) to give the three values registers, and then saved those
// around the calls (9 each): 36 accesses.
void test_call_values_without_preserved_reg() {
  for (const Target& t :
       {Target::x64_sse2(Abi::SysV), Target::a64_neon(Abi::AAPCS64)}) {
    const RegInfo ri = reg_info(t);
    const int k = ri.norder[1];
    std::vector<Value> hot, cross;
    auto body = [&](Builder& b, bool) {
      hot.clear();
      cross.clear();
      for (int i = 0; i < k; ++i) hot.push_back(ld(b, Type::F64V, i));
      for (int j = 0; j < 3; ++j) cross.push_back(ld(b, Type::F64V, 40 + j));
      for (int i = 0; i < k; ++i)
        st(b, b.mul(hot[(size_t)i], hot[(size_t)i]), i);
      Block head = b.block({Type::I64}), body = b.block(), done = b.block();
      b.br(head, {b.ci64(0)});
      b.set_block(head);
      Value n = b.param(head, 0);
      b.br_cond(b.cmp(Cond::Lt, n, b.ci64(4)), body, {}, done, {});
      b.set_block(body);
      Value c = call_h(b, false, 7, {b.load_idx(Type::F64, b.arg(0), n, 3)});
      b.store_idx(c, b.arg(1), n, 3);
      b.br(head, {b.add(n, b.ci64(1))});
      b.set_block(done);
      for (int j = 0; j < 3; ++j) {
        const Value d = cross[(size_t)j];
        Value x = b.add(d, d);
        x = b.mul(b.add(x, d), d);
        st(b, b.sub(x, d), 40 + j);
      }
      b.ret();
    };
    Function fn;
    build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    Allocation a;
    std::string err;
    expect(allocate(fn, ri, 0, a, &err), "allocate: " + err);
    bool hot_regs = true, cross_slots = true;
    for (Value v : hot) hot_regs &= a.loc[v.id].kind == Loc::Reg;
    for (Value v : cross) cross_slots &= a.loc[v.id].kind == Loc::Sp;
    expect(hot_regs && cross_slots && a.nspilled == 3 && a.spill_cost == 18 &&
               a.call_cost == 18,
           std::string("values across a call without a preserved register "
                       "leave the registers to the others on ") +
               t.name() + " (" + std::to_string(a.nspilled) +
               " spilled, spill cost " + std::to_string(a.spill_cost) +
               ", call cost " + std::to_string(a.call_cost) + ")");
  }
}

// When the allocator reserves a callee-saved register for a value that
// crosses a call, and then gives that value's place to values that save
// more, the reservation must go too. With k FP registers, k values start
// (each stored three times: weight 4), then u, so that k + 1 values are
// live. u is stored once, after a loop with a call per trip (weight 2).
// It is the only FP value that crosses the call, so the allocator
// reserves the first callee-saved register for it; it has the least
// weight, so it is the value to spill. Before the fix, the reservation
// stayed: the last of the k values found no free register when it
// started, and the allocator spilled one of them (cost 4) instead of u
// (cost 2).
void test_lost_reservation() {
  for (const Target& t :
       {Target::x64_sse2(Abi::Win64), Target::a64_neon(Abi::AAPCS64)}) {
    const RegInfo ri = reg_info(t);
    const int k = ri.norder[1];
    std::vector<Value> kept;
    Value u;
    auto body = [&](Builder& b, bool) {
      kept.clear();
      for (int i = 0; i < k; ++i) kept.push_back(ld(b, Type::F64, i));
      u = ld(b, Type::F64, 40);
      for (int r = 0; r < 3; ++r)
        for (int i = 0; i < k; ++i) st(b, kept[(size_t)i], i + 32 * r);
      Block head = b.block({Type::I64}), body = b.block(), done = b.block();
      b.br(head, {b.ci64(0)});
      b.set_block(head);
      Value n = b.param(head, 0);
      b.br_cond(b.cmp(Cond::Lt, n, b.ci64(4)), body, {}, done, {});
      b.set_block(body);
      Value c = call_h(b, false, 7, {b.load_idx(Type::F64, b.arg(0), n, 3)});
      b.store_idx(c, b.arg(1), n, 3);
      b.br(head, {b.add(n, b.ci64(1))});
      b.set_block(done);
      st(b, u, 100);
      b.ret();
    };
    Function fn;
    build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    Allocation a;
    std::string err;
    expect(allocate(fn, ri, 0, a, &err), "allocate: " + err);
    bool regs = true;
    for (Value v : kept) regs &= a.loc[v.id].kind == Loc::Reg;
    expect(regs && a.loc[u.id].kind == Loc::Sp && a.nspilled == 1 &&
               a.spill_cost == 2,
           std::string("a lost reservation leaves its register free on ") +
               t.name() + " (" + std::to_string(a.nspilled) +
               " spilled, spill cost " + std::to_string(a.spill_cost) + ")");
  }
}

// Hot loop headers start at a multiple of CompileOptions::loop_align
// bytes: the code before the header is the same as without padding, then
// come no-ops up to the boundary. Code without loops is unchanged.
void test_loop_align() {
  // `pre` stores before the loop move its header, so that some variant
  // needs padding.
  auto body = [](bool loop, int pre) {
    return [loop, pre](Builder& b, bool) {
      for (int i = 0; i < pre; ++i) st(b, ld(b, Type::F64, 2 + i), 1 + i);
      Value s0 = ld(b, Type::F64, 1);
      if (loop) {
        Block head = b.block({Type::I64, Type::F64}), body = b.block(),
              done = b.block();
        b.br(head, {b.ci64(0), s0});
        b.set_block(head);
        Value k = b.param(head, 0), s = b.param(head, 1);
        b.br_cond(b.cmp(Cond::Lt, k, b.ci64(7)), body, {}, done, {});
        b.set_block(body);
        b.br(head, {b.add(k, b.ci64(1)),
                    b.add(s, b.load_idx(Type::F64, b.arg(0), k, 3))});
        b.set_block(done);
        s0 = s;
      }
      st(b, s0, 0);
      b.ret();
    };
  };
  check_ms("loop aligned", body(true, 1));
  for (const Target& t :
       {Target::a64_neon(Abi::AAPCS64), Target::x64_sse2(Abi::SysV),
        Target::x64_avx2(Abi::Win64)}) {
    size_t padded = 0;
    for (int v = 0; v < 8; ++v) {
      const bool loop = v > 0;
      Function fn;
      build_fn(fn, body(loop, v), Sig{Type::Void, {Type::I64, Type::I64}},
               t.lanes, false);
      Code c0, c64;
      std::string err;
      CompileOptions co;
      co.loop_align = 0;
      bool ok = compile(fn, t, c0, &err, co);
      co.loop_align = 64;
      ok = ok && compile(fn, t, c64, &err, co);
      const std::vector<uint8_t>&a = c0.bytes, &p = c64.bytes;
      size_t i = 0;
      while (i < a.size() && i < p.size() && a[i] == p[i]) ++i;
      const size_t pad = p.size() - a.size();
      bool nops = ok && pad < 64 && (pad == 0 || (i + pad) % 64 == 0);
      if (t.isa == Isa::A64) {
        for (size_t j = i & ~(size_t)3; nops && j < (i & ~(size_t)3) + pad;
             j += 4)
          nops = p[j] == 0x1F && p[j + 1] == 0x20 && p[j + 2] == 0x03 &&
                 p[j + 3] == 0xD5;
      } else {
        // Every multi-byte NOP is 0F 1F, after at most one 66 prefix; 66 90
        // is the 2-byte NOP.
        for (size_t j = i; nops && j < i + pad;) {
          if (p[j] == 0x90) {
            ++j;
            continue;
          }
          if (j + 1 < i + pad && p[j] == 0x66 && p[j + 1] == 0x90) {
            j += 2;
            continue;
          }
          const size_t q = p[j] == 0x66 ? j + 1 : j;
          nops = p[q] == 0x0F && p[q + 1] == 0x1F;
          const uint8_t modrm = p[q + 2];
          j = q + 3 + ((modrm & 7) == 4 ? 1 : 0) +
              ((modrm >> 6) == 1   ? 1
               : (modrm >> 6) == 2 ? 4
                                   : 0);
        }
      }
      padded += pad;
      expect(nops && (loop ? pad > 0 || i == a.size() : pad == 0 && a == p),
             std::string("loop header aligned to 64 bytes on ") + t.name() +
                 (loop ? "" : " (no loop: no padding)"));
    }
    expect(padded > 0, std::string("loop headers padded on ") + t.name());
  }
}

void test_wide_args() {
  Rng r(5);
  const std::vector<uint64_t> extra = wide_args(r);
  for (Type rt : {Type::F64, Type::I64, Type::I32})
    check_sig(
        std::string("wide signature ") + type_name(rt),
        [rt](Builder& b, bool) {
          const std::vector<Type> ts = wide_sig();
          Value sf = b.cf64(0), sn = b.ci64(0);
          for (size_t i = 2; i < ts.size(); ++i) {
            Value a = b.arg((int)i);
            st(b, a, (int)i);  // each argument as received
            if (ts[i] == Type::F64)
              sf = b.add(b.mul(sf, b.cf64(3.0)), a);
            else
              sn = b.add(b.mul(sn, b.ci64(7)),
                         ts[i] == Type::I32 ? b.sext(a) : a);
          }
          b.ret(rt == Type::F64 ? sf : rt == Type::I64 ? sn : b.narrow(sn));
        },
        Sig{rt, wide_sig()}, 2, extra);
}

// A frame larger than a page (probes), and one beyond 1 MB (Win64
// ALLOC_LARGE with a 32-bit size, and SAVE_XMM128_FAR offsets).
// The frame of allocas has the same 1 GiB bound on every path. Each alloca
// may be 1 GiB, so compile_wasm once summed four of them in 32 bits to a
// 0-byte frame, and a fifth alloca then had the first one's offset. Now
// compile_wasm and the interpreter refuse such a function, as the native
// allocator does, and accept a frame of exactly 1 GiB.
void test_frame_limit() {
  auto build = [](Function& fn, const std::vector<uint32_t>& sizes) {
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    for (size_t i = 0; i < sizes.size(); ++i)
      st(b, b.alloca_(sizes[i], 16), (int)i);
    b.ret();
  };
  const uint32_t gib = kMaxFrameBytes;
  struct Case {
    const char* name;
    std::vector<uint32_t> sizes;
    bool fits;
  };
  const Case cases[] = {
      {"four 1 GiB allocas", {gib, gib, gib, gib}, false},
      {"four 1 GiB allocas and 16 bytes", {gib, gib, gib, gib, 16}, false},
      {"1 GiB and 16 bytes", {gib, 16}, false},
      {"1 GiB less 15 bytes, aligned, and 16 bytes", {gib - 15, 16}, false},
      {"one 1 GiB alloca", {gib}, true},
      {"1 GiB less 16 bytes and 16 bytes", {gib - 16, 16}, true},
  };
  for (const Case& c : cases) {
    Function fn;
    build(fn, c.sizes);
    std::string err;
    expect(verify(fn, &err), std::string(c.name) + ": verify: " + err);
    for (const bool optimize : {false, true}) {
      WasmOptions opt;
      opt.optimize = optimize;
      WasmModule m;
      err.clear();
      const bool ok = compile_wasm({{&fn, "f"}}, opt, m, &err);
      const std::string tag = std::string(c.name) +
                              (optimize ? " (optimized)" : "") +
                              ": compile_wasm ";
      if (c.fits) {
        expect(ok && m.frame_bytes.size() == 1 && m.frame_bytes[0] == gib,
               tag + "accepts a frame of 1 GiB: " + err);
      } else {
        expect(!ok && !err.empty(), tag + "refuses a frame over 1 GiB");
      }
    }
    // The native allocator's bound, which compile_wasm now matches. (The
    // a64 emitter also refuses frames of 16 MiB or more, so only x64 shows
    // that a frame of 1 GiB is accepted.)
    for (const Target& t :
         {Target::a64_neon(Abi::AAPCS64), Target::x64_sse2(Abi::SysV)}) {
      if (c.fits && t.isa == Isa::A64) continue;
      Code code;
      err.clear();
      const bool native = compile(fn, t, code, &err);
      expect(native == c.fits, std::string(c.name) + ": native compile " +
                                   (c.fits ? "accepts" : "refuses") + ": " +
                                   err);
    }
    // The interpreter would allocate the whole frame; run it only where it
    // must refuse before allocating anything.
    if (!c.fits) {
      std::vector<uint64_t> words(8, 0);
      const uint64_t args[2] = {(uint64_t)(uintptr_t)words.data(),
                                (uint64_t)(uintptr_t)words.data()};
      err.clear();
      expect(!interp(fn, 2, args, nullptr, &err) && !err.empty(),
             std::string(c.name) + ": interp refuses");
    }
  }
}

void test_large_frames() {
  for (uint32_t bytes : {70000u, 1200000u})
    check("large frame " + std::to_string(bytes), [bytes](Builder& b) {
      Value p = b.alloca_(bytes, 16);
      b.store(ld(b, Type::F64, 2), p, 0);
      b.store(ld(b, Type::F64, 6), p, (int32_t)bytes - 8);
      std::vector<Value> f;  // FP pressure: Win64 also uses xmm6-15
      for (int i = 0; i < 20; ++i)
        f.push_back(b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 1)));
      Value s = b.add(b.load(Type::F64, p, 0),
                      b.load(Type::F64, p, (int32_t)bytes - 8));
      for (Value v : f) s = b.add(s, v);
      st(b, s, 0);
      b.ret();
    });
  // About 48 KB of spill slots, live all at once: spill offsets pass the
  // 32 KB reach of an a64 load or store immediate.
  check("spill slots beyond 32 KB",
        [](Builder& b) {
          std::vector<Value> f, n, v;
          for (int i = 0; i < 3000; ++i)
            f.push_back(b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 7)));
          for (int i = 0; i < 1500; ++i)
            n.push_back(b.add(ld(b, Type::I64, i), ld(b, Type::I64, i + 3)));
          for (int i = 0; i < 800; ++i)
            v.push_back(b.mul(ld(b, Type::F64V, i), ld(b, Type::F64V, i + 5)));
          Value s = f.back(), k = n.back(), w = v.back();
          for (size_t i = f.size() - 1; i-- > 0;) s = b.add(s, f[i]);
          for (size_t i = n.size() - 1; i-- > 0;) k = b.add(k, n[i]);
          for (size_t i = v.size() - 1; i-- > 0;) w = b.add(w, v[i]);
          st(b, s, 0);
          st(b, k, 1);
          st(b, w, 2);
          b.ret();
        },
        Type::Void, 2, {0, 2});
}

// Whether A64 instruction w writes general register x29 (the frame
// pointer), counting only the classes that the emitter produces: integer
// data processing, GP loads (single, pair, and base writeback), FP to
// integer conversions and moves, and SIMD element moves to a GP register.
// v29 is an FP scratch register, so FP and vector destinations do not
// count.
bool a64_writes_x29(uint32_t w) {
  const uint32_t rd = w & 31, rn = w >> 5 & 31, rt2 = w >> 10 & 31;
  if ((w >> 26 & 7) == 4) return rd == 29;  // data processing, immediate
  if ((w >> 25 & 7) == 5) return rd == 29;  // data processing, register
  if ((w >> 25 & 5) == 4) {                 // loads and stores
    const bool simd = w >> 26 & 1;
    if ((w >> 27 & 7) == 5) {  // pairs: L is bit 22, writeback bit 23
      const bool load = w >> 22 & 1, wb = w >> 23 & 1;
      return (wb && rn == 29) || (load && !simd && (rd == 29 || rt2 == 29));
    }
    if ((w >> 27 & 7) == 7) {  // single register
      const bool load = (w >> 22 & 3) != 0;
      // Pre- and post-index forms (bit 24 clear, bit 21 clear, bit 10 set)
      // write the base back.
      const bool wb = !(w >> 24 & 1) && !(w >> 21 & 1) && (w >> 10 & 1);
      return (wb && rn == 29) || (load && !simd && rd == 29);
    }
    if ((w >> 24 & 0x3B) == 0x18)  // load literal (bits 29:27 = 011)
      return !simd && rd == 29;
    return false;
  }
  // FP <-> integer conversions: fcvt*, fcvta* and fmov to GP write Rd.
  if ((w & 0x5F20FC00u) == 0x1E200000u) {
    const uint32_t opcode = w >> 16 & 7;
    return rd == 29 && (opcode == 0 || opcode == 1 || opcode == 4 ||
                        opcode == 5 || opcode == 6);
  }
  // smov / umov (Advanced SIMD copy, imm4 = 01x1).
  if ((w & 0xBFE08400u) == 0x0E000400u && (w >> 11 & 0xD) == 0x5)
    return rd == 29;
  return false;
}

// Spill slots beyond the 32 KB reach of a scaled a64 load or store go
// through a register that holds the slot's 4 KB page. That register was
// once x29, which left the frame pointer pointing into the frame's
// middle, so a profiler or unwinder walking the frame chain then read
// garbage. Shapes whose operands fill all three GP scratch registers
// (select, an indexed store with a spilled index, block arguments, a call)
// run natively where the host can, and the code for both a64 ABIs must
// write x29 only in the prologue (mov x29, sp) and epilogue (ldp).
void test_a64_far_slots_keep_fp() {
  const BuildFn body = [](Builder& b, bool ms) {
    std::vector<Value> f, n, v;
    for (int i = 0; i < 3000; ++i)
      f.push_back(b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 7)));
    for (int i = 0; i < 1500; ++i)
      n.push_back(b.add(ld(b, Type::I64, i), ld(b, Type::I64, i + 3)));
    for (int i = 0; i < 800; ++i)
      v.push_back(b.mul(ld(b, Type::F64V, i), ld(b, Type::F64V, i + 5)));
    // Three spilled GP operands at once.
    Value sel = b.select(b.cmp(Cond::Lt, n[10], n[20]), n[30], n[40]);
    // An indexed store of a spilled value at a spilled index.
    Value p = b.alloca_(64, 16);
    for (int i = 0; i < 8; ++i) b.store(b.ci64(0), p, 8 * i);
    b.store_idx(n[50], p, b.band(n[60], b.ci64(7)), 3);
    b.store_idx(f[70], p, b.band(n[80], b.ci64(7)), 3);
    // A call: values live across it are saved around it.
    Value c = call_h(b, ms, 0, {f[90], f[100]});
    // A loop whose block arguments come from far slots.
    Block loop = b.block({Type::F64, Type::I64, Type::I64}),
          done = b.block({Type::F64, Type::I64});
    b.br(loop, {f[110], n[120], b.ci64(0)});
    b.set_block(loop);
    Value acc = b.add(b.param(loop, 0), f[2900]);
    Value g = b.add(b.param(loop, 1), n[1400]);
    Value k = b.add(b.param(loop, 2), b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, k, b.ci64(3)), loop, {acc, g, k}, done, {acc, g});
    b.set_block(done);
    Value s = b.add(b.param(done, 0), c), t = b.add(b.param(done, 1), sel);
    for (int i = 0; i < 8; ++i) t = b.add(t, b.load(Type::I64, p, 8 * i));
    Value w = v.back();
    for (size_t i = f.size() - 1; i-- > 0;) s = b.add(s, f[i]);
    for (size_t i = n.size() - 1; i-- > 0;) t = b.add(t, n[i]);
    for (size_t i = v.size() - 1; i-- > 0;) w = b.add(w, v[i]);
    st(b, s, 0);
    st(b, t, 1);
    st(b, w, 2);
    b.ret();
  };
  const std::string what = "a64 far slots keep x29";
  check_ms(what, body, Type::Void, 2, {0, 2});
  for (Abi abi : {Abi::Apple64, Abi::AAPCS64}) {
    const Target t = Target::a64_neon(abi);
    Function fn;
    build_fn(fn, body, Sig{Type::Void, {Type::I64, Type::I64}}, 2, false);
    for (int o : {0, 3}) {
      CompileOptions co;
      co.optimize = o >= 1;
      if (o >= 2) co.regalloc_stress = 0x51ED * (uint64_t)o;
      co.far_branches = o == 3;
      Code code;
      std::string err;
      const std::string on = what + " [" + t.name() +
                             (abi == Abi::Apple64 ? " apple" : "") +
                             " opt=" + std::to_string(o) + "]";
      if (!compile(fn, t, code, &err, co)) {
        expect(false, on + ": compile: " + err);
        continue;
      }
      expect(code.frame_bytes > 32768, on + ": frame beyond 32 KB");
      const size_t nw = code.bytes.size() / 4;
      int far = 0, bad = 0;
      size_t first_bad = 0;
      for (size_t i = 0; i < nw; ++i) {
        uint32_t w;
        std::memcpy(&w, &code.bytes[4 * i], 4);
        // add x30, sp, #imm, lsl #12: the page of a far slot.
        far += (w & 0xFFC003FFu) == 0x914003FEu;
        if (!a64_writes_x29(w)) continue;
        if (i == 1 && w == 0x910003FDu) continue;  // mov x29, sp
        if (w == 0xA8C17BFDu) continue;            // ldp x29, x30, [sp], #16
        if (!bad++) first_bad = i;
      }
      expect(far > 0, on + ": reaches slots beyond 32 KB");
      expect(bad == 0, on + ": " + std::to_string(bad) +
                           " writes to x29 in the body (first at word " +
                           std::to_string(first_bad) + ")");
    }
  }
}

// Decodes the Win64 UNWIND_INFO of c and checks each code against the
// prologue instruction that ends at its offset.
bool check_unwind(const Code& c, std::string* why) {
  const std::vector<uint8_t>& u = c.unwind;
  const std::vector<uint8_t>& x = c.bytes;
  auto fail = [&](const std::string& s) {
    *why = s;
    return false;
  };
  if (u.size() < 4 || (u[0] & 7) != 1 || (u[0] >> 3) != 0 || u[3] != 0)
    return fail("bad header");
  const int size = u[1], n = u[2];
  if (u.size() != 4 + 2 * (size_t)(n + (n & 1))) return fail("bad length");
  auto slot = [&](int i) { return (int)(u[4 + 2 * i] | u[5 + 2 * i] << 8); };
  int last = 256, pushes = 0;
  int64_t alloc = -1;
  for (int i = 0; i < n;) {
    const int off = u[4 + 2 * i], op = u[5 + 2 * i] & 15,
              info = u[5 + 2 * i] >> 4;
    if (off > last || off > size || off > (int)x.size())
      return fail("offsets not descending");
    if (off < (op == 0 ? 1 : 7))
      return fail("code offset inside the first instruction");
    last = off;
    const uint8_t* p = &x[(size_t)off];
    if (op == 0) {  // PUSH_NONVOL
      const bool rex = info >= 8;
      if (p[-1] != (0x50 | (info & 7)) || (rex && (off < 2 || p[-2] != 0x41)))
        return fail("push mismatch at " + std::to_string(off));
      ++pushes;
      i += 1;
    } else if (op == 1 || op == 2) {  // ALLOC_LARGE / ALLOC_SMALL
      int64_t sz;
      if (op == 2)
        sz = info * 8 + 8, i += 1;
      else if (info == 0)
        sz = slot(i + 1) * 8, i += 2;
      else
        sz = slot(i + 1) | (int64_t)slot(i + 2) << 16, i += 3;
      int32_t imm32;
      std::memcpy(&imm32, p - 4, 4);
      const bool imm8 = p[-4] == 0x48 && p[-3] == 0x83 && p[-2] == 0xEC &&
                        (int8_t)p[-1] == sz;
      const bool i32 =
          p[-7] == 0x48 && p[-6] == 0x81 && p[-5] == 0xEC && imm32 == sz;
      if (!imm8 && !i32) return fail("alloc mismatch");
      alloc = sz;
    } else if (op == 8 || op == 9) {  // SAVE_XMM128 / SAVE_XMM128_FAR
      const int64_t disp = op == 8 ? (int64_t)slot(i + 1) * 16
                                   : (slot(i + 1) | (int64_t)slot(i + 2) << 16);
      i += op == 8 ? 2 : 3;
      int32_t d32;
      std::memcpy(&d32, p - 4, 4);
      // movaps [rsp + disp], xmm: 0F 29 (or VEX .. 29), ModRM, SIB 24, disp.
      const bool m0 = disp == 0 && p[-2] == ((info & 7) << 3 | 4) &&
                      p[-1] == 0x24 && p[-3] == 0x29;
      const bool m8 = p[-3] == (0x44 | (info & 7) << 3) && p[-2] == 0x24 &&
                      (int8_t)p[-1] == disp && p[-4] == 0x29;
      const bool m32 = p[-6] == (0x84 | (info & 7) << 3) && p[-5] == 0x24 &&
                       d32 == disp && p[-7] == 0x29;
      if (!m0 && !m8 && !m32)
        return fail("xmm save mismatch at " + std::to_string(off));
    } else {
      return fail("unexpected unwind op " + std::to_string(op));
    }
  }
  // Entry rsp is 8 mod 16 (the return address); the body's must be 0.
  if (pushes < 1 || alloc < 0 || (alloc + 8 * pushes) % 16 != 8)
    return fail("frame not 16-aligned");
  return true;
}

void test_win64_unwind() {
  // Encoding only: runs on every host.
  for (Target t : {Target::x64_sse2(Abi::Win64), Target::x64_avx2(Abi::Win64)})
    for (uint32_t frame : {1u, 0u, 200u, 70000u, 1200000u}) {
      // frame 1: few values (a frame of at most 128 bytes, ALLOC_SMALL).
      Function fn;
      Builder b(fn, t.lanes, Sig{Type::F64, {Type::I64, Type::I64}});
      std::vector<Value> f, n;
      const int nf = frame == 1 ? 2 : 16, nn = frame == 1 ? 1 : 12;
      for (int i = 0; i < nf; ++i)
        f.push_back(b.load(Type::F64, b.arg(0), 8 * i));
      for (int i = 0; i < nn; ++i)
        n.push_back(b.load(Type::I64, b.arg(0), 8 * (64 + i)));
      if (frame == 1) frame = 0;
      if (frame) b.store(f[0], b.alloca_(frame, 16), 0);
      Value r = b.call(helpers()[0].ms, helpers()[0].sig, {f[0], f[1]});
      Value sn = b.ci64(0);
      for (Value v : n) sn = b.add(sn, v);
      for (Value v : f) r = b.add(r, v);
      b.store(sn, b.arg(1), 0);
      b.ret(r);
      Code code;
      std::string err, why;
      const bool ok = compile(fn, t, code, &err);
      expect(ok, std::string("win64 compile ") + t.name() + ": " + err);
      if (!ok) continue;
      expect(check_unwind(code, &why), std::string("win64 unwind ") + t.name() +
                                           " frame " + std::to_string(frame) +
                                           ": " + why);
    }
}

void test_fork() {
#ifndef _WIN32
  Function fn;
  Builder b(fn, Target::host().lanes, Sig{Type::I64, {}});
  b.ret(b.add(b.ci64(40), b.ci64(2)));
  Code code;
  std::string err;
  if (!compile(fn, Target::host(), code, &err))
    return expect(false, "fork: compile: " + err);
  ExecMem m;
  if (!install(code, m, &err)) return expect(false, "fork: install: " + err);
  expect(current(m) && entry_as<int64_t (*)()>(m)() == 42, "fork: parent runs");
  expect(epoch_now() == fork_epoch() && m.epoch == epoch_now(),
         "fork: epoch_now matches fork_epoch");
  const pid_t pid = fork();
  if (pid == 0) {
    if (current(m)) _exit(2);  // the parent's mapping is stale in the child
    ExecMem m2;
    std::string e2;
    if (!install(code, m2, &e2)) _exit(3);
    const int64_t r = entry_as<int64_t (*)()>(m2)();
    release(m2);
    release(m);  // a no-op for the parent's mapping
    _exit(r == 42 ? 0 : 4);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  expect(WIFEXITED(status) && WEXITSTATUS(status) == 0,
         "fork: child reinstalls (status " + std::to_string(status) + ")");
  expect(current(m) && entry_as<int64_t (*)()>(m)() == 42,
         "fork: parent still runs");
  release(m);
#endif
}

void test_verify_dump() {
  auto rejects = [](const std::string& what,
                    const std::function<void(Builder&)>& body) {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    body(b);
    std::string err;
    expect(!verify(fn, &err) && !err.empty(), "verify rejects " + what);
  };
  rejects("a missing terminator", [](Builder&) {});
  rejects("mixed operand types", [](Builder& b) {
    st(b, b.add(ld(b, Type::I32, 0), ld(b, Type::I64, 0)), 0);
    b.ret();
  });
  rejects("a lane out of range", [](Builder& b) {
    st(b, b.extract(ld(b, Type::F64V, 0), 2), 0);
    b.ret();
  });
  rejects("an i64v shift by a variable", [](Builder& b) {
    st(b, b.shl(ld(b, Type::I64V, 0), ld(b, Type::I64, 0)), 0);
    b.ret();
  });
  rejects("an i32 base address", [](Builder& b) {
    st(b, b.load(Type::F64, ld(b, Type::I32, 0), 0), 0);
    b.ret();
  });
  rejects("a branch argument count mismatch", [](Builder& b) {
    Block j = b.block({Type::I64});
    b.br(j, {});
    b.set_block(j);
    b.ret();
  });
  rejects("a use not dominated by its definition", [](Builder& b) {
    Block t = b.block(), f = b.block(), j = b.block();
    b.br_cond(ld(b, Type::I32, 0), t, {}, f, {});
    b.set_block(t);
    Value x = ld(b, Type::I64, 1);
    b.br(j);
    b.set_block(f);
    b.br(j);
    b.set_block(j);
    st(b, x, 0);
    b.ret();
  });
  rejects("a use in the sibling arm of its definition", [](Builder& b) {
    Block t = b.block(), f = b.block(), j = b.block();
    b.br_cond(ld(b, Type::I32, 0), t, {}, f, {});
    b.set_block(t);
    Value x = ld(b, Type::I64, 1);
    b.br(j);
    b.set_block(f);
    st(b, x, 0);
    b.br(j);
    b.set_block(j);
    b.ret();
  });
  // A long chain of diamonds: values from the entry and from each join
  // dominate everything after them; an arm's value does not reach past its
  // join.
  const auto diamonds = [](Builder& b, bool leak) {
    Value base = ld(b, Type::I64, 0), arm_val;
    for (int k = 0; k < 2000; ++k) {
      Block t = b.block(), f = b.block(), j = b.block();
      b.br_cond(ld(b, Type::I32, 1), t, {}, f, {});
      b.set_block(t);
      if (k == 7) arm_val = ld(b, Type::I64, 1);
      b.br(j);
      b.set_block(f);
      b.br(j);
      b.set_block(j);
    }
    st(b, leak ? arm_val : base, 0);
    b.ret();
  };
  rejects("a use of an arm's value 1993 joins later",
          [&](Builder& b) { diamonds(b, true); });
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    diamonds(b, false);
    std::string err;
    expect(verify(fn, &err), "verify accepts 2000 diamonds: " + err);
  }
  rejects("an over-aligned alloca", [](Builder& b) {
    st(b, b.alloca_(64, 32), 0);
    b.ret();
  });
  rejects("an alloca of 2 GiB", [](Builder& b) {
    st(b, b.alloca_(2u << 30, 16), 0);
    b.ret();
  });
  // Malformed IR that the Builder cannot produce: verify must reject it
  // without reading out of range.
  auto rejects_raw = [](const std::string& what,
                        const std::function<void(Function&)>& break_it) {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    Block j = b.block();
    Value x = ld(b, Type::I64, 0);
    st(b, b.add(x, x), 0);
    b.call(helpers()[6].sysv, helpers()[6].sig, {x});
    b.br(j);
    b.set_block(j);
    b.ret();
    std::string err;
    expect(verify(fn, &err), "rejects_raw base case: " + err);
    break_it(fn);
    err.clear();
    expect(!verify(fn, &err) && !err.empty(), "verify rejects " + what);
  };
  auto find = [](Function& fn, Op op) -> Inst& {
    for (Inst& in : fn.insts)
      if (in.op == op) return in;
    return fn.insts[0];
  };
  rejects_raw("a branch to a missing block",
              [&](Function& fn) { find(fn, Op::Br).a = 7; });
  rejects_raw("call arguments past the extra pool",
              [&](Function& fn) { find(fn, Op::Call).b = 1000; });
  rejects_raw("a call with a bad signature index",
              [&](Function& fn) { find(fn, Op::Call).c = 99; });
  rejects_raw("a missing operand",
              [&](Function& fn) { find(fn, Op::Add).b = kNone; });
  rejects_raw("an operand id out of range",
              [&](Function& fn) { find(fn, Op::Add).a = 1u << 20; });
  rejects_raw("an instruction type out of range", [&](Function& fn) {
    find(fn, Op::Ret).type = static_cast<Type>(255);
  });
  rejects_raw("a call signature type out of range", [&](Function& fn) {
    fn.sigs[0].args[0] = static_cast<Type>(200);
  });
  rejects_raw("a param that names another block",
              [&](Function& fn) { fn.insts[0].a = 123456; });
  rejects_raw("a param with the wrong index",
              [&](Function& fn) { fn.insts[1].b = 0; });
  rejects_raw("an unplaced alloca with alignment 0", [&](Function& fn) {
    Inst in;
    in.op = Op::Alloca;
    in.type = Type::I64;
    in.a = 8;
    in.b = 0;
    fn.insts.push_back(in);
  });

  Function fn;
  Builder b(fn, 2, Sig{Type::F64, {Type::I64, Type::I64}});
  Value x = ld(b, Type::F64, 0);
  b.ret(b.fma(x, x, b.sqrt(x), FmaKind::NegMulSub));
  std::string err;
  expect(verify(fn, &err), "verify accepts a valid function: " + err);
  const std::string d = dump(fn);
  expect(d.find("Fma.nms") != std::string::npos &&
             d.find("Sqrt") != std::string::npos &&
             d.find("Ret") != std::string::npos &&
             d.find("Load [v0 + 0]") != std::string::npos,
         "dump names the ops:\n" + d);
  // compile() reports errors instead of failing silently.
  Code code;
  err.clear();
  expect(!compile(fn, Target::x64_avx2(Abi::SysV), code, &err) && !err.empty(),
         "compile rejects lanes that do not match the target");
}

// RoundEven (the interpreter, the folder and the SSE2 helper) must not
// depend on the current rounding mode; FRINTN and roundsd do not.
void test_rounding_modes() {
  std::vector<double> xs;
  for (int k = -40; k <= 40; ++k)
    for (double d : {0.0, 0.25, 0.5, 0.75, 0.4999999999999999})
      xs.push_back(k * 0.5 + (k < 0 ? -d : d));
  xs.push_back(4503599627370495.5);
  xs.push_back(-4503599627370495.5);
  std::vector<double> ref;
  for (double x : xs) ref.push_back(sem::round_even(x));
  for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    std::fesetround(mode);
    bool ok = true;
    for (size_t i = 0; i < xs.size(); ++i)
      ok &= sem::round_even(xs[i]) == ref[i];
    std::fesetround(FE_TONEAREST);
    expect(ok, "round_even is independent of rounding mode " +
                   std::to_string(mode));
  }
  bool ok = true;
  for (size_t i = 0; i < xs.size(); ++i) ok &= ref[i] == std::nearbyint(xs[i]);
  expect(ok, "round_even matches nearbyint in the default mode");
}

// [p + c1] + c2 where c1 + c2 overflows int64 (the IR's add wraps).
void test_wrapped_address() {
  check("wrapped address sum", [](Builder& b) {
    Value p =
        b.add(b.add(b.arg(0), b.ci64(INT64_MIN)), b.ci64(INT64_MAX));  // in - 1
    st(b, b.load(Type::F64, p, 9), 0);
    b.ret();
  });
}

// A value that only flows around a loop into block parameters that nothing
// reads is dead, with its parameters: the optimizer drops them, and the
// loop keeps its result. Both edges of a BrCond into one block and a
// parameter fed by another dead parameter are covered.
void test_dead_params() {
  const auto body = [](Builder& b) {
    // for i in 0..5: acc += in[i]; dead = dead * 3.0 + i; dead2 = dead
    Block loop = b.block({Type::I64, Type::F64, Type::F64, Type::F64}),
          step = b.block({Type::F64, Type::F64}), done = b.block();
    b.br(loop, {b.ci64(0), b.cf64(0), ld(b, Type::F64, 7), b.cf64(0)});
    b.set_block(loop);
    Value i = b.param(loop, 0), acc = b.param(loop, 1), dead = b.param(loop, 2);
    Value acc2 = b.add(acc, b.load_idx(Type::F64, b.arg(0), i, 3));
    Value dead2 = b.add(b.mul(dead, b.cf64(3.0)), b.i64_to_f64(i));
    Value odd = b.cmp(Cond::Ne, b.band(i, b.ci64(1)), b.ci64(0));
    b.br_cond(odd, step, {acc2, dead2}, step, {acc2, dead});
    b.set_block(step);
    Value i2 = b.add(i, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(5)), loop,
              {i2, b.param(step, 0), b.param(step, 1), b.param(step, 1)}, done,
              {});
    b.set_block(done);
    st(b, acc2, 0);
    b.ret();
  };
  check("dead loop parameters", body);
  Function fn;
  {
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    body(b);
  }
  optimize(fn);
  std::string err;
  expect(verify(fn, &err), "dead loop parameters verify: " + err);
  size_t params = 0;
  for (size_t k = 1; k < fn.blocks.size(); ++k)
    params += fn.blocks[k].params.size();
  // i and acc; step's first parameter is acc2 on both edges.
  expect(params == 2, "dead loop parameters: " + std::to_string(params) +
                          " parameters left, want 2");
}

// Blocks that no path reaches. verify checks their branch argument counts,
// as it checks every block's structure, because dce edits their argument
// lists too: it once indexed its per-parameter table with a dead block's
// longer argument list, past the table's end. And code generation leaves
// them out: a call (or an Fma that becomes one) that only a dead block
// holds does not make compile_wasm import a table, whether the block was
// dead from the start or became dead when a constant branch folded.
bool imports_table(const WasmModule& m) {
  static const std::string name = "table";
  return std::search(m.bytes.begin(), m.bytes.end(), name.begin(),
                     name.end()) != m.bytes.end();
}

void test_unreachable_blocks() {
  const Helper& h = helpers()[6];
  // target's parameter is dead; a block that no path reaches branches to
  // target with `dead_args` arguments.
  const auto with_dead_branch = [](Builder& b, int dead_args) {
    Block target = b.block({Type::I64}), dead = b.block();
    Value v = ld(b, Type::I64, 0);
    b.br(target, {v});
    b.set_block(dead);
    b.br(target, std::vector<Value>((size_t)dead_args, v));
    b.set_block(target);
    st(b, b.add(v, b.ci64(1)), 0);
    b.ret();
  };
  {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      with_dead_branch(b, 3);
    }
    std::string err;
    expect(!verify(fn, &err) && err.find("malformed") != std::string::npos,
           "verify rejects a dead block's branch with 3 arguments for 1 "
           "parameter: " +
               err);
    // optimize() itself, which compile and compile_wasm reach only after
    // verify: it leaves that edge alone rather than read past its table.
    Function g = fn;
    optimize(g);
    Code code;
    expect(!compile(fn, Target::host(), code, &err),
           "compile refuses a dead block's branch with 3 arguments");
    WasmModule m;
    expect(!compile_wasm({{&fn, "f"}}, WasmOptions(), m, &err),
           "compile_wasm refuses a dead block's branch with 3 arguments");
  }
  check("a dead block's branch to a dead parameter",
        [&](Builder& b) { with_dead_branch(b, 1); });
  {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      with_dead_branch(b, 1);
    }
    optimize(fn);
    std::string err;
    expect(
        verify(fn, &err),
        "verify after dce drops a parameter that a dead block passes: " + err);
    expect(fn.blocks[1].params.empty(),
           "dce drops the dead parameter of a block that a dead block "
           "branches to");
  }
  // Dead from the start: a block with no predecessors holds the only call
  // and the only Fma (which WebAssembly lowers to a helper call).
  const auto dead_call = [&](Builder& b) {
    Block dead = b.block(), done = b.block();
    Value x = ld(b, Type::I64, 0), f = ld(b, Type::F64, 1);
    b.br(done);
    b.set_block(dead);
    b.call(h.sysv, h.sig, {x});
    st(b, b.fma(f, f, f), 1);
    b.br(done);
    b.set_block(done);
    st(b, x, 0);
    b.ret();
  };
  // Dead after folding: br_cond on the constant 0.
  const auto folded_call = [&](Builder& b) {
    Block called = b.block(), done = b.block();
    Value x = ld(b, Type::I64, 0);
    b.br_cond(b.ci32(0), called, {}, done, {});
    b.set_block(called);
    b.call(h.sysv, h.sig, {x});
    b.br(done);
    b.set_block(done);
    st(b, x, 0);
    b.ret();
  };
  // A dead block that branches to a loop header. Promoting out[0] to a
  // register adds a header parameter, and the promotion passes the new
  // argument only on the edges that a path reaches.
  const auto dead_into_loop = [](Builder& b) {
    Block head = b.block({Type::I64}), body = b.block(), done = b.block(),
          dead = b.block();
    const MemTag tag{2, false, true};
    Value out = b.arg(1), x = ld(b, Type::F64, 1), n = ld(b, Type::I64, 2);
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    Value i = b.param(head, 0);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    b.store(b.add(b.load(Type::F64, out, 0, tag), x), out, 0, tag);
    b.br(head, {b.add(i, b.ci64(1))});
    b.set_block(dead);
    b.br(head, {b.ci64(3)});
    b.set_block(done);
    b.ret();
  };
  check("a dead block that branches to a loop header", dead_into_loop);
  // A dead block that branches to a loop's exit block, which reads a
  // value from the loop. compile's close_loops, which also runs without
  // the optimizer, gives the exit block a parameter for that value.
  const auto dead_into_exit = [](Builder& b) {
    Block head = b.block({Type::I64}), body = b.block(), done = b.block(),
          dead = b.block();
    Value n = ld(b, Type::I64, 2);
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    Value i = b.param(head, 0);
    Value sq = b.mul(i, i);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    b.br(head, {b.add(i, b.ci64(1))});
    b.set_block(dead);
    b.br(done);
    b.set_block(done);
    st(b, sq, 0);
    b.ret();
  };
  check("a dead block that branches to a loop exit", dead_into_exit);
  {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      dead_into_exit(b);
    }
    close_loops(fn);
    std::string err;
    expect(verify(fn, &err),
           "verify after close_loops adds a loop exit parameter that a dead "
           "block branches to: " +
               err);
    expect(fn.blocks[3].params.size() == 1,
           "close_loops adds a parameter to the loop exit (otherwise this "
           "case tests nothing)");
  }
  {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      dead_into_loop(b);
    }
    const size_t params = fn.blocks[1].params.size();
    optimize(fn);
    std::string err;
    expect(verify(fn, &err),
           "verify after optimize adds a loop header parameter that a dead "
           "block branches to: " +
               err);
    expect(fn.blocks[1].params.size() > params,
           "the optimizer adds a parameter to the loop header (otherwise "
           "this case tests nothing)");
    const Inst& t = fn.insts[fn.blocks[4].insts.back()];
    expect(fn.blocks[4].params.empty() && fn.blocks[4].insts.size() == 1 &&
               t.op == Op::Br && t.a == 4 && t.c == 0,
           "dce leaves a dead block as an empty loop to itself");
  }
  check("a call in a dead block", dead_call);
  check("a call behind a constant false branch", folded_call);
  for (const bool optimize_it : {false, true}) {
    for (int which = 0; which < 2; ++which) {
      if (which == 1 && !optimize_it) continue;  // reachable until folded
      Function fn;
      {
        Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
        if (which == 0)
          dead_call(b);
        else
          folded_call(b);
      }
      std::string err;
      expect(verify(fn, &err), "dead call verify: " + err);
      WasmOptions opt;
      opt.optimize = optimize_it;
      WasmModule m;
      const std::string tag =
          std::string(which == 0 ? "a call in a dead block"
                                 : "a call behind a constant false branch") +
          (optimize_it ? " (optimized)" : "");
      expect(compile_wasm({{&fn, "f"}}, opt, m, &err), tag + ": " + err);
      expect(!imports_table(m), tag + ": the module imports no table");
      if (optimize_it) {
        Function g = fn;
        optimize(g);
        expect(verify(g, &err), tag + ": verify after optimize: " + err);
      }
    }
  }
}

// A chain of guards that all branch to one shared, cold failure block
// (thousands of predecessors, as a log density's reject path has), run
// natively. The dominator computation and liveness used to be quadratic
// in such a function; bench_veclift times it.
void test_shared_exit() {
  const auto body = [](Builder& b) {
    const int n = 5000;
    Block fail = b.block({Type::F64, Type::I64});
    b.set_cold(fail);
    Value acc = b.cf64(0.0);
    for (int i = 0; i < n; ++i) {
      acc = b.add(acc, b.mul(ld(b, Type::F64, i), ld(b, Type::F64, i + 7)));
      Block next = b.block();
      b.br_cond(b.cmp(Cond::Ord, acc, acc), next, {}, fail, {acc, b.ci64(i)});
      b.set_block(next);
    }
    st(b, acc, 0);
    b.ret();
    b.set_block(fail);
    st(b, b.param(fail, 0), 1);
    st(b, b.param(fail, 1), 2);
    b.ret();
  };
  check("shared failure block with 5000 predecessors", body);
  Function fn;
  {
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    body(b);
  }
  const std::vector<uint32_t> order = rpo(fn);
  const std::vector<uint32_t> idom = dominators(fn, order);
  // The first guard sits in the entry block, so it dominates the failure
  // block (block 1); each guard dominates the next.
  bool ok = idom[1] == 0;
  for (size_t k = 3; k < fn.blocks.size(); ++k) ok &= idom[k] == k - 1;
  expect(ok, "shared failure block: immediate dominators");
}

// dominators() and dom_order() against dominance by definition (a
// dominates b when b cannot be reached from the entry without a), on the
// control flow of fuzz programs.
void test_dominators_brute() {
  int checked = 0;
  for (uint64_t seed = 1; seed <= 300; ++seed) {
    Function fn;
    Builder b(fn, 2, Sig{Type::F64, {Type::I64, Type::I64}});
    FuzzGen g(seed, b, false);
    g.program();
    const size_t nb = fn.blocks.size();
    const std::vector<uint32_t> order = rpo(fn);
    const std::vector<uint32_t> idom = dominators(fn, order);
    const DomOrder dom = dom_order(idom, order);
    auto reach = [&](uint32_t skip) {
      std::vector<uint8_t> seen(nb, 0);
      std::vector<uint32_t> st;
      if (skip != 0) {
        seen[0] = 1;
        st.push_back(0);
      }
      while (!st.empty()) {
        const uint32_t x = st.back();
        st.pop_back();
        Function::Edge e[2];
        const int ns = fn.succs(fn.insts[fn.blocks[x].insts.back()], e);
        for (int k = 0; k < ns; ++k)
          if (e[k].block != skip && !seen[e[k].block]) {
            seen[e[k].block] = 1;
            st.push_back(e[k].block);
          }
      }
      return seen;
    };
    const std::vector<uint8_t> all = reach(kNone);
    for (uint32_t a = 0; a < nb; ++a) {
      if (!all[a]) continue;
      const std::vector<uint8_t> r = reach(a);
      for (uint32_t c = 0; c < nb; ++c) {
        if (!all[c]) continue;
        const bool want = a == c || !r[c];
        if (dom.dominates(a, c) != want) {
          expect(false, "dominance of block " + std::to_string(c) + " by " +
                            std::to_string(a) + ", seed " +
                            std::to_string(seed));
          return;
        }
        ++checked;
      }
    }
  }
  expect(checked > 10000,
         "dominators: only " + std::to_string(checked) + " pairs checked");
}

// Store-to-load forwarding across blocks: a block with one incoming edge
// reads what its predecessor stored, and a loop header (two edges) does
// not take the value stored before the loop, since the back edge stores
// another.
void test_forward_across_blocks() {
  const auto one_edge = [](Builder& b) {
    Value p = b.alloca_(16);
    b.store(ld(b, Type::F64, 3), p, 0);
    Block next = b.block(), other = b.block();
    b.br_cond(b.cmp(Cond::Lt, ld(b, Type::I64, 0), b.ci64(0)), next, {}, other,
              {});
    b.set_block(next);
    st(b, b.load(Type::F64, p, 0), 0);
    b.ret();
    b.set_block(other);
    st(b, b.load(Type::F64, p, 0), 1);
    b.ret();
  };
  check("forward a store into a block with one edge", one_edge);
  check("forward around a loop", [](Builder& b) {
    // p[0] = in[3]; for i in 0..4: out[i] = p[0]; p[0] = p[0] * 2 + i
    Value p = b.alloca_(16);
    b.store(ld(b, Type::F64, 3), p, 0);
    Block loop = b.block({Type::I64}), done = b.block();
    b.br(loop, {b.ci64(0)});
    b.set_block(loop);
    Value i = b.param(loop, 0);
    Value x = b.load(Type::F64, p, 0);
    b.store(x, b.add(b.arg(1), b.shl(i, b.ci64(3))));
    b.store(b.add(b.mul(x, b.cf64(2.0)), b.i64_to_f64(i)), p, 0);
    Value i2 = b.add(i, b.ci64(1));
    b.br_cond(b.cmp(Cond::Lt, i2, b.ci64(4)), loop, {i2}, done, {});
    b.set_block(done);
    b.ret();
  });
  Function fn;
  {
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    one_edge(b);
  }
  optimize(fn);
  int loads = 0;
  for (const BlockData& bd : fn.blocks)
    for (uint32_t id : bd.insts)
      loads += fn.insts[id].op == Op::Load && fn.insts[id].type == Type::F64;
  // in[3] only: both branch blocks read the stored value directly.
  expect(loads == 1, "forward a store into a block with one edge: " +
                         std::to_string(loads) + " f64 loads left, want 1");
}

// A vector load of words that were just stored one by one becomes a
// splat and lane inserts of the stored values (the load would wait for
// the stores to reach the cache). With one lane unknown it stays a load.
void test_vector_from_words() {
  for (int W : {2, 4, 8})
    for (bool all : {true, false}) {
      const auto body = [W, all](Builder& b) {
        Value out = b.arg(1);
        Value p = b.alloca_(8 * W);
        for (int l = 0; l < W; ++l)
          b.store(b.mul(ld(b, Type::F64, l), b.cf64(2.0 + l)), p, 8 * l);
        // The words also go to out, which is then read back as a vector.
        for (int l = 0; l < W; ++l) {
          if (!all && l == W - 1) continue;
          b.store(b.add(ld(b, Type::F64, l), b.cf64(1.0)), out, 8 * (100 + l));
        }
        // An i32 word: the lane's f64 is not known.
        if (!all) b.store(b.ci32(7), out, 8 * (100 + W - 1));
        st(b, b.load(Type::F64V, p, 0), 0);
        st(b, b.add(b.load(Type::F64V, out, 8 * 100), b.splat(b.cf64(0.5))), 1);
        b.ret();
      };
      const std::string what =
          "vector load of stored words W=" + std::to_string(W) +
          (all ? "" : ", one unknown");
      check(what, body, Type::Void, W);
      Function fn;
      {
        Builder b(fn, W, Sig{Type::Void, {Type::I64, Type::I64}});
        body(b);
      }
      optimize(fn);
      int vloads = 0;
      for (const BlockData& bd : fn.blocks)
        for (uint32_t id : bd.insts)
          vloads +=
              fn.insts[id].op == Op::Load && fn.insts[id].type == Type::F64V;
      expect(vloads == (all ? 0 : 1),
             what + ": " + std::to_string(vloads) + " vector loads left");
    }
  // Words that were only loaded stay one vector load: no store to wait for.
  for (int W : {2, 4}) {
    const auto body = [](Builder& b) {
      Value in = b.arg(0);
      Value s = b.load(Type::F64, in, 0);
      for (int l = 1; l < b.lanes(); ++l)
        s = b.add(s, b.load(Type::F64, in, 8 * l));
      Value v = b.load(Type::F64V, in, 0);  // before any store to out
      st(b, s, 0);
      st(b, v, 1);
      b.ret();
    };
    check("vector load of loaded words W=" + std::to_string(W), body,
          Type::Void, W);
    Function fn;
    {
      Builder b(fn, W, Sig{Type::Void, {Type::I64, Type::I64}});
      body(b);
    }
    optimize(fn);
    int vloads = 0;
    for (const BlockData& bd : fn.blocks)
      for (uint32_t id : bd.insts)
        vloads +=
            fn.insts[id].op == Op::Load && fn.insts[id].type == Type::F64V;
    expect(vloads == 1, "vector load of loaded words W=" + std::to_string(W) +
                            ": " + std::to_string(vloads) +
                            " vector loads, want 1");
  }
}

// Memory tags (MemTag, kCallNoMem): what the optimizer may assume, checked
// in the optimized IR, and every program also run against the interpreter.
// in is readonly (class 1); out's f64 words are class 2 and its integer
// words class 3, as in the fuzzer.
constexpr uint8_t kIn = 1, kOutF = 2, kOutI = 3;
const MemTag kInTag{kIn, true, true}, kOutFTag{kOutF, false, true},
    kOutITag{kOutI, false, true};

// Loads and stores of `t` at [base + disp] (any base when base is kNone),
// in the given blocks (all when empty).
int count_mem(const Function& fn, Op op, Type t, int32_t disp,
              const std::vector<uint32_t>& blocks = {}) {
  int n = 0;
  for (uint32_t b = 0; b < fn.blocks.size(); ++b) {
    if (!blocks.empty() &&
        std::find(blocks.begin(), blocks.end(), b) == blocks.end())
      continue;
    for (uint32_t id : fn.blocks[b].insts) {
      const Inst& in = fn.insts[id];
      n += in.op == op && in.type == t && !is_indexed(in) &&
           (int32_t)in.b == disp;
    }
  }
  return n;
}
Function optimized(const std::function<void(Builder&, bool)>& body) {
  Function fn;
  {
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    body(b, false);
  }
  optimize(fn);
  std::string err;
  if (!verify(fn, &err)) expect(false, "optimized program verifies: " + err);
  return fn;
}

void test_memory_tags() {
  const Helper& hdd = helpers()[0];  // h_dd: no memory
  const Helper& bump = helpers().back();
  // x = out[0]; a store elsewhere; y = out[0]: the store's class decides
  // whether y is x.
  const auto reload = [&](int kind) {
    return [&, kind](Builder& b, bool ms) {
      Value out = b.arg(1);
      Value x = b.load(Type::F64, out, 0, kOutFTag);
      Value v = ld(b, Type::I64, 1);
      Value i = b.band(ld(b, Type::I64, 2), b.ci64(15));
      switch (kind) {
        case 0:  // an integer word by index (class 3): y is x
          b.store_idx(v, b.add(out, b.ci64(128 * 8)), i, 3, kOutITag);
          break;
        case 1:  // f64 words by index (class 2): reload
          b.store_idx(ld(b, Type::F64, 4), out, i, 3, kOutFTag);
          break;
        case 2:  // an untagged store: reload
          b.store_idx(v, b.add(out, b.ci64(128 * 8)), i, 3);
          break;
        case 3:  // a call that touches no memory: y is x
          b.store(b.call(ms ? hdd.ms : hdd.sysv, hdd.sig,
                         {x, ld(b, Type::F64, 5)}, true),
                  out, 8);
          break;
        case 4:  // the same call, not marked: reload
          b.store(
              b.call(ms ? hdd.ms : hdd.sysv, hdd.sig, {x, ld(b, Type::F64, 5)}),
              out, 8);
          break;
        default:  // a call that writes out[0]
          b.call(ms ? bump.ms : bump.sysv, bump.sig, {out, x});
          break;
      }
      Value y = b.load(Type::F64, out, 0, kOutFTag);
      b.store(b.sub(y, x), out, 16, kOutFTag);
      b.ret();
    };
  };
  const char* names[] = {"class 3 store", "class 2 store", "untagged store",
                         "nomem call",    "call",          "writing call"};
  const int want[] = {1, 2, 2, 1, 2, 2};
  for (int k = 0; k < 6; ++k) {
    check_ms(std::string("tags: reload after a ") + names[k], reload(k));
    const Function fn = optimized(reload(k));
    const int n = count_mem(fn, Op::Load, Type::F64, 0);
    expect(n == want[k], std::string("tags: loads of out[0] after a ") +
                             names[k] + ": " + std::to_string(n));
  }
  // A readonly load is one value across stores and calls that may write
  // memory, and across blocks (value numbering over the dominator tree).
  const auto ro = [&](Builder& b, bool ms) {
    Value in = b.arg(0), out = b.arg(1);
    Value x = b.load(Type::F64, in, 24, kInTag);
    b.call(ms ? bump.ms : bump.sysv, bump.sig, {out, x});
    b.store(x, out, 8);  // untagged
    Block t = b.block(), f = b.block();
    b.br_cond(b.cmp(Cond::Lt, ld(b, Type::I64, 3), b.ci64(0)), t, {}, f, {});
    b.set_block(t);
    st(b, b.add(b.load(Type::F64, in, 24, kInTag), x), 3);
    b.ret();
    b.set_block(f);
    st(b, b.mul(b.load(Type::F64, in, 24, kInTag), x), 4);
    b.ret();
  };
  check_ms("tags: readonly loads", ro);
  {
    const Function fn = optimized(ro);
    expect(count_mem(fn, Op::Load, Type::F64, 24) == 1,
           "tags: one readonly load of in[3]");
  }
  // Dead stores: an overwritten store goes, unless a TrapIf exit (which
  // hands memory back) or a load that may alias it comes between.
  const auto dse = [&](int kind) {
    return [kind](Builder& b, bool) {
      // Readonly loads of in, which no store to out can feed.
      Value in = b.arg(0), out = b.arg(1);
      Value x = b.load(Type::F64, in, 8, kInTag),
            y = b.load(Type::F64, in, 16, kInTag);
      b.store(x, out, 40, kOutFTag);
      if (kind == 1)
        b.trap_if(
            b.cmp(Cond::Lt, b.load(Type::I64, in, 8 * 67, kInTag), b.ci64(0)),
            7);
      if (kind == 2) {
        Value i = b.band(b.load(Type::I64, in, 8 * 66, kInTag), b.ci64(15));
        b.store(b.load_idx(Type::F64, out, i, 3, kOutFTag), out, 8 * 9,
                kOutFTag);
      }
      b.store(y, out, 40, kOutFTag);
      b.ret(b.ci32(0));
    };
  };
  for (int k = 0; k < 3; ++k) {
    const char* nm[] = {"", " across a TrapIf", " read between"};
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::I32, {Type::I64, Type::I64}});
      dse(k)(b, false);
    }
    optimize(fn);
    const int n = count_mem(fn, Op::Store, Type::F64, 40);
    expect(n == (k == 0 ? 1 : 2),
           std::string("tags: dead store") + nm[k] + ": " + std::to_string(n));
    check_ms(std::string("tags: dead store") + nm[k], dse(k), Type::I32);
  }
  // Loops: for i < n (n = in[64 + 4] & 7 = 7): acc += in[2] (readonly, movable:
  // hoisted), out[100] = out[100] * 0.5 + in[i] (promoted: no access in the
  // loop), with a cold arm that calls h_bump on out[100] when in[i] < 0,
  // and a TrapIf exit. `taint`: an untagged store in the loop (out's
  // integer half) may alias out[100], so it stays in memory; the readonly
  // load is still hoisted.
  uint32_t head = 0, body_b = 0, arm_b = 0, join_b = 0;
  const auto loop = [&](bool taint, bool movable, bool trap) {
    return [&, taint, movable, trap](Builder& b, bool ms) {
      Value in = b.arg(0), out = b.arg(1);
      Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
      // out starts as 0x5A5A... (about 1e127): small words show updates.
      b.store(b.cf64(0.25), out, 800, kOutFTag);
      b.store(b.cf64(-0.75), out, 808, kOutFTag);
      const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                  arm = b.block(), join = b.block(), done = b.block();
      head = h.id;
      body_b = body.id;
      arm_b = arm.id;
      join_b = join.id;
      b.set_cold(arm);
      b.br(h, {b.ci64(0), b.cf64(0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      MemTag inv = kInTag;
      inv.movable = movable;
      Value k = b.load(Type::F64, in, 16, inv);
      Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
      Value w = b.load(Type::F64, out, 800, kOutFTag);
      b.store(b.fma(w, b.cf64(0.5), e), out, 800, kOutFTag);
      if (taint)  // an untagged store by index: it may hit out[100]
        b.store_idx(i, b.add(out, b.ci64(128 * 8)), b.band(i, b.ci64(3)), 3);
      if (trap) b.trap_if(b.cmp(Cond::Gt, e, b.cf64(1e300)), 3);
      b.br_cond(b.cmp(Cond::Lt, e, b.cf64(0)), arm, {}, join, {});
      b.set_block(arm);
      b.call(ms ? bump.ms : bump.sysv, bump.sig, {b.add(out, b.ci64(800)), k});
      b.br(join, {});
      b.set_block(join);
      b.br(h, {b.add(i, b.ci64(1)), b.add(acc, k)});
      b.set_block(done);
      st(b, acc, 5);
      b.ret(b.ci32(0));
    };
  };
  for (int k = 0; k < 4; ++k) {
    const bool taint = k == 1, movable = k != 2, trap = k != 3;
    const std::string nm =
        std::string("tags: loop") + (taint ? ", untagged store" : "") +
        (movable ? "" : ", not movable") + (trap ? "" : ", no TrapIf");
    check_ms(nm, loop(taint, movable, trap), Type::I32);
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::I32, {Type::I64, Type::I64}});
      loop(taint, movable, trap)(b, false);
    }
    optimize(fn);
    std::string err;
    expect(verify(fn, &err), nm + " verifies: " + err);
    const std::vector<uint32_t> hot = {head, body_b, join_b};
    const int inv = count_mem(fn, Op::Load, Type::F64, 16, hot);
    expect(inv == (movable ? 0 : 1),
           nm + ": loads of in[2] in the loop: " + std::to_string(inv));
    const int mem = count_mem(fn, Op::Load, Type::F64, 800, hot) +
                    count_mem(fn, Op::Store, Type::F64, 800, hot);
    // Promoted: memory is written back before the TrapIf (one store), and
    // around the cold call only in the arm and at the exit.
    expect(
        mem == (taint  ? 2
                : trap ? 1
                       : 0),
        nm + ": accesses of out[100] in the hot loop: " + std::to_string(mem));
  }
  // A movable load that a store in the loop may change stays in the loop:
  // for i < n: k = out[101]; out[100 + (i & 1)] = k + in[i]; acc += k.
  // And one that a call may change: the same with h_bump(out + 101).
  for (int k = 0; k < 2; ++k) {
    const bool call = k == 1;
    check_ms(
        call ? "tags: no hoist past a call" : "tags: no hoist past a store",
        [&, call](Builder& b, bool ms) {
          Value in = b.arg(0), out = b.arg(1);
          Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
          b.store(b.cf64(0.25), out, 800, kOutFTag);
          b.store(b.cf64(-0.75), out, 808, kOutFTag);
          const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                      done = b.block();
          b.br(h, {b.ci64(0), b.cf64(0)});
          b.set_block(h);
          Value i = b.param(h, 0), acc = b.param(h, 1);
          b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
          b.set_block(body);
          Value kv = b.load(Type::F64, out, 808, kOutFTag);
          Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
          if (call)
            b.call(ms ? bump.ms : bump.sysv, bump.sig,
                   {b.add(out, b.ci64(808)), e});
          else
            b.store_idx(b.add(kv, e), b.add(out, b.ci64(800)),
                        b.band(i, b.ci64(1)), 3, kOutFTag);
          b.br(h, {b.add(i, b.ci64(1)), b.add(acc, kv)});
          b.set_block(done);
          st(b, acc, 5);
          b.ret();
        });
  }
  // A loop around an irreducible cycle: X enters A or B, A updates
  // out[100] and goes to B, B goes back to A twice in all. Neither A nor B
  // heads a natural loop, so out[100] must not be carried around A-B as if
  // it did not change there.
  {
    const auto irr = [&](Builder& b, bool) {
      Value in = b.arg(0), out = b.arg(1);
      Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
      b.store(b.cf64(0.25), out, 800, kOutFTag);
      const Block h = b.block({Type::I64}), x = b.block(),
                  a = b.block({Type::I64}), bl = b.block({Type::I64}),
                  latch = b.block(), done = b.block();
      b.br(h, {b.ci64(0)});
      b.set_block(h);
      Value i = b.param(h, 0);
      b.br_cond(b.cmp(Cond::Lt, i, n), x, {}, done, {});
      b.set_block(x);
      b.br_cond(b.cmp(Cond::Eq, b.band(i, b.ci64(1)), b.ci64(0)), a,
                {b.ci64(0)}, bl, {b.ci64(0)});
      b.set_block(a);
      Value j = b.param(a, 0);
      Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
      Value w = b.load(Type::F64, out, 800, kOutFTag);
      b.store(b.fma(w, b.cf64(0.5), e), out, 800, kOutFTag);
      b.br(bl, {b.add(j, b.ci64(1))});
      b.set_block(bl);
      Value jb = b.param(bl, 0);
      b.br_cond(b.cmp(Cond::Lt, jb, b.ci64(2)), a, {jb}, latch, {});
      b.set_block(latch);
      b.br(h, {b.add(i, b.ci64(1))});
      b.set_block(done);
      b.ret();
    };
    check_ms("tags: loop around an irreducible cycle", irr);
  }
  // A word that a movable load reads and a store that is not movable
  // writes: promotion would write it back where no store ran, which only
  // a movable store allows. It stays in memory.
  {
    const auto ldst = [&](Builder& b, bool) {
      Value in = b.arg(0), out = b.arg(1);
      Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
      b.store(b.cf64(0.25), out, 800, kOutFTag);
      const Block h = b.block({Type::I64}), body = b.block(), done = b.block();
      head = h.id;
      body_b = body.id;
      b.br(h, {b.ci64(0)});
      b.set_block(h);
      Value i = b.param(h, 0);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
      Value w = b.load(Type::F64, out, 800, kOutFTag);
      MemTag fixed = kOutFTag;
      fixed.movable = false;
      b.store(b.fma(w, b.cf64(0.5), e), out, 800, fixed);
      b.br(h, {b.add(i, b.ci64(1))});
      b.set_block(done);
      b.ret();
    };
    check_ms("tags: loop, store not movable", ldst);
    const Function fn = optimized(ldst);
    const int mem = count_mem(fn, Op::Load, Type::F64, 800, {head, body_b}) +
                    count_mem(fn, Op::Store, Type::F64, 800, {head, body_b});
    expect(mem == 2,
           "tags: loop, store not movable: accesses of out[100] in "
           "the loop: " +
               std::to_string(mem));
  }
  // Exits that carry arguments into one block: done(acc) is reached from
  // the header and from the body, so promotion splits both edges to write
  // out[100] back.
  {
    const auto exits = [&](Builder& b, bool) {
      Value in = b.arg(0), out = b.arg(1);
      Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
      b.store(b.cf64(0.25), out, 800, kOutFTag);
      const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                  done = b.block({Type::F64});
      b.br(h, {b.ci64(0), b.cf64(1)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {acc});
      b.set_block(body);
      Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
      Value w = b.load(Type::F64, out, 800, kOutFTag);
      Value nw = b.fma(w, b.cf64(0.5), e);
      b.store(nw, out, 800, kOutFTag);
      Value acc2 = b.add(acc, nw);
      b.br_cond(b.cmp(Cond::Gt, nw, b.cf64(1e300)), done, {acc2}, h,
                {b.add(i, b.ci64(1)), acc2});
      b.set_block(done);
      st(b, b.param(done, 0), 5);
      b.ret();
    };
    check_ms("tags: loop exits with arguments", exits);
  }
  // The verifier and the dump.
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    Value x = b.load(Type::F64, b.arg(0), 8, kInTag);
    b.store(x, b.arg(1), 0, kOutFTag);
    b.call(hdd.sysv, hdd.sig, {x, x}, true);
    b.ret();
    const std::string d = dump(fn);
    expect(d.find("alias1 readonly movable") != std::string::npos &&
               d.find("alias2 movable") != std::string::npos &&
               d.find("nomem") != std::string::npos,
           "tags: dump shows them");
    std::string err;
    expect(verify(fn, &err), "tags: verify accepts them: " + err);
    fn.insts[fn.blocks[0].insts[1]].aux2 |= kMemReadonly;  // the store
    expect(!verify(fn, &err), "tags: verify rejects a readonly store");
  }
}
}  // namespace

// A C function of pointers (sig_of marks them): *p = *p * 0.5 + x, and
// the next word.
double* h_ptr_step(double* p, double x) {
  *p = *p * 0.5 + x;
  return p + 1;
}
#if defined(VLT_MS_ABI)
VLT_MSABI double* h_ptr_step_ms(double* p, double x) {
  *p = *p * 0.5 + x;
  return p + 1;
}
#endif
// Loop-invariant code motion and scalar promotion (opt.cpp loop_licm),
// checked in the optimized IR, and every program also run against the
// interpreter. The loops run i = 0 .. 6 (n = in[64 + 4] & 7 = 7) through
// a header that tests i < n.
int count_op(const Function& fn, Op op, const std::vector<uint32_t>& blocks) {
  int n = 0;
  for (uint32_t b : blocks)
    for (uint32_t id : fn.blocks[b].insts) n += fn.insts[id].op == op;
  return n;
}
void test_loop_licm() {
  uint32_t head = 0, body_b = 0, arm_b = 0, join_b = 0;
  // A chain of invariant values, each reading the last: a readonly load,
  // f64 ops, a conversion and an integer And. Moves to the preheader in one
  // pass. The indexed load that the And feeds stays: its index is computed
  // in the loop, so the load may be readable only there.
  const auto chain = [&](Builder& b, bool) {
    Value in = b.arg(0);
    Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
    const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                done = b.block();
    head = h.id;
    body_b = body.id;
    b.br(h, {b.ci64(0), b.cf64(0)});
    b.set_block(h);
    Value i = b.param(h, 0), acc = b.param(h, 1);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    Value a = b.load(Type::F64, in, 8 * 7, kInTag);  // 2.5
    Value s = b.sqrt(b.mul(a, a));
    Value k = b.band(b.f64_to_i64(s), b.ci64(7));
    Value e = b.load_idx(Type::F64, in, k, 3, kInTag);
    // Constants made in the loop (and nowhere before it) move with the
    // ops that read them.
    Value v = b.add(b.mul(e, b.mul(s, b.cf64(-1.75))), b.i64_to_f64(k));
    b.br(h, {b.add(i, b.ci64(1)), b.add(acc, v)});
    b.set_block(done);
    st(b, acc, 5);
    b.ret();
  };
  check_ms("licm: chain of loads and pure ops", chain);
  {
    const Function fn = optimized(chain);
    const std::vector<uint32_t> hot = {head, body_b};
    int left = 0;
    for (Op op :
         {Op::Mul, Op::Sqrt, Op::F64ToI64, Op::And, Op::I64ToF64, Op::ConstF64})
      left += count_op(fn, op, hot);
    // The loop keeps the indexed load e, e * (s * -1.75) (one Mul), the
    // Adds, the compare and the branches.
    const int loads = count_op(fn, Op::Load, hot);
    expect(left == 1 && loads == 1,
           "licm: chain left in the loop: " + std::to_string(left) +
               " ops and " + std::to_string(loads) + " loads");
  }
  // The same invariant loads on both arms of a branch in the loop (a
  // readonly one and one that nothing in the loop stores) end up as one
  // load each in the preheader.
  const auto arms = [&](Builder& b, bool) {
    Value in = b.arg(0), out = b.arg(1);
    Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
    b.store(b.cf64(0.25), out, 816, kOutFTag);
    const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                l = b.block(), r = b.block(), join = b.block({Type::F64}),
                done = b.block();
    b.br(h, {b.ci64(0), b.cf64(0)});
    b.set_block(h);
    Value i = b.param(h, 0), acc = b.param(h, 1);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    b.br_cond(b.cmp(Cond::Eq, b.band(i, b.ci64(1)), b.ci64(0)), l, {}, r, {});
    for (int arm = 0; arm < 2; ++arm) {
      b.set_block(arm ? r : l);
      Value x = b.load(Type::F64, in, 24, kInTag);
      Value y = b.load(Type::F64, out, 816, kOutFTag);
      b.br(join, {arm ? b.sub(x, y) : b.add(x, y)});
    }
    b.set_block(join);
    b.br(h, {b.add(i, b.ci64(1)), b.add(acc, b.param(join, 0))});
    b.set_block(done);
    st(b, acc, 5);
    b.ret();
  };
  check_ms("licm: loads from both arms", arms);
  {
    const Function fn = optimized(arms);
    const int nin = count_mem(fn, Op::Load, Type::F64, 24),
              nout = count_mem(fn, Op::Load, Type::F64, 816);
    expect(nin == 1 && nout <= 1,
           "licm: loads from both arms in the preheader: " +
               std::to_string(nin) + " and " + std::to_string(nout));
  }
  // Promotion with more words than the budget: 16 f64 words out[100 + j]
  // updated in the loop, the first 4 twice (once on each side of a join,
  // so that forwarding leaves both), and 2 i64 words. Each class keeps
  // its own budget for its most accessed words.
  constexpr int kWords = 16, kHot = 4;
  const auto many = [&](Builder& b, bool) {
    Value in = b.arg(0), out = b.arg(1);
    Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
    const Block h = b.block({Type::I64}), body = b.block(), l = b.block(),
                r = b.block(), join = b.block(), done = b.block();
    head = h.id;
    body_b = body.id;
    arm_b = l.id;
    join_b = join.id;
    b.br(h, {b.ci64(0)});
    b.set_block(h);
    Value i = b.param(h, 0);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    Value e = b.load_idx(Type::F64, in, i, 3, kInTag);
    // Cold words first: discovery order alone would take them.
    for (int j = kWords; j-- > 0;) {
      Value w = b.load(Type::F64, out, 800 + 8 * j, kOutFTag);
      b.store(b.add(w, e), out, 800 + 8 * j, kOutFTag);
    }
    for (int j = 0; j < 2; ++j) {
      Value w = b.load(Type::I64, out, 1600 + 8 * j, kOutITag);
      b.store(b.add(w, i), out, 1600 + 8 * j, kOutITag);
    }
    b.br_cond(b.cmp(Cond::Eq, b.band(i, b.ci64(1)), b.ci64(0)), l, {}, r, {});
    b.set_block(l);
    b.br(join, {});
    b.set_block(r);
    b.br(join, {});
    b.set_block(join);
    for (int j = 0; j < kHot; ++j) {
      Value w = b.load(Type::F64, out, 800 + 8 * j, kOutFTag);
      b.store(b.mul(w, b.cf64(0.5)), out, 800 + 8 * j, kOutFTag);
    }
    b.br(h, {b.add(i, b.ci64(1))});
    b.set_block(done);
    b.ret();
  };
  check_ms("licm: promotion past the budget", many);
  for (int budget : {-1, 0, 2, 100}) {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      many(b, false);
    }
    OptOptions oo;
    oo.promote_budget[1] = budget;
    optimize(fn, oo);
    std::string err;
    expect(verify(fn, &err), "licm: budget verifies: " + err);
    const std::vector<uint32_t> loop = {head, body_b, arm_b, join_b};
    int promoted = 0, hot_promoted = 0;
    for (int j = 0; j < kWords; ++j) {
      const bool in_mem =
          count_mem(fn, Op::Load, Type::F64, 800 + 8 * j, loop) +
              count_mem(fn, Op::Store, Type::F64, 800 + 8 * j, loop) >
          0;
      promoted += !in_mem;
      hot_promoted += !in_mem && j < kHot;
    }
    const int want = budget < 0 ? 12 : std::min(budget, kWords);
    int ints = 0;
    for (int j = 0; j < 2; ++j)
      ints += count_mem(fn, Op::Load, Type::I64, 1600 + 8 * j, loop);
    expect(
        promoted == want && hot_promoted == std::min(want, kHot) && ints == 0,
        "licm: budget " + std::to_string(budget) + ": " +
            std::to_string(promoted) + " f64 words promoted (" +
            std::to_string(hot_promoted) + " hot), " + std::to_string(ints) +
            " i64 loads left");
  }
  // WebAssembly's default budget (64) promotes all 16 words: the module
  // is the one with a budget of 1000, not the one with optimize()'s 12.
  {
    Function fn;
    {
      Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      many(b, false);
    }
    std::vector<uint8_t> mods[3];
    for (int k = 0; k < 3; ++k) {
      WasmOptions wo;
      if (k) wo.passes.promote_budget[1] = k == 1 ? 12 : 1000;
      WasmModule m;
      std::string err;
      expect(compile_wasm({{&fn, "f"}}, wo, m, &err), "wasm: " + err);
      mods[k] = m.bytes;
    }
    expect(mods[0] == mods[2] && mods[0] != mods[1],
           "licm: WebAssembly promotes past 12 words");
  }
}

// Opt::loop_licm synthesizes a preheader lazily only when hoisting or scalar
// promotion emits code into it:
//   - 1 outside BrCond edge (split_edge): hoists Vsplat/load & promotes out[0]
//   - 2 distinct outside entry edges: shared preheader with matching params
//   - BrCond whose both arms target the header with distinct args
//   - BrCond-guarded loop with nothing invariant/promotable: 0 blocks added
//   - Nested loop with BrCond-guarded inner header
void test_licm_lazy_preheader() {
  const MemTag kRo{kIn, true, true}, kRw{kOutF, false, true};
  const int W = 2;
  Target native_target = Target::host();
  if (native_target.lanes != W && native_target.isa == Isa::X64)
    native_target = Target::x64_sse41(native_target.abi);
  const auto check_run = [native_target](
                             const std::string& name, const Function& fn,
                             const std::vector<double>& in_v, int64_t n,
                             int64_t flag, double want_ret, double want_out0) {
    {
      WasmModule wm;
      std::string werr;
      expect(compile_wasm({{&fn, "f"}}, WasmOptions(), wm, &werr),
             name + ": compile_wasm: " + werr);
    }
    if (!install_supported() || native_target.lanes != W ||
        !host_can_run(native_target))
      return;
    for (int opt_pass = 0; opt_pass < 2; ++opt_pass) {
      Function cur = fn;
      if (opt_pass) optimize(cur);
      Code code;
      std::string err;
      if (!compile(cur, native_target, code, &err)) {
        expect(false, name + ": compile: " + err);
        return;
      }
      ExecMem m;
      if (!install(code, m, &err)) {
        expect(false, name + ": install: " + err);
        return;
      }
      std::vector<double> out(4, 1.5);
      using F = double (*)(int64_t, int64_t, const void*, void*);
      const double got = entry_as<F>(m)(n, flag, in_v.data(), out.data());
      ++g_runs;
      expect(got == want_ret && out[0] == want_out0,
             name + (opt_pass ? " (pre-opt)" : "") + ": got=" +
                 std::to_string(got) + " out[0]=" + std::to_string(out[0]) +
                 " want=(" + std::to_string(want_ret) + ", " +
                 std::to_string(want_out0) + ")");
    }
  };

  // Case 1: single outside BrCond edge (also hosts Vsplat + readonly load +
  // promoted RMW word out[0]).
  {
    Function fn;
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
    uint32_t h_id = 0;
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0), flag = b.arg(1), inp = b.arg(2), outp = b.arg(3);
      const Block h = b.block({Type::I64, Type::F64}),
                  done = b.block({Type::F64});
      h_id = h.id;
      b.br_cond(b.cmp(Cond::Gt, n, b.ci64(0)), h, {b.ci64(0), b.cf64(0.0)},
                done, {b.cf64(0.0)});
      b.set_block(h);
      Value i = b.param(h, 0);
      Value s = b.load(Type::F64, inp, 0, kRo);
      Value sv = b.splat(s);
      Value old = b.load(Type::F64, outp, 0, kRw);
      Value upd = b.add(old, b.extract(sv, 0));
      b.store(upd, outp, 0, kRw);
      Value next_i = b.add(i, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, next_i, n), h, {next_i, upd}, done, {upd});
      b.set_block(done);
      b.ret(b.param(done, 0));
      (void)flag;
    }
    const size_t nb_before = fn.blocks.size();
    Function opt = fn;
    optimize(opt);
    std::string err;
    expect(verify(opt, &err), "licm lazy (1 BrCond): verify: " + err);
    // 1 synthesized preheader (entry->h) + 1 split exit edge (h->done).
    expect(opt.blocks.size() == nb_before + 2,
           "licm lazy (1 BrCond): expected preheader + split exit");
    expect(count_op(opt, Op::Vsplat, {h_id}) == 0,
           "licm lazy (1 BrCond): Vsplat hoisted out of loop");
    expect(count_op(opt, Op::Load, {h_id}) == 0 &&
               count_op(opt, Op::Store, {h_id}) == 0,
           "licm lazy (1 BrCond): load/store promoted out of header");
    const std::string d = dump(opt);
    expect(d.find("Vsplat") != std::string::npos, "licm lazy (1 BrCond) dump");
    check_run("licm lazy (1 BrCond, n=4)", fn, {2.5, 0.0}, 4, 0, 1.5 + 10.0,
              1.5 + 10.0);
    check_run("licm lazy (1 BrCond, n=0)", fn, {2.5, 0.0}, 0, 0, 0.0, 1.5);
  }

  // Case 2: two distinct outside entry edges to h with different params.
  {
    Function fn;
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
    uint32_t h_id = 0;
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0), flag = b.arg(1), inp = b.arg(2), outp = b.arg(3);
      const Block e1 = b.block(), e2 = b.block(),
                  h = b.block({Type::I64, Type::F64}), done = b.block();
      h_id = h.id;
      b.br_cond(b.cmp(Cond::Ne, flag, b.ci64(0)), e1, {}, e2, {});
      b.set_block(e1);
      b.br(h, {b.ci64(0), b.cf64(1.0)});
      b.set_block(e2);
      b.br(h, {b.ci64(1), b.cf64(2.0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      Value s = b.load(Type::F64, inp, 0, kRo);
      Value sv = b.splat(s);
      Value old = b.load(Type::F64, outp, 0, kRw);
      Value upd = b.add(old, b.add(acc, b.extract(sv, 0)));
      b.store(upd, outp, 0, kRw);
      Value next_i = b.add(i, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, next_i, n), h, {next_i, acc}, done, {});
      b.set_block(done);
      b.ret(b.load(Type::F64, outp, 0, kRw));
    }
    const size_t nb_before = fn.blocks.size();
    Function opt = fn;
    optimize(opt);
    std::string err;
    expect(verify(opt, &err), "licm lazy (2 entries): verify: " + err);
    expect(opt.blocks.size() == nb_before + 1,
           "licm lazy (2 entries): expected 1 shared preheader");
    expect(count_op(opt, Op::Vsplat, {h_id}) == 0 &&
               count_op(opt, Op::Load, {h_id}) == 0 &&
               count_op(opt, Op::Store, {h_id}) == 0,
           "licm lazy (2 entries): Vsplat & RMW moved out of header");
    check_run("licm lazy (2 entries, flag=1)", fn, {3.0, 0.0}, 3, 1,
              1.5 + 3.0 * (1.0 + 3.0), 1.5 + 3.0 * (1.0 + 3.0));
    check_run("licm lazy (2 entries, flag=0)", fn, {3.0, 0.0}, 3, 0,
              1.5 + 2.0 * (2.0 + 3.0), 1.5 + 2.0 * (2.0 + 3.0));
  }

  // Case 3: BrCond whose BOTH arms target header h with distinct args.
  {
    Function fn;
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
    uint32_t h_id = 0;
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0), flag = b.arg(1), inp = b.arg(2), outp = b.arg(3);
      const Block h = b.block({Type::I64, Type::F64}), done = b.block();
      h_id = h.id;
      b.br_cond(b.cmp(Cond::Ne, flag, b.ci64(0)), h, {b.ci64(0), b.cf64(1.0)},
                h, {b.ci64(1), b.cf64(4.0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      Value s = b.load(Type::F64, inp, 0, kRo);
      Value sv = b.splat(s);
      Value old = b.load(Type::F64, outp, 0, kRw);
      Value upd = b.add(old, b.add(acc, b.extract(sv, 0)));
      b.store(upd, outp, 0, kRw);
      Value next_i = b.add(i, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, next_i, n), h, {next_i, acc}, done, {});
      b.set_block(done);
      b.ret(b.load(Type::F64, outp, 0, kRw));
    }
    const size_t nb_before = fn.blocks.size();
    Function opt = fn;
    optimize(opt);
    std::string err;
    expect(verify(opt, &err), "licm lazy (both arms): verify: " + err);
    expect(opt.blocks.size() == nb_before + 1,
           "licm lazy (both arms): expected 1 shared preheader");
    expect(count_op(opt, Op::Vsplat, {h_id}) == 0 &&
               count_op(opt, Op::Load, {h_id}) == 0 &&
               count_op(opt, Op::Store, {h_id}) == 0,
           "licm lazy (both arms): Vsplat & RMW moved out of header");
    check_run("licm lazy (both arms, flag=1)", fn, {2.0, 0.0}, 3, 1,
              1.5 + 3.0 * (1.0 + 2.0), 1.5 + 3.0 * (1.0 + 2.0));
    check_run("licm lazy (both arms, flag=0)", fn, {2.0, 0.0}, 3, 0,
              1.5 + 2.0 * (4.0 + 2.0), 1.5 + 2.0 * (4.0 + 2.0));
  }

  // Case 4: nothing to hoist or promote -> 0 preheader blocks created.
  {
    Function fn;
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0);
      const Block h = b.block({Type::I64, Type::I64}), done = b.block();
      b.br_cond(b.cmp(Cond::Gt, n, b.ci64(0)), h, {b.ci64(0), b.ci64(0)}, done,
                {});
      b.set_block(h);
      Value i = b.param(h, 0), s = b.param(h, 1);
      Value i2 = b.add(i, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, i2, n), h, {i2, b.add(s, i2)}, done, {});
      b.set_block(done);
      b.ret(b.i64_to_f64(n));
    }
    const size_t nb_before = fn.blocks.size();
    Function opt = fn;
    optimize(opt);
    std::string err;
    expect(verify(opt, &err), "licm lazy (no move): verify: " + err);
    expect(opt.blocks.size() == nb_before,
           "licm lazy (no move): expected 0 new blocks, got " +
               std::to_string(opt.blocks.size() - nb_before));
  }

  // Case 5: nested loop whose inner header is entered via BrCond.
  {
    Function fn;
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64, Type::I64}};
    uint32_t inner_id = 0;
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0), flag = b.arg(1), inp = b.arg(2), outp = b.arg(3);
      const Block outer = b.block({Type::I64}), inner = b.block({Type::I64}),
                  latch = b.block(), done = b.block();
      inner_id = inner.id;
      b.br(outer, {b.ci64(0)});
      b.set_block(outer);
      Value i = b.param(outer, 0);
      b.br_cond(b.cmp(Cond::Gt, n, b.ci64(0)), inner, {b.ci64(0)}, latch, {});
      b.set_block(inner);
      Value j = b.param(inner, 0);
      Value s = b.load(Type::F64, inp, 0, kRo);
      Value sv = b.splat(s);
      Value old = b.load(Type::F64, outp, 0, kRw);
      Value upd = b.add(old, b.extract(sv, 0));
      b.store(upd, outp, 0, kRw);
      Value j2 = b.add(j, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, j2, n), inner, {j2}, latch, {});
      b.set_block(latch);
      Value i2 = b.add(i, b.ci64(1));
      b.br_cond(b.cmp(Cond::Lt, i2, flag), outer, {i2}, done, {});
      b.set_block(done);
      b.ret(b.load(Type::F64, outp, 0, kRw));
    }
    Function opt = fn;
    optimize(opt);
    std::string err;
    expect(verify(opt, &err), "licm lazy (nested): verify: " + err);
    expect(count_op(opt, Op::Vsplat, {inner_id}) == 0 &&
               count_op(opt, Op::Load, {inner_id}) == 0 &&
               count_op(opt, Op::Store, {inner_id}) == 0,
           "licm lazy (nested): inner Vsplat & RMW moved out");
    check_run("licm lazy (nested 3x2)", fn, {2.0, 0.0}, 2, 3, 1.5 + 12.0,
              1.5 + 12.0);
  }
}

// OptOptions' fields from before promote_budget keep their positions, so
// that positional initializers written for them mean the same.
static_assert(offsetof(OptOptions, hoist) < offsetof(OptOptions, promote) &&
                  offsetof(OptOptions, promote) < offsetof(OptOptions, exits) &&
                  offsetof(OptOptions, exits) <
                      offsetof(OptOptions, promote_budget),
              "OptOptions: new fields go after exits");
void test_opt_options_order() {
  const OptOptions o{true, true, false};
  expect(o.hoist && o.promote && !o.exits && o.promote_budget[0] == -1 &&
             o.promote_budget[1] == -1,
         "OptOptions{true, true, false} turns off exits only");
  const OptOptions o2{false, false, true, {3, 4}};
  expect(!o2.hoist && !o2.promote && o2.exits && o2.promote_budget[0] == 3 &&
             o2.promote_budget[1] == 4,
         "OptOptions: promote_budget comes after exits");
}

// A movable access may run wherever its operands were defined before
// LICM, not wherever LICM later moves them. f(n, p) runs a top-tested loop
// n times whose body computes q = p - 8 and reads [q] (movable). Hoisting
// the pure q must not carry the access into the preheader: with n = 0 and
// p = nullptr, the preheader would read address -8.
//   kind 0: a readonly load of [q] (loop-invariant load motion);
//   kind 1: a load and a store of [q], and (double)q, which always moves
//           and takes q with it (scalar promotion's preheader load).
void test_licm_address_in_loop() {
  const MemTag kRo{kIn, true, true}, kRw{kOutF, false, true};
  for (int kind = 0; kind < 2; ++kind) {
    const std::string what =
        std::string("licm: address computed in the loop (") +
        (kind ? "promotion" : "load") + ")";
    const Sig sig{Type::F64, {Type::I64, Type::I64}};
    Function fn;
    uint32_t pre = 0;
    {
      Builder b(fn, Target::host().lanes, sig);
      Value n = b.arg(0), p = b.arg(1);
      const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                  done = b.block();
      pre = b.current().id;
      b.br(h, {b.ci64(0), b.cf64(0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      Value q = b.sub(p, b.ci64(8));
      Value v;
      // i64_to_f64(q) moves to the preheader and takes q with it.
      if (kind == 0) {
        v = b.add(b.load(Type::F64, q, 0, kRo), b.i64_to_f64(q));
      } else {
        Value w = b.load(Type::F64, q, 0, kRw);
        b.store(b.add(w, b.cf64(1)), q, 0, kRw);
        v = b.i64_to_f64(q);
      }
      b.br(h, {b.add(i, b.ci64(1)), b.add(acc, v)});
      b.set_block(done);
      b.ret(acc);
    }
    // optimize() must leave IR whose tags still hold, so that a second
    // optimize() (or compile(), which optimizes again) cannot move the
    // load ahead of the loop either.
    Function once = fn;
    optimize(once);
    for (int round = 1; round <= 2; ++round) {
      Function o = once;
      if (round == 2) optimize(o);
      std::string err;
      expect(verify(o, &err), what + ": verifies: " + err);
      const int pre_mem = count_op(o, Op::Load, {pre});
      expect(pre_mem == 0, what + ": " + std::to_string(pre_mem) +
                               " loads in the preheader after " +
                               std::to_string(round) + " optimize()");
    }
    if (!install_supported() || !host_can_run(Target::host())) continue;
    // The raw IR, and the IR that optimize() returned, through compile().
    for (int pass = 0; pass < 2; ++pass) {
      const std::string how = what + (pass ? " after optimize()" : "");
      Code code;
      std::string err;
      if (!compile(pass ? once : fn, Target::host(), code, &err)) {
        expect(false, how + ": compile: " + err);
        continue;
      }
      ExecMem m;
      if (!install(code, m, &err)) {
        expect(false, how + ": install: " + err);
        continue;
      }
      using F = double (*)(int64_t, const void*);
      const F f = entry_as<F>(m);
      double buf[2] = {2.5, -1};
      const double r = f(3, &buf[1]);
      const double qd = (double)(int64_t)(intptr_t)&buf[0];
      double want = 0;
      for (int k = 0; k < 3; ++k) want += kind ? qd : 2.5 + qd;
      expect(r == want && buf[0] == (kind ? 5.5 : 2.5),
             how + ": n = 3 gives " + std::to_string(r) +
                 " and [q] = " + std::to_string(buf[0]));
#ifndef _WIN32
      // In a child, so that a fault shows as a failure.
      const pid_t pid = fork();
      if (pid == 0) _exit(f(0, nullptr) == 0 ? 0 : 1);
      int status = 0;
      waitpid(pid, &status, 0);
      expect(
          WIFEXITED(status) && WEXITSTATUS(status) == 0,
          how + ": n = 0, p = nullptr (status " + std::to_string(status) + ")");
#else
      expect(f(0, nullptr) == 0, how + ": n = 0, p = nullptr");
#endif
      release(m);
    }
  }
}

// Pointer arguments and results (Sig::ptr_args and ptr_ret, as sig_of
// marks them): 64-bit targets pass them as i64, WebAssembly as i32, in the
// entry's own signature and in calls.
void test_pointer_sigs() {
  const Sig s = sig_of(&h_ptr_step);
  expect(s.ret == Type::I64 && s.ptr_ret && s.args.size() == 2 &&
             s.args[0] == Type::I64 && s.args[1] == Type::F64 &&
             s.ptr_args == 1,
         "sig_of marks pointer arguments and results");
  {
    void (*copy)(double*, const double*, int64_t, uint32_t) = nullptr;
    const Sig c = sig_of(copy);
    expect(c.ret == Type::Void && !c.ptr_ret && c.ptr_args == 3 &&
               c.args == std::vector<Type>{Type::I64, Type::I64, Type::I64,
                                           Type::I32},
           "sig_of of a void function");
  }
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I32}, 1, false});
    b.ret();
    std::string e;
    expect(!verify(fn, &e), "verify rejects a pointer mark on an i32");
  }
  wasm_extras().push_back({(const void*)&h_ptr_step, "h_ptr_step", s});
  InterpOptions io = helper_thunks();
  io.thunks.push_back({(const void*)&h_ptr_step, thunk_for<&h_ptr_step>});
  const void* ms_fn = (const void*)&h_ptr_step;
#if defined(VLT_MS_ABI)
  ms_fn = (const void*)&h_ptr_step_ms;
  io.thunks.push_back({ms_fn, thunk_for<&h_ptr_step>});
#endif
  Sig entry{Type::F64, {Type::I64, Type::I64}};
  entry.ptr_args = 3;
  ++g_cases;
  const int bad = differential(
      [&](Builder& b, bool ms) {
        Value p = b.add(b.arg(1), b.ci64(8));
        for (int k = 0; k < 5; ++k)
          p = b.call(ms ? ms_fn : (const void*)&h_ptr_step, s,
                     {p, ld(b, Type::F64, k + 2)});
        b.store(b.load(Type::F64, b.arg(0), 16), p, 0);
        b.ret(b.load(Type::F64, b.arg(1), 8));
      },
      entry, 2, make_buffers(), io, "pointer arguments and results", &g_runs,
      &g_targets);
  if (bad) ++g_fail;
  // A TrapIf in a function whose result is a pointer returns its code as
  // that result (an i32 in WebAssembly). The trap always fires here, so
  // that every target returns the same value.
  Sig pret{Type::I64, {Type::I64, Type::I64}};
  pret.ptr_args = 3;
  pret.ptr_ret = true;
  ++g_cases;
  if (differential(
          [&](Builder& b, bool) {
            b.trap_if(b.cmp(Cond::Ne, b.arg(0), b.ci64(0)), 7);
            b.ret(b.add(b.arg(1), b.ci64(8)));
          },
          pret, 2, make_buffers(), io, "TrapIf with a pointer result", &g_runs,
          &g_targets))
    ++g_fail;
}

void test_narrow_memory() {
  // Displacement and indexed addressing (scales 0..3, positive/negative/far)
  // for all 4 narrow memory ops.
  check("narrow mem addressing", [](Builder& b) {
    Value in = b.arg(0), out = b.arg(1);
    Value mid = b.add(in, b.ci64(8 * 64 + 64));
    Value far = b.add(in, b.ci64(-1000000));
    int o = 0;
    for (int32_t d : {0, 1, 2, 3, 7, -1, -2, -8, 15, 255, -256}) {
      st(b, b.load8z(mid, d), o++);
      st(b, b.load16z(mid, d), o++);
    }
    st(b, b.load8z(far, 1000000 + 8 * 64 + 3), o++);
    st(b, b.load16z(far, 1000000 + 8 * 64 + 5), o++);
    // Runtime/constant indexed loads across scales 0..3, positive and negative.
    Value zero = b.band(ld(b, Type::I64, 0), b.ci64(0));
    for (int s = 0; s < 4; ++s) {
      for (int64_t idx : {0, 1, 3, -2}) {
        Value ci = b.ci64(idx * (8 >> s));
        Value ri = b.add(ci, zero);
        st(b, b.load8z_idx(mid, ci, s), o++);
        st(b, b.load8z_idx(mid, ri, s), o++);
        st(b, b.load16z_idx(mid, ci, s), o++);
        st(b, b.load16z_idx(mid, ri, s), o++);
      }
    }
    // High-displacement / unaligned stores into out's integer half.
    Value ob = b.add(out, b.ci64(8 * 200));
    Value ofar = b.add(ob, b.ci64(-1000000));
    b.store8(b.ci32(0x123456AB), ob, 0);
    b.store8(b.ci32(-1), ofar, 1000000 + 1);
    b.store16(b.ci32(0x7654CDEF), ob, 4);
    b.store16(b.ci32(0xFFFF8001), ofar, 1000000 + 6);
    for (int s = 0; s < 4; ++s) {
      Value i = b.add(b.ci64(16 >> s), zero);
      b.store8_idx(b.ci32(0xAA + s), ob, i, s);
      b.store16_idx(b.ci32(0xBEE0 + s), b.add(ob, b.ci64(32)), i, s);
    }
    b.ret();
  });

  // Zero-extension edge values: 0x00, 0x7f, 0x80, 0xff and
  // 0x0000, 0x7fff, 0x8000, 0xffff, both clean and with nonzero upper bits.
  check("narrow mem zero-extension edges", [](Builder& b) {
    Value p = b.alloca_(32, 16);
    int o = 0;
    const int32_t bvals[] = {0x00,
                             0x7f,
                             0x80,
                             0xff,
                             0x12345600,
                             (int32_t)0xdeadbe7f,
                             (int32_t)0xffffff80,
                             (int32_t)0xabcdefff,
                             -1,
                             -128};
    for (int i = 0; i < (int)(sizeof(bvals) / sizeof(bvals[0])); ++i) {
      Value v = b.bor(b.ci32(bvals[i]),
                      b.narrow(b.band(ld(b, Type::I64, 0), b.ci64(0))));
      b.store8(v, p, i);
      st(b, b.load8z(p, i), o++);
      st(b, b.load8z_idx(p, b.ci64(i), 0), o++);
      // Verify upper bits of i32 result are 0 under sext, zext, and cmp.
      Value x = b.load8z(p, i);
      st(b, b.sext(x), o++);
      st(b, b.cmp(Cond::Lt, x, b.ci32(0)), o++);
    }
    const int32_t hvals[] = {0x0000,
                             0x7fff,
                             0x8000,
                             0xffff,
                             0x12340000,
                             (int32_t)0xdead7fff,
                             (int32_t)0xffff8000,
                             (int32_t)0xabcdefff,
                             -1,
                             -32768};
    Value ph = b.alloca_(32, 16);
    for (int i = 0; i < (int)(sizeof(hvals) / sizeof(hvals[0])); ++i) {
      Value v = b.bor(b.ci32(hvals[i]),
                      b.narrow(b.band(ld(b, Type::I64, 0), b.ci64(0))));
      b.store16(v, ph, 2 * i);
      st(b, b.load16z(ph, 2 * i), o++);
      st(b, b.load16z_idx(ph, b.ci64(i), 1), o++);
      Value x = b.load16z(ph, 2 * i);
      st(b, b.sext(x), o++);
      st(b, b.cmp(Cond::Lt, x, b.ci32(0)), o++);
    }
    b.ret();
  });

  // Adjacent-byte and adjacent-halfword store non-clobbering: storing at
  // index i leaves every neighboring byte/halfword untouched.
  check("narrow mem adjacent byte non-clobbering", [](Builder& b) {
    Value p = b.alloca_(16, 16);
    Value zero = b.band(ld(b, Type::I64, 0), b.ci64(0));
    int o = 0;
    for (int target = 0; target < 16; ++target) {
      for (int j = 0; j < 16; ++j) b.store8(b.ci32(0x40 + j), p, j);
      Value idx = b.add(b.ci64(target), zero);
      Value val = b.bor(b.ci32(0xF000 | (0xA0 + target)), b.narrow(zero));
      if (target & 1)
        b.store8_idx(val, p, idx, 0);
      else
        b.store8(val, p, target);
      // Pack all 16 bytes into two i64 words to check every single neighbor.
      st(b, b.load(Type::I64, p, 0), o++);
      st(b, b.load(Type::I64, p, 8), o++);
    }
    b.ret();
  });
  check("narrow mem adjacent halfword non-clobbering", [](Builder& b) {
    Value p = b.alloca_(16, 16);
    Value zero = b.band(ld(b, Type::I64, 0), b.ci64(0));
    int o = 0;
    for (int target = 0; target < 8; ++target) {
      for (int j = 0; j < 8; ++j)
        b.store16(b.ci32(0x1100 + j * 0x11), p, 2 * j);
      Value idx = b.add(b.ci64(target), zero);
      Value val = b.bor(b.ci32((int32_t)(0xBEEF0000u | (0x8000u + target))),
                        b.narrow(zero));
      if (target & 1)
        b.store16_idx(val, p, idx, 1);
      else
        b.store16(val, p, 2 * target);
      st(b, b.load(Type::I64, p, 0), o++);
      st(b, b.load(Type::I64, p, 8), o++);
    }
    b.ret();
  });

  // Store8/Store16 with register pressure (spilled base, index, value).
  check("narrow mem under register pressure", [](Builder& b) {
    Value p = b.alloca_(64, 16);
    Value idx = b.band(ld(b, Type::I64, 0), b.ci64(7));
    Value v8 = b.bor(ld(b, Type::I32, 1), b.ci32(0x12345600));
    Value v16 = b.bor(ld(b, Type::I32, 2), b.ci32(0x12340000));
    for (int i = 0; i < 32; ++i) b.store8(b.ci32(i + 0x50), p, i);
    gp_burst(b, 40, 0);
    b.store8_idx(v8, p, idx, 0);
    b.store16_idx(v16, b.add(p, b.ci64(16)), idx, 1);
    st(b, b.load8z_idx(p, idx, 0), 1);
    st(b, b.load16z_idx(b.add(p, b.ci64(16)), idx, 1), 2);
    st(b, b.load(Type::I64, p, 0), 3);
    st(b, b.load(Type::I64, p, 16), 4);
    b.ret();
  });

  // Optimizer: no unmasked Store8/Store16 -> Load8Z/Load16Z forwarding;
  // Load8Z/Load16Z reuse; byte-granular aliasing & DSE; no width collision in
  // GVN; no invalid promotion across aliasing narrow store; LICM hoist of
  // invariant narrow load; DCE keeps narrow stores.
  {
    const auto fwd_mask = [](Builder& b, bool) {
      Value out = b.arg(1);
      Value ob = b.add(out, b.ci64(8 * 128));
      Value x = b.bor(ld(b, Type::I32, 0), b.ci32(0x123456FF));
      Value y = b.bor(ld(b, Type::I32, 1), b.ci32(0x5678FFFF));
      b.store8(x, ob, 0, kOutITag);
      Value a1 = b.load8z(ob, 0, kOutITag);
      Value a2 = b.load8z(ob, 0, kOutITag);
      b.store16(y, ob, 4, kOutITag);
      Value b1 = b.load16z(ob, 4, kOutITag);
      Value b2 = b.load16z(ob, 4, kOutITag);
      st(b, a1, 0);
      st(b, a2, 1);
      st(b, b1, 2);
      st(b, b2, 3);
      b.ret();
    };
    check_ms("narrow mem opt: no unmasked forwarding & load reuse", fwd_mask);
    const Function fn = optimized(fwd_mask);
    expect(count_mem(fn, Op::Load8Z, Type::I32, 8 * 128) == 1 &&
               count_mem(fn, Op::Load16Z, Type::I32, 8 * 128 + 4) == 1,
           "narrow mem opt: unmasked store not forwarded, second load reused");
  }
  {
    const auto alias_dse = [](int kind) {
      return [kind](Builder& b, bool) {
        Value in = b.arg(0), out = b.arg(1);
        Value ob = b.add(out, b.ci64(8 * 128));
        Value x = b.load8z(in, 8 * 64, kInTag);
        Value y = b.load8z(in, 8 * 64 + 1, kInTag);
        b.store8(x, ob, 0, kOutITag);
        if (kind == 1) {
          // Disjoint byte 1: must NOT prevent DSE of byte 0.
          st(b, b.load8z(ob, 1, kOutITag), 10);
        } else if (kind == 2) {
          // Overlapping halfword [0, 2): MUST prevent DSE of byte 0.
          st(b, b.load16z(ob, 0, kOutITag), 10);
        } else if (kind == 3) {
          // Overlapping i32 [0, 4): MUST prevent DSE of byte 0.
          st(b, b.load(Type::I32, ob, 0, kOutITag), 10);
        }
        b.store8(y, ob, 0, kOutITag);
        b.ret();
      };
    };
    const int want_st[] = {1, 1, 2, 2};
    for (int k = 0; k < 4; ++k) {
      check_ms("narrow mem opt: dse kind " + std::to_string(k), alias_dse(k));
      const Function fn = optimized(alias_dse(k));
      const int n = count_mem(fn, Op::Store8, Type::I32, 8 * 128);
      expect(n == want_st[k], "narrow mem opt: dse kind " + std::to_string(k) +
                                  " stores=" + std::to_string(n));
    }
  }
  {
    const auto gvn_ro = [](Builder& b, bool) {
      Value in = b.arg(0), out = b.arg(1);
      Value x8a = b.load8z(in, 8 * 64, kInTag);
      Value x16 = b.load16z(in, 8 * 64, kInTag);
      Value x32 = b.load(Type::I32, in, 8 * 64, kInTag);
      b.store8(x8a, out, 8 * 128, kOutITag);
      Value x8b = b.load8z(in, 8 * 64, kInTag);
      st(b, b.add(b.add(x8a, x8b), b.add(x16, x32)), 0);
      b.ret();
    };
    check_ms("narrow mem opt: readonly gvn distinct widths", gvn_ro);
    const Function fn = optimized(gvn_ro);
    expect(count_mem(fn, Op::Load8Z, Type::I32, 8 * 64) == 1 &&
               count_mem(fn, Op::Load16Z, Type::I32, 8 * 64) == 1 &&
               count_mem(fn, Op::Load, Type::I32, 8 * 64) == 1,
           "narrow mem opt: readonly gvn keeps distinct widths, merges same");
  }
  {
    // A narrow store aliasing a word in a loop blocks promotion; an invariant
    // movable narrow load is hoisted.
    uint32_t head = 0, body_b = 0;
    const auto loop_narrow = [&](Builder& b, bool) {
      Value in = b.arg(0), out = b.arg(1);
      Value ob = b.add(out, b.ci64(8 * 140));
      Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
      b.store(b.ci32(0), ob, 0, kOutITag);
      const Block h = b.block({Type::I64, Type::I32}), body = b.block(),
                  done = b.block();
      head = h.id;
      body_b = body.id;
      b.br(h, {b.ci64(0), b.ci32(0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      Value inv = b.load8z(in, 8 * 64, kInTag);
      Value w = b.load(Type::I32, ob, 0, kOutITag);
      b.store(b.add(w, inv), ob, 0, kOutITag);
      b.store8(b.add(w, b.ci32(1)), ob, 1, kOutITag);  // aliases ob[0..4)
      b.br(h, {b.add(i, b.ci64(1)), b.add(acc, b.load8z(ob, 1, kOutITag))});
      b.set_block(done);
      st(b, acc, 0);
      st(b, b.load(Type::I32, ob, 0, kOutITag), 1);
      b.ret();
    };
    check_ms("narrow mem opt: loop licm & alias blocks promotion", loop_narrow);
    const Function fn = optimized(loop_narrow);
    expect(
        count_mem(fn, Op::Load8Z, Type::I32, 8 * 64, {head, body_b}) == 0 &&
            count_mem(fn, Op::Load, Type::I32, 8 * 140, {head, body_b}) == 1 &&
            count_mem(fn, Op::Store, Type::I32, 8 * 140, {head, body_b}) == 1,
        "narrow mem opt: licm hoists load8z, store8 blocks i32 promotion");
  }
  {
    // Narrow loop RMW with upper bits set stays exact (not promoted unmasked).
    check_ms("narrow mem opt: store8/load8z loop with upper bits",
             [](Builder& b, bool) {
               Value out = b.arg(1);
               Value ob = b.add(out, b.ci64(8 * 150));
               Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
               b.store8(b.ci32(0xFE), ob, 0, kOutITag);
               const Block h = b.block({Type::I64, Type::I32}),
                           body = b.block(), done = b.block();
               b.br(h, {b.ci64(0), b.ci32(0)});
               b.set_block(h);
               Value i = b.param(h, 0), acc = b.param(h, 1);
               b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
               b.set_block(body);
               Value cur = b.load8z(ob, 0, kOutITag);
               Value next = b.add(cur, b.ci32(0x105));
               b.store8(next, ob, 0, kOutITag);
               b.br(h, {b.add(i, b.ci64(1)), b.add(acc, cur)});
               b.set_block(done);
               st(b, acc, 0);
               st(b, b.load8z(ob, 0, kOutITag), 1);
               b.ret();
             });
  }

  // Verifier and dump checks for narrow memory ops.
  {
    Function fn;
    Builder b(fn, 2, Sig{Type::Void, {Type::I64, Type::I64}});
    Value a = b.load8z(b.arg(0), 1, kInTag);
    Value c = b.load16z_idx(b.arg(0), b.ci64(2), 1, kInTag);
    b.store8(a, b.arg(1), 8 * 128, kOutITag);
    b.store16_idx(c, b.arg(1), b.ci64(4), 1, kOutITag);
    b.ret();
    std::string err;
    expect(verify(fn, &err), "narrow mem verify: " + err);
    const std::string d = dump(fn);
    expect(d.find("Load8Z [v0 + 1] alias1 readonly movable") !=
                   std::string::npos &&
               d.find("Load16Z [v0 + ") != std::string::npos &&
               d.find("Store8 i32 ") != std::string::npos &&
               d.find("Store16 i32 ") != std::string::npos,
           "narrow mem dump:\n" + d);
    Function bad = fn;
    auto find_op = [](Function& f, Op op) -> Inst* {
      for (uint32_t id : f.blocks[0].insts)
        if (f.insts[id].op == op) return &f.insts[id];
      return nullptr;
    };
    find_op(bad, Op::Load8Z)->type = Type::I64;
    expect(!verify(bad, &err), "verify rejects Load8Z with i64 type");
    bad = fn;
    find_op(bad, Op::Store8)->aux2 |= kMemReadonly;
    expect(!verify(bad, &err), "verify rejects readonly Store8");
    bad = fn;
    find_op(bad, Op::Store16)->aux2 |= kMemReadonly;
    expect(!verify(bad, &err), "verify rejects readonly Store16");
    bad = fn;
    find_op(bad, Op::Store8)->type = Type::I64;
    expect(!verify(bad, &err), "verify rejects Store8 with i64 type");
    bad = fn;
    find_op(bad, Op::Load8Z)->aux = 1;  // scale without index
    expect(!verify(bad, &err), "verify rejects Load8Z scale without index");
    bad = fn;
    find_op(bad, Op::Load16Z)->aux = 4;  // scale > 3
    expect(!verify(bad, &err), "verify rejects Load16Z scale > 3");
  }
}

void test_vmovemask() {
  // All 2^W lane mask combinations for W = 2 (0..3), W = 4 (0..15), and
  // W = 8 (0..255, chunked into groups of 64).
  for (int W : {2, 4, 8}) {
    const int total = 1 << W;
    const int chunk = 64;
    for (int start = 0; start < total; start += chunk) {
      const int end = std::min(total, start + chunk);
      check(
          "vmovemask all W=" + std::to_string(W) + " [" +
              std::to_string(start) + "," + std::to_string(end) + ")",
          [W, start, end](Builder& b) {
            Value z = b.splat(b.cf64(0.0));
            Value pos = b.cf64(1.0), neg = b.cf64(-1.0);
            int o = 0;
            for (int mask = start; mask < end; ++mask) {
              Value v = z;
              for (int k = 0; k < W; ++k)
                v = b.insert(v, (mask >> k & 1) ? neg : pos, k);
              // Runtime add prevents constant folding of the vector compare.
              v = b.add(v, z);
              st(b, b.movemask(b.cmp(Cond::Lt, v, z)), o++);
            }
            b.ret();
          },
          Type::Void, W);
    }
    // Non-canonical bitcasted masks: only bit 63 (sign bit) selects the bit.
    check(
        "vmovemask sign bit only W=" + std::to_string(W),
        [W](Builder& b) {
          Value zero = b.band(ld(b, Type::I64, 0), b.ci64(0));
          Value only_msb = b.bor(b.ci64((int64_t)0x8000000000000000ull), zero);
          Value msb_plus_lo =
              b.bor(b.ci64((int64_t)0x8000000000000001ull), zero);
          Value no_msb = b.bor(b.ci64((int64_t)0x7FFFFFFFFFFFFFFFull), zero);
          Value low_one = b.bor(b.ci64(1), zero);
          Value base = b.splat(no_msb);
          int o = 0;
          for (int k = 0; k < W; ++k) {
            Value v = b.insert(base, k & 1 ? msb_plus_lo : only_msb, k);
            st(b, b.movemask(b.bitcast(v, Type::MV)), o++);
          }
          st(b, b.movemask(b.bitcast(b.splat(low_one), Type::MV)), o++);
          st(b, b.movemask(b.bitcast(b.splat(no_msb), Type::MV)), o++);
          st(b, b.movemask(b.bitcast(b.splat(only_msb), Type::MV)), o++);
          b.ret();
        },
        Type::Void, W);
  }
  // Optimizer (GVN + DCE), verifier, and dump checks.
  {
    const auto gvn_dce = [](Builder& b, bool) {
      Value m = b.cmp(Cond::Lt, ld(b, Type::F64V, 0), ld(b, Type::F64V, 1));
      Value a = b.movemask(m);
      Value c = b.movemask(m);
      (void)b.movemask(b.cmp(Cond::Eq, ld(b, Type::F64V, 2),
                             ld(b, Type::F64V, 3)));  // unused: DCE drops it
      st(b, b.add(a, c), 0);
      b.ret();
    };
    check_ms("vmovemask opt: gvn & dce", gvn_dce);
    const Function fn = optimized(gvn_dce);
    expect(count_op(fn, Op::Vmovemask, {0}) == 1,
           "vmovemask opt: GVN merges identical ops and DCE drops unused");
    const std::string d = dump(fn);
    expect(d.find("Vmovemask v") != std::string::npos, "vmovemask dump:\n" + d);
    Function bad = fn;
    uint32_t mid = kNone;
    for (uint32_t id : bad.blocks[0].insts)
      if (bad.insts[id].op == Op::Vmovemask) mid = id;
    std::string err;
    expect(mid != kNone && verify(bad, &err), "vmovemask verify: " + err);
    bad.insts[mid].type = Type::I64;
    expect(!verify(bad, &err), "verify rejects Vmovemask with i64 result");
    {
      Function bad2;
      Builder b2(bad2, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      Value iv = ld(b2, Type::I64V, 0);
      st(b2, b2.movemask(iv), 0);
      b2.ret();
      expect(!verify(bad2, &err), "verify rejects Vmovemask with i64v operand");
    }
  }
}

void test_addr_fold_clears_movable() {
  const MemTag kRo{1, /*readonly=*/true, /*movable=*/true};
  const int W = Target::host().lanes;
  for (int kind = 0; kind < 2; ++kind) {
    const std::string what =
        std::string("addr fold clears movable ") + (kind ? "indexed" : "const");
    const Sig sig{Type::F64, {Type::I64, Type::I64, Type::I64}};
    Function fn;
    uint32_t pre = 0;
    {
      Builder b(fn, W, sig);
      Value n = b.arg(0), p = b.arg(1), k = b.arg(2);
      const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                  done = b.block();
      pre = b.current().id;
      b.br(h, {b.ci64(0), b.cf64(0)});
      b.set_block(h);
      Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      Value q = kind == 0 ? b.add(p, b.ci64(8)) : b.add(p, b.shl(k, b.ci64(3)));
      Value v = b.add(b.load(Type::F64, q, 0, kRo), b.i64_to_f64(q));
      b.br(h, {b.add(i, b.ci64(1)), b.add(acc, v)});
      b.set_block(done);
      b.ret(acc);
    }
    Function once = fn;
    optimize(once);
    std::string err;
    expect(verify(once, &err), what + ": verifies: " + err);
    expect(count_op(once, Op::Load, {pre}) == 0,
           what + ": load must not hoist into preheader");
    bool any_movable = false;
    for (const BlockData& bd : once.blocks)
      for (uint32_t id : bd.insts)
        if (once.insts[id].op == Op::Load &&
            (once.insts[id].aux2 & kMemMovable))
          any_movable = true;
    expect(!any_movable, what + ": folded load must drop kMemMovable");
    // Run a second optimize() and verify it still does not hoist.
    Function twice = once;
    optimize(twice);
    expect(count_op(twice, Op::Load, {pre}) == 0,
           what + ": load must not hoist on second optimize()");
    if (install_supported() && host_can_run(Target::host())) {
      Code code;
      CompileOptions co;
      co.verify_each = true;
      expect(compile(fn, Target::host(), code, &err, co),
             what + ": compile: " + err);
      ExecMem m;
      if (install(code, m, &err)) {
        using F = double (*)(int64_t, int64_t, int64_t);
        const double got = entry_as<F>(m)(0, 0, 1);
        ++g_runs;
        expect(got == 0.0, what + ": expected 0.0 for zero-trip null ptr");
      } else {
        expect(false, what + ": install: " + err);
      }
    }
  }
}

void test_verify_each_compile() {
  const Target t = Target::x64_sse2(Target::host_abi());
  Function fn;
  {
    Builder b(fn, t.lanes, {Type::F64, {Type::F64, Type::F64, Type::F64}});
    Value x = b.arg(0), y = b.arg(1), z = b.arg(2);
    Value f = b.fma(x, y, z, FmaKind::MulAdd);
    b.ret(b.floor(f));
  }
  Code code;
  std::string err;
  CompileOptions co;
  co.optimize = true;
  co.verify_each = true;
  expect(compile(fn, t, code, &err, co),
         "verify_each compile (x64-sse2 legalize): " + err);
}

static double dummy_callee(double x) { return x + 1.0; }

void test_verify_allocation() {
  const Target t = Target::host();
  if (t.isa == Isa::Wasm) return;
  const RegInfo ri = reg_info(t);
  Function fn;
  uint32_t v_a = 0, v_b = 0, v_mul = 0, v_call = 0;
  {
    Builder b(fn, t.lanes, {Type::F64, {Type::F64, Type::F64}});
    Value x = b.arg(0), y = b.arg(1);
    Value m = b.mul(x, y);
    Value s = b.add(x, y);
    Sig csig{Type::F64, {Type::F64}};
    Value c = b.call((const void*)&dummy_callee, csig, {m});
    v_a = m.id;
    v_b = s.id;
    v_mul = m.id;
    v_call = c.id;
    b.ret(b.add(c, s));
  }
  Allocation good;
  std::string err;
  expect(allocate(fn, ri, 0, good, &err),
         "verify_alloc baseline allocate: " + err);
  expect(verify_allocation(fn, ri, 0, good, &err),
         "verify_alloc baseline check: " + err);

  // 1) Missing block in layout order (use a 2-block fn).
  {
    Function f2;
    {
      Builder b(f2, t.lanes, {Type::I64, {Type::I64}});
      Block done = b.block({Type::I64});
      b.br(done, {b.arg(0)});
      b.set_block(done);
      b.ret(b.param(done, 0));
    }
    Allocation al;
    expect(allocate(f2, ri, 0, al, &err), "verify_alloc 2-block allocate");
    al.order.pop_back();
    expect(!verify_allocation(f2, ri, 0, al, &err),
           "verify_alloc must reject missing block");
  }

  // 2) Register conflict between simultaneously live values (v_a and v_b).
  if (good.loc[v_a].kind == Loc::Reg && good.loc[v_b].kind == Loc::Reg) {
    Allocation bad = good;
    bad.loc[v_b] = bad.loc[v_a];
    expect(!verify_allocation(fn, ri, 0, bad, &err),
           "verify_alloc must reject live register conflict");
  }

  // 3) Spill slot overlap between simultaneously live values (v_a and v_b).
  {
    Allocation bad = good;
    bad.frame_bytes = std::max(bad.frame_bytes, 64);
    bad.loc[v_a] = Loc::sp(0);
    bad.save_slot[v_a] = -1;
    bad.loc[v_b] = Loc::sp(0);
    bad.save_slot[v_b] = -1;
    bad.call_saves[v_call].clear();
    expect(!verify_allocation(fn, ri, 0, bad, &err),
           "verify_alloc must reject overlapping spill slots");
  }

  // 4) Caller-saved live across call without call_saves.
  {
    int caller_saved_fp = -1;
    for (int i = 0; i < ri.norder[1]; ++i) {
      const int r = ri.order[1][i];
      if (!((ri.callee_saved[1] >> r) & 1u) ||
          ri.callee_saved_bytes[1] < value_bytes(Type::F64, ri)) {
        caller_saved_fp = r;
        break;
      }
    }
    if (caller_saved_fp >= 0) {
      Allocation bad = good;
      bad.loc[v_b] = Loc::r(caller_saved_fp);
      bad.save_slot[v_b] = -1;
      bad.call_saves[v_call].clear();
      expect(!verify_allocation(fn, ri, 0, bad, &err),
             "verify_alloc must reject unsaved caller-saved reg across call");
    }
  }

  // 5) Non-rematerializable op marked Loc::Imm.
  {
    Allocation bad = good;
    bad.loc[v_mul] = Loc::imm(v_mul);
    expect(!verify_allocation(fn, ri, 0, bad, &err),
           "verify_alloc must reject non-remat Loc::Imm");
  }

  // 6) Loc::Imm referencing a different instruction.
  {
    Function f2;
    uint32_t c1 = 0, c2 = 0;
    {
      Builder b(f2, t.lanes, {Type::F64, {}});
      Value k1 = b.cf64(1.0);
      Value k2 = b.cf64(2.0);
      c1 = k1.id;
      c2 = k2.id;
      b.ret(k1);
    }
    Allocation al;
    expect(allocate(f2, ri, 0, al, &err), "verify_alloc imm-ref allocate");
    al.loc[c1] = Loc::imm(c2);
    expect(!verify_allocation(f2, ri, 0, al, &err),
           "verify_alloc must reject Loc::Imm referencing wrong instruction");
  }

  // 7) Invalid alloca_off (out-of-bounds, overlapping allocas, overlapping
  //    spill slot).
  {
    Function fa;
    uint32_t a1 = 0, a2 = 0, spv = 0;
    {
      Builder b(fa, t.lanes, {Type::I64, {Type::I64}});
      Value p1 = b.alloca_(16, 16);
      Value p2 = b.alloca_(16, 16);
      Value s = b.add(b.arg(0), b.ci64(1));
      b.store(s, p1, 0);
      b.store(s, p2, 0);
      a1 = p1.id;
      a2 = p2.id;
      spv = s.id;
      b.ret(b.add(b.load(Type::I64, p1, 0), b.load(Type::I64, p2, 0)));
    }
    Allocation al;
    expect(allocate(fa, ri, 0, al, &err), "verify_alloc alloca allocate");
    expect(verify_allocation(fa, ri, 0, al, &err),
           "verify_alloc alloca baseline: " + err);
    {
      Allocation bad = al;
      bad.alloca_off[a1] = bad.frame_bytes + 64;
      expect(!verify_allocation(fa, ri, 0, bad, &err),
             "verify_alloc must reject out-of-bounds alloca_off");
    }
    {
      Allocation bad = al;
      bad.alloca_off[a2] = bad.alloca_off[a1];
      expect(!verify_allocation(fa, ri, 0, bad, &err),
             "verify_alloc must reject overlapping allocas");
    }
    {
      Allocation bad = al;
      bad.loc[spv] = Loc::sp(bad.alloca_off[a1]);
      bad.save_slot[spv] = -1;
      expect(!verify_allocation(fa, ri, 0, bad, &err),
             "verify_alloc must reject spill slot overlapping alloca");
    }
  }
}

void test_interp_mem_tags() {
  const int W = 2;
  const Sig sig{Type::F64, {Type::I64, Type::I64}};
  double in_buf[2] = {3.0, 4.0};
  double out_buf[2] = {0.0, 0.0};
  uint64_t args[2] = {(uint64_t)(uintptr_t)in_buf,
                      (uint64_t)(uintptr_t)out_buf};
  InterpOptions io;
  io.check_mem_tags = true;
  uint64_t ret = 0;
  std::string err;

  // Clean run: distinct alias classes + readonly load + writable store.
  {
    Function fn;
    Builder b(fn, W, sig);
    Value x = b.load(Type::F64, b.arg(0), 0, MemTag{1, true, true});
    b.store(x, b.arg(1), 0, MemTag{2, false, true});
    b.ret(x);
    expect(interp(fn, W, args, &ret, &err, io), "mem tags clean: " + err);
  }
  // Conflicting alias classes on the same byte.
  {
    Function fn;
    Builder b(fn, W, sig);
    Value x = b.load(Type::F64, b.arg(0), 0, MemTag{1, false, false});
    Value y = b.load(Type::F64, b.arg(0), 0, MemTag{2, false, false});
    b.ret(b.add(x, y));
    expect(!interp(fn, W, args, &ret, &err, io) &&
               err.find("conflicting alias classes") != std::string::npos,
           "mem tags alias conflict must fail, got: " + err);
  }
  // Store to a byte previously loaded as readonly.
  {
    Function fn;
    Builder b(fn, W, sig);
    Value x = b.load(Type::F64, b.arg(1), 0, MemTag{1, true, false});
    b.store(x, b.arg(1), 0, MemTag{1, false, false});
    b.ret(x);
    expect(!interp(fn, W, args, &ret, &err, io) &&
               err.find("store to readonly") != std::string::npos,
           "mem tags write-to-readonly must fail, got: " + err);
  }
  // Readonly load of a byte previously written.
  {
    Function fn;
    Builder b(fn, W, sig);
    b.store(b.cf64(1.0), b.arg(1), 0, MemTag{1, false, false});
    Value x = b.load(Type::F64, b.arg(1), 0, MemTag{1, true, false});
    b.ret(x);
    expect(
        !interp(fn, W, args, &ret, &err, io) &&
            err.find("readonly load of previously stored") != std::string::npos,
        "mem tags readonly-after-store must fail, got: " + err);
  }
}

void test_vgather() {
  // Scales 0..3, F64V and I64V, disp = 0 / +8 / -8 / +1024, duplicates,
  // reversed indices, and negative indices with positive disp.
  for (int W : {2, 4}) {
    check(
        "vgather f64v/i64v scales and disps W=" + std::to_string(W),
        [W](Builder& b) {
          Value base_ptr = b.add(b.arg(0), b.ci64(8 * 32));
          Value idx_pos = b.splat(b.ci64(0));
          Value idx_dup = b.splat(b.ci64(0));
          Value idx_neg = b.splat(b.ci64(0));
          for (int l = 0; l < W; ++l) {
            idx_pos = b.insert(idx_pos, b.ci64((W - 1 - l) * 2), l);
            idx_dup = b.insert(idx_dup, b.ci64(l % 2 == 0 ? 3 : 3), l);
            idx_neg = b.insert(idx_neg, b.ci64(-(l + 1)), l);
          }
          // Runtime add hides constant indices from constant folding.
          Value z = b.band(ld(b, Type::I64, 0), b.ci64(0));
          idx_pos = b.add(idx_pos, b.splat(z));
          idx_dup = b.add(idx_dup, b.splat(z));
          idx_neg = b.add(idx_neg, b.splat(z));
          MemTag ro{1, true, false};
          // F64V scale 3 disp 0, disp +8, disp -8, negative idx + disp 64
          Value f0 = b.vgather(Type::F64V, base_ptr, idx_pos, 3, 0, ro);
          Value f1 = b.vgather(Type::F64V, base_ptr, idx_pos, 3, 8, ro);
          Value f2 = b.vgather(Type::F64V, base_ptr, idx_dup, 3, -8, ro);
          Value f3 = b.vgather(Type::F64V, base_ptr, idx_neg, 3, 64, ro);
          // I64V scale 3 disp 0 and scale 3 disp 16 (AoS stride-2/3 pattern)
          Value i0 = b.vgather(Type::I64V, base_ptr, idx_pos, 3, 0, ro);
          Value i1 = b.vgather(Type::I64V, base_ptr, idx_pos, 3, 16, ro);
          // Scale 0, 1, 2 (byte offsets shifted by 0, 1, 2)
          Value idx_b = b.shl(idx_pos, b.ci64(3));
          Value s0 = b.vgather(Type::F64V, base_ptr, idx_b, 0, 0, ro);
          Value s1 = b.vgather(Type::I64V, base_ptr, b.shl(idx_pos, b.ci64(2)),
                               1, 0, ro);
          Value s2 = b.vgather(Type::F64V, base_ptr, b.shl(idx_pos, b.ci64(1)),
                               2, 0, ro);
          // Store lane sums / elements into output slots.
          for (int l = 0; l < W; ++l) {
            st(b, b.extract(f0, l), l);
            st(b, b.extract(f1, l), 4 + l);
            st(b, b.extract(f2, l), 8 + l);
            st(b, b.extract(f3, l), 12 + l);
            st(b, b.extract(i0, l), 16 + l);
            st(b, b.extract(i1, l), 20 + l);
            st(b, b.extract(s0, l), 24 + l);
            st(b, b.extract(s1, l), 28 + l);
            st(b, b.extract(s2, l), 32 + l);
          }
          b.ret();
        },
        Type::Void, W);

    // High register pressure (forces spills + dst/idx/mask separation) and
    // back-to-back gathers verifying mask refill after hardware zeroes it.
    check(
        "vgather pressure and back-to-back W=" + std::to_string(W),
        [W](Builder& b) {
          Value base_ptr = b.add(b.arg(0), b.ci64(8 * 32));
          Value z = b.band(ld(b, Type::I64, 0), b.ci64(0));
          std::vector<Value> live;
          for (int k = 0; k < 18; ++k) {
            Value v = b.splat(b.ci64(0));
            for (int l = 0; l < W; ++l)
              v = b.insert(v, b.add(b.ci64((k + l) % 6), z), l);
            live.push_back(v);
          }
          MemTag ro{1, true, false};
          std::vector<Value> accs;
          for (int k = 0; k < 18; ++k) {
            // Back-to-back F64V and I64V gathers reading live indices.
            Value fv = b.vgather(Type::F64V, base_ptr, live[k], 3, 0, ro);
            Value iv = b.vgather(Type::I64V, base_ptr, live[k], 3, 8, ro);
            accs.push_back(b.add(fv, b.bitcast(iv, Type::F64V)));
          }
          Value sum = accs[0];
          for (size_t k = 1; k < accs.size(); ++k) sum = b.add(sum, accs[k]);
          for (int l = 0; l < W; ++l) st(b, b.extract(sum, l), l);
          // Also consume live[0] last so earlier dst cannot clobber it cheaply.
          Value last = b.vgather(Type::I64V, base_ptr, live[0], 3, 0, ro);
          st(b, b.extract(last, 0), 8);
          b.ret();
        },
        Type::Void, W);
  }

  // Verify direct AVX2/AVX-512 emission of vgatherqpd (0x93) / vpgatherqq
  // (0x91).
  auto build_gather_fn = [](int W, Type vt) {
    Function fn;
    Sig sig{Type::Void, {Type::I64, Type::I64}, 0b11};
    Builder b(fn, W, sig);
    Value idx = b.load(Type::I64V, b.arg(0), 0, MemTag{1, true, false});
    Value got = b.vgather(vt, b.arg(0), idx, 3, 8, MemTag{2, true, false});
    b.store(got, b.arg(1), 0, MemTag{3, false, false});
    b.ret();
    return fn;
  };
  for (Type vt : {Type::F64V, Type::I64V}) {
    const uint8_t op = (vt == Type::F64V) ? 0x93 : 0x91;
    Function fn2 = build_gather_fn(4, vt);
    Code c2;
    std::string err;
    expect(compile(fn2, Target::x64_avx2(Abi::SysV), c2, &err),
           "vgather avx2 compile: " + err);
    bool found_vex = false;
    for (size_t i = 0; i + 3 < c2.bytes.size(); ++i)
      if (c2.bytes[i] == 0xC4 && (c2.bytes[i + 1] & 0x1F) == 2 &&
          (c2.bytes[i + 2] & 0x87) == 0x85 && c2.bytes[i + 3] == op)
        found_vex = true;
    expect(found_vex,
           "vgather avx2 emits VEX.256.66.0F38.W1 " + std::to_string(op));
    Function fn5 = build_gather_fn(8, vt);
    Code c5;
    expect(compile(fn5, Target::x64_avx512(Abi::SysV), c5, &err),
           "vgather avx512 compile: " + err);
    bool found_evex = false;
    for (size_t i = 0; i + 4 < c5.bytes.size(); ++i)
      if (c5.bytes[i] == 0x62 && (c5.bytes[i + 1] & 7) == 2 &&
          c5.bytes[i + 4] == op)
        found_evex = true;
    expect(found_evex, "vgather avx512 emits EVEX gather opcode");
  }

  // Verify EVEX.V' encodes bit 4 of VSIB index registers (zmm16..zmm31).
  {
    Function fn_hi;
    Sig sig{Type::Void, {Type::I64, Type::I64}, 0b11};
    Builder b(fn_hi, 8, sig);
    // Create > 29 live I64V values so early indices spill and reload into
    // scratch(1,1) = zmm30 (bit 4 = 1, bit 3 = 1, bits 2:0 = 6) or alloc in
    // zmm16..zmm28 (bit 4 = 1).
    std::vector<Value> live;
    for (int k = 0; k < 34; ++k) {
      live.push_back(
          b.load(Type::I64V, b.arg(0), k * 64, MemTag{1, true, false}));
    }
    Value acc = b.splat(b.ci64(0));
    for (int k = 0; k < 34; ++k) {
      Value g = b.vgather(Type::I64V, b.arg(0), live[k], 3, 0,
                          MemTag{2, true, false});
      acc = b.add(acc, g);
    }
    // Keep all early live indices alive past the loop.
    for (int k = 0; k < 34; ++k) acc = b.add(acc, live[k]);
    b.store(acc, b.arg(1), 0, MemTag{3, false, false});
    b.ret();
    Code c_hi;
    std::string err;
    expect(compile(fn_hi, Target::x64_avx512(Abi::SysV), c_hi, &err),
           "vgather avx512 high-reg compile: " + err);
    bool saw_high_idx = false;
    bool saw_zmm30_vprime_zero = false;
    for (size_t i = 0; i + 6 < c_hi.bytes.size(); ++i) {
      if (c_hi.bytes[i] == 0x62 && (c_hi.bytes[i + 1] & 7) == 2 &&
          c_hi.bytes[i + 4] == 0x91) {
        const uint8_t p0 = c_hi.bytes[i + 1];
        const uint8_t p2 = c_hi.bytes[i + 3];
        const uint8_t modrm = c_hi.bytes[i + 5];
        const uint8_t sib = c_hi.bytes[i + 6];
        const int idx_lo = (sib >> 3) & 7;
        const int idx_b3 = (p0 & 0x40) ? 0 : 1;
        const int idx_b4 = (p2 & 0x08) ? 0 : 1;
        const int idx_reg = (idx_b4 << 4) | (idx_b3 << 3) | idx_lo;
        if ((modrm & 7) == 4 && idx_reg >= 16) saw_high_idx = true;
        if ((modrm & 7) == 4 && idx_reg == 30) saw_zmm30_vprime_zero = true;
      }
    }
    expect(saw_high_idx, "vgather avx512 encodes zmm16..zmm31 via EVEX.V'");
    expect(saw_zmm30_vprime_zero,
           "vgather avx512 spilled index encodes zmm30 (V'=0, X=0, idx=6)");
  }

  // Memory optimization regression 1: non-readonly vgather must prevent DSE of
  // an earlier potentially aliasing store.
  {
    Function fn;
    Sig sig{Type::I64, {Type::I64}, 0b1};
    Builder b(fn, 2, sig);
    Value p = b.arg(0);
    MemTag rw{1, false, false};
    b.store(b.ci64(42), p, 0, rw);
    Value zeros = b.splat(b.ci64(0));
    Value got = b.vgather(Type::I64V, p, zeros, 3, 0, rw);
    b.store(b.ci64(99), p, 0, rw);
    b.ret(b.extract(got, 0));
    std::string err;
    expect(verify(fn, &err), "vgather DSE test verify: " + err);
    uint64_t buf[4] = {7, 7, 7, 7};
    uint64_t args1[1] = {(uint64_t)(uintptr_t)buf};
    uint64_t ret1 = 0;
    expect(interp(fn, 2, args1, &ret1, &err) && ret1 == 42,
           "vgather DSE pre-opt reads 42: " + err);
    optimize(fn);
    expect(verify(fn, &err), "vgather DSE post-opt verify: " + err);
    uint64_t buf2[4] = {7, 7, 7, 7};
    uint64_t args2[1] = {(uint64_t)(uintptr_t)buf2};
    uint64_t ret2 = 0;
    expect(interp(fn, 2, args2, &ret2, &err) && ret2 == 42 && buf2[0] == 99,
           "vgather DSE post-opt preserves store(42) before gather: " + err);
  }

  // Memory optimization regression 2: non-readonly vgather inside a loop must
  // block scalar promotion of an aliasing store/load word.
  {
    Function fn;
    Sig sig{Type::I64, {Type::I64, Type::I64}, 0b1};
    Builder b(fn, 2, sig);
    Value p = b.arg(0);
    Value n = b.arg(1);
    MemTag rw_mv{1, false, true};
    Block hdr = b.block({Type::I64, Type::I64});
    Block body = b.block();
    Block done = b.block({Type::I64});
    b.br(hdr, {b.ci64(0), b.ci64(0)});
    b.set_block(hdr);
    Value i = b.param(hdr, 0);
    Value sum = b.param(hdr, 1);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {sum});
    b.set_block(body);
    Value cur = b.load(Type::I64, p, 0, rw_mv);
    Value next = b.add(cur, b.ci64(1));
    b.store(next, p, 0, rw_mv);
    Value got = b.vgather(Type::I64V, p, b.splat(b.ci64(0)), 3, 0, rw_mv);
    b.br(hdr, {b.add(i, b.ci64(1)), b.add(sum, b.extract(got, 0))});
    b.set_block(done);
    b.ret(b.param(done, 0));
    std::string err;
    expect(verify(fn, &err), "vgather loop-promote test verify: " + err);
    uint64_t slot1[2] = {0, 0};
    uint64_t args1[2] = {(uint64_t)(uintptr_t)slot1, 5};
    uint64_t ret1 = 0;
    expect(interp(fn, 2, args1, &ret1, &err) && ret1 == 15,
           "vgather loop-promote pre-opt == 15: " + err);
    optimize(fn);
    expect(verify(fn, &err), "vgather loop-promote post-opt verify: " + err);
    uint64_t slot2[2] = {0, 0};
    uint64_t args2[2] = {(uint64_t)(uintptr_t)slot2, 5};
    uint64_t ret2 = 0;
    expect(interp(fn, 2, args2, &ret2, &err) && ret2 == 15 && slot2[0] == 5,
           "vgather loop-promote post-opt == 15 and writes back 5: " + err);
  }

  // Wasm/cross-target regression 1: wrapped displacement addition
  // (base = p - 8, idx = 0, disp = +8 must wrap modulo 2^32 to p).
  check(
      "vgather wrapped positive disp W=2",
      [](Builder& b) {
        Value p = b.add(b.arg(0), b.ci64(-8));
        Value got = b.vgather(Type::I64V, p, b.splat(b.ci64(0)), 3, 8,
                              MemTag{1, true, false});
        st(b, b.extract(got, 0), 0);
        b.ret();
      },
      Type::Void, 2);

  // Wasm regression 2: unused gather must still emit its loads and drop the
  // vector result (0x1A) rather than returning early and suppressing traps.
  {
    Function fn;
    Sig sig{Type::I64, {Type::I64}, 0b1};
    Builder b(fn, 2, sig);
    Value unused = b.vgather(Type::I64V, b.arg(0), b.splat(b.ci64(0)), 3, 0,
                             MemTag{1, false, false});
    (void)unused;
    b.ret(b.ci64(42));
    WasmOptions opt;
    opt.optimize = false;
    WasmModule m;
    std::string err;
    expect(compile_wasm({{&fn, "f"}}, opt, m, &err),
           "vgather wasm unused compile: " + err);
    bool has_load = false, has_drop = false;
    for (uint8_t byte : m.bytes) {
      if (byte == 0x29) has_load = true;
      if (byte == 0x1A) has_drop = true;
    }
    expect(has_load && has_drop,
           "vgather wasm unused emits i64.load and drop (0x1A)");
  }

  // Negative verifier checks.
  auto bad_verify = [](const char* name, auto build) {
    Function fn;
    Sig sig{Type::Void, {Type::I64}, 0b1};
    Builder b(fn, 4, sig);
    build(b);
    std::string err;
    expect(!verify(fn, &err), std::string("vgather verify rejects ") + name);
  };
  bad_verify("f64 base", [](Builder& b) {
    Value idx = b.splat(b.ci64(0));
    b.vgather(Type::F64V, b.cf64(0.0), idx, 3, 0);
    b.ret();
  });
  bad_verify("f64v index", [](Builder& b) {
    Value idx = b.splat(b.cf64(0.0));
    b.vgather(Type::F64V, b.arg(0), idx, 3, 0);
    b.ret();
  });
  bad_verify("scale 4", [](Builder& b) {
    Value idx = b.splat(b.ci64(0));
    b.vgather(Type::F64V, b.arg(0), idx, 4, 0);
    b.ret();
  });
  bad_verify("kMemIndexed", [](Builder& b) {
    Value idx = b.splat(b.ci64(0));
    Value v = b.vgather(Type::F64V, b.arg(0), idx, 3, 0);
    b.fn().insts[v.id].aux2 |= kMemIndexed;
    b.ret();
  });
}

double test_pure_add1(double x) { return x + 1.0; }
double test_pure_mul2(double x) { return x * 2.0; }
#if defined(VLT_MS_ABI)
VLT_MSABI double test_pure_add1_ms(double x) { return x + 1.0; }
VLT_MSABI double test_pure_mul2_ms(double x) { return x * 2.0; }
#endif

void test_nomem_call_opt() {
  const Sig s1{Type::F64, {Type::F64}, 0};
  wasm_extras().push_back({(const void*)&test_pure_add1, "test_pure_add1", s1});
  wasm_extras().push_back({(const void*)&test_pure_mul2, "test_pure_mul2", s1});
  InterpOptions io = helper_thunks();
  io.thunks.push_back(
      {(const void*)&test_pure_add1, thunk_for<&test_pure_add1>});
  io.thunks.push_back(
      {(const void*)&test_pure_mul2, thunk_for<&test_pure_mul2>});
  const void* add1_ms = (const void*)&test_pure_add1;
  const void* mul2_ms = (const void*)&test_pure_mul2;
#if defined(VLT_MS_ABI)
  add1_ms = (const void*)&test_pure_add1_ms;
  mul2_ms = (const void*)&test_pure_mul2_ms;
  io.thunks.push_back({add1_ms, thunk_for<&test_pure_add1>});
  io.thunks.push_back({mul2_ms, thunk_for<&test_pure_mul2>});
#endif
  const auto check_nomem = [&](const std::string& what, const BuildFn& body) {
    ++g_cases;
    const int bad = differential(body, Sig{Type::Void, {Type::I64, Type::I64}},
                                 2, make_buffers(), io, what, &g_runs,
                                 &g_targets, {}, {0, 1, 2, 3});
    if (bad) ++g_fail;
  };
  // 1. GVN merges dominated duplicate nomem calls and keeps calls with
  // different function pointers distinct; DCE keeps dead nomem calls because
  // kCallNoMem does not forbid throwing.
  const auto dce_gvn = [&](Builder& b, bool ms) {
    const void* add1 = ms ? add1_ms : (const void*)&test_pure_add1;
    const void* mul2 = ms ? mul2_ms : (const void*)&test_pure_mul2;
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    (void)b.call(add1, s1, {x}, /*nomem=*/true);
    const Value a = b.call(add1, s1, {x}, true);
    const Value a2 = b.call(add1, s1, {x}, true);
    const Value m = b.call(mul2, s1, {x}, true);
    st(b, b.add(b.add(a, a2), m), 0);
    b.ret();
  };
  check_nomem("nomem opt: gvn merges, dce preserves", dce_gvn);
  expect(count_op(optimized(dce_gvn), Op::Call, {0}) == 2,
         "nomem opt: expected 2 calls after GVN (unused call shares add1)");

  // Dead distinct nomem call must NOT be eliminated by DCE.
  const auto dead_distinct = [&](Builder& b, bool ms) {
    const void* add1 = ms ? add1_ms : (const void*)&test_pure_add1;
    const void* mul2 = ms ? mul2_ms : (const void*)&test_pure_mul2;
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    (void)b.call(mul2, s1, {x}, /*nomem=*/true);
    st(b, b.call(add1, s1, {x}, /*nomem=*/true), 0);
    b.ret();
  };
  check_nomem("nomem opt: dead distinct call preserved", dead_distinct);
  expect(count_op(optimized(dead_distinct), Op::Call, {0}) == 2,
         "nomem opt: dead nomem call must not be removed by DCE");

  // 2. LICM must keep loop-invariant nomem calls inside loops (both
  // unconditional and guarded) so a zero-trip or early-exit loop never
  // executes a call that could throw.
  uint32_t head = 0, body_b = 0, guarded_b = 0;
  const auto licm_call = [&](Builder& b, bool ms) {
    const void* add1 = ms ? add1_ms : (const void*)&test_pure_add1;
    const void* mul2 = ms ? mul2_ms : (const void*)&test_pure_mul2;
    const Value in = b.arg(0);
    const Value n = b.band(ld(b, Type::I64, 4), b.ci64(7));
    const Value c = b.load(Type::F64, in, 8 * 7, kInTag);
    const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                then_b = b.block(), join = b.block({Type::F64}),
                done = b.block();
    head = h.id;
    body_b = body.id;
    guarded_b = then_b.id;
    b.br(h, {b.ci64(0), b.cf64(0.0)});
    b.set_block(h);
    const Value i = b.param(h, 0), acc = b.param(h, 1);
    b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
    b.set_block(body);
    const Value unc = b.call(add1, s1, {c}, true);
    b.br_cond(b.cmp(Cond::Eq, b.band(i, b.ci64(1)), b.ci64(0)), then_b, {},
              join, {b.add(acc, unc)});
    b.set_block(then_b);
    const Value grd = b.call(mul2, s1, {c}, true);
    b.br(join, {b.add(acc, b.add(unc, grd))});
    b.set_block(join);
    b.br(h, {b.add(i, b.ci64(1)), b.param(join, 0)});
    b.set_block(done);
    st(b, acc, 0);
    b.ret();
  };
  check_nomem("nomem opt: licm preserves loop calls", licm_call);
  {
    const Function fn = optimized(licm_call);
    expect(count_op(fn, Op::Call, {head, body_b}) == 1,
           "nomem opt: invariant call stays inside loop");
    expect(count_op(fn, Op::Call, {guarded_b}) == 1,
           "nomem opt: guarded invariant call stays inside branch");
  }

  // 3. Zero-trip loop with a throwing/argument-checking nomem call must NOT
  // throw or call the helper when trip count is 0.
  {
    static int g_guard_hits = 0;
    const auto build_zero_trip = [&](Builder& b, bool ms) {
      const void* add1 = ms ? add1_ms : (const void*)&test_pure_add1;
      const Value n = b.load(Type::I64, b.arg(0), 0, kInTag);
      const Value c = b.load(Type::F64, b.arg(0), 8, kInTag);
      const Block h = b.block({Type::I64, Type::F64}), body = b.block(),
                  done = b.block();
      b.br(h, {b.ci64(0), b.cf64(0.0)});
      b.set_block(h);
      const Value i = b.param(h, 0), acc = b.param(h, 1);
      b.br_cond(b.cmp(Cond::Lt, i, n), body, {}, done, {});
      b.set_block(body);
      const Value v = b.call(add1, s1, {c}, /*nomem=*/true);
      b.br(h, {b.add(i, b.ci64(1)), b.add(acc, v)});
      b.set_block(done);
      b.store(acc, b.arg(1), 0);
      b.ret();
    };
    const Function fn = optimized(build_zero_trip);
    InterpOptions guard_io = io;
    guard_io.thunks.clear();
    guard_io.thunks.push_back(
        {(const void*)&test_pure_add1, [](const uint64_t* a) -> uint64_t {
           double x;
           std::memcpy(&x, &a[0], 8);
           uint64_t bits = 0;
           if (x < 0.0) {
             ++g_guard_hits;
             const double z = -999.0;
             std::memcpy(&bits, &z, 8);
             return bits;
           }
           const double y = x + 1.0;
           std::memcpy(&bits, &y, 8);
           return bits;
         }});
    struct In {
      int64_t n;
      double c;
    } in{0, -1.0};
    double out = 42.0;
    uint64_t args[2] = {(uint64_t)(uintptr_t)&in, (uint64_t)(uintptr_t)&out};
    uint64_t ret = 0;
    std::string err;
    g_guard_hits = 0;
    expect(interp(fn, 2, args, &ret, &err, guard_io),
           "nomem zero-trip interp: " + err);
    expect(g_guard_hits == 0 && out == 0.0,
           "nomem zero-trip loop must not execute guarded call");
    in.n = 2;
    expect(interp(fn, 2, args, &ret, &err, guard_io),
           "nomem nonzero-trip interp: " + err);
    expect(g_guard_hits == 2,
           "nomem nonzero-trip loop executes guarded call each trip");
  }
}

void test_fp_algebra_opt() {
  const auto check_opt_shape = [&](const char* what, const BuildFn& body, Op op,
                                   int want) {
    const int got = count_op(optimized(body), op, {0});
    if (got != want) {
      std::printf("FAIL %s: expected %d, got %d\n", what, want, got);
      ++g_fail;
    }
  };
  const auto check_bits = [&](const char* what, const BuildFn& body,
                              const std::vector<double>& vals) {
    Function raw;
    {
      Builder b(raw, 2, Sig{Type::Void, {Type::I64, Type::I64}});
      body(b, false);
    }
    Function opt = raw;
    optimize(opt);
    std::string verr;
    expect(verify(opt, &verr), std::string(what) + " verify: " + verr);
    const InterpOptions io;
    for (size_t i = 0; i < vals.size(); ++i) {
      for (size_t j = 0; j < vals.size(); ++j) {
        double in[4] = {vals[i], vals[j], vals[(i + 1) % vals.size()],
                        vals[(j + 1) % vals.size()]};
        double out_raw[2] = {0.0, 0.0}, out_opt[2] = {0.0, 0.0};
        uint64_t a_raw[2] = {(uint64_t)(uintptr_t)in,
                             (uint64_t)(uintptr_t)out_raw};
        uint64_t a_opt[2] = {(uint64_t)(uintptr_t)in,
                             (uint64_t)(uintptr_t)out_opt};
        uint64_t ret = 0;
        std::string err;
        expect(interp(raw, 2, a_raw, &ret, &err, io), err);
        expect(interp(opt, 2, a_opt, &ret, &err, io), err);
        for (int k = 0; k < 2; ++k) {
          uint64_t br = 0, bo = 0;
          std::memcpy(&br, &out_raw[k], 8);
          std::memcpy(&bo, &out_opt[k], 8);
          const bool both_nan =
              std::isnan(out_raw[k]) && std::isnan(out_opt[k]);
          if (!both_nan && br != bo) {
            std::printf("FAIL %s [%zu,%zu,%d]: raw=0x%016llx opt=0x%016llx\n",
                        what, i, j, k, (unsigned long long)br,
                        (unsigned long long)bo);
            ++g_fail;
            return;
          }
        }
      }
    }
    ++g_cases;
  };
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> vals = {0.0,
                                    -0.0,
                                    1.0,
                                    -1.0,
                                    3.5,
                                    -3.5,
                                    std::ldexp(1.0, -1074),
                                    std::ldexp(1.0, -1022),
                                    std::ldexp(1.0, 1022),
                                    std::numeric_limits<double>::max(),
                                    inf,
                                    -inf,
                                    qnan};

  // Exact power-of-two divisions.
  const auto div_half = [](Builder& b, bool) {
    st(b, b.div(b.load(Type::F64, b.arg(0), 0, kInTag), b.cf64(0.5)), 0);
    b.ret();
  };
  check_opt_shape("div 0.5 -> add (no div)", div_half, Op::Div, 0);
  check_opt_shape("div 0.5 -> add (no mul)", div_half, Op::Mul, 0);
  check_opt_shape("div 0.5 -> add (one add)", div_half, Op::Add, 1);
  check_bits("div 0.5 bits", div_half, vals);

  for (double d : {2.0, -0.5, -1.0, std::ldexp(1.0, -1022),
                   std::ldexp(1.0, 1022), -std::ldexp(1.0, 1022)}) {
    const auto fn = [d](Builder& b, bool) {
      st(b, b.div(b.load(Type::F64, b.arg(0), 0, kInTag), b.cf64(d)), 0);
      b.ret();
    };
    check_opt_shape("div pow2 -> mul (no div)", fn, Op::Div, 0);
    check_opt_shape("div pow2 -> mul (one mul)", fn, Op::Mul, 1);
    check_bits("div pow2 bits", fn, vals);
  }
  const auto div_2p1023 = [](Builder& b, bool) {
    st(b,
       b.div(b.load(Type::F64, b.arg(0), 0, kInTag),
             b.cf64(std::ldexp(1.0, 1023))),
       0);
    b.ret();
  };
  check_opt_shape("div 2^1023 not rewritten", div_2p1023, Op::Div, 1);

  // Add/Sub/Mul/Div with Neg on F64 and F64V.
  const auto add_neg_r = [](Builder& b, bool) {
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64, b.arg(0), 8, kInTag);
    st(b, b.add(x, b.neg(y)), 0);
    b.ret();
  };
  check_opt_shape("add(x,-y)->sub neg", add_neg_r, Op::Neg, 0);
  check_opt_shape("add(x,-y)->sub sub", add_neg_r, Op::Sub, 1);
  check_bits("add(x,-y) bits", add_neg_r, vals);

  const auto add_neg_l = [](Builder& b, bool) {
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64, b.arg(0), 8, kInTag);
    st(b, b.add(b.neg(x), y), 0);
    b.ret();
  };
  check_opt_shape("add(-x,y)->sub neg", add_neg_l, Op::Neg, 0);
  check_opt_shape("add(-x,y)->sub sub", add_neg_l, Op::Sub, 1);
  check_bits("add(-x,y) bits", add_neg_l, vals);

  const auto sub_neg_r = [](Builder& b, bool) {
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64, b.arg(0), 8, kInTag);
    st(b, b.sub(x, b.neg(y)), 0);
    b.ret();
  };
  check_opt_shape("sub(x,-y)->add neg", sub_neg_r, Op::Neg, 0);
  check_opt_shape("sub(x,-y)->add add", sub_neg_r, Op::Add, 1);
  check_bits("sub(x,-y) bits", sub_neg_r, vals);

  const auto mul_neg_neg = [](Builder& b, bool) {
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64, b.arg(0), 8, kInTag);
    st(b, b.mul(b.neg(x), b.neg(y)), 0);
    b.ret();
  };
  check_opt_shape("mul(-x,-y)->mul neg", mul_neg_neg, Op::Neg, 0);
  check_bits("mul(-x,-y) bits", mul_neg_neg, vals);

  const auto div_neg_neg = [](Builder& b, bool) {
    const Value x = b.load(Type::F64, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64, b.arg(0), 8, kInTag);
    st(b, b.div(b.neg(x), b.neg(y)), 0);
    b.ret();
  };
  check_opt_shape("div(-x,-y)->div neg", div_neg_neg, Op::Neg, 0);
  check_bits("div(-x,-y) bits", div_neg_neg, vals);

  const auto vec_neg_rules = [](Builder& b, bool) {
    const Value x = b.load(Type::F64V, b.arg(0), 0, kInTag);
    const Value y = b.load(Type::F64V, b.arg(0), 16, kInTag);
    const Value r = b.add(b.sub(b.add(b.neg(x), y), b.neg(x)), b.neg(y));
    b.store(r, b.arg(1), 0);
    b.ret();
  };
  check_opt_shape("vec add/sub neg fold", vec_neg_rules, Op::Neg, 0);
  check_bits("vec add/sub neg bits", vec_neg_rules, vals);
}

int main() {
  wasm_enable("unit");
  test_pointer_sigs();
  test_rounding_modes();
  test_wrapped_address();
  test_verify_dump();
  test_dead_params();
  test_unreachable_blocks();
  test_forward_across_blocks();
  test_vector_from_words();
  test_memory_tags();
  test_shared_exit();
  test_dominators_brute();
  test_win64_unwind();
  test_fork();
  test_arith();
  test_unary();
  test_fma();
  test_cmp_select();
  test_conversions();
  test_lanes();
  test_memory();
  test_calls();
  test_pressure_loops();
  test_loop_copies();
  test_cold_blocks();
  test_hot_calls();
  test_pick_intervals();
  test_callee_saved_choice();
  test_save_at_def();
  test_keep_long_values();
  test_call_values_without_preserved_reg();
  test_lost_reservation();
  test_loop_align();
  test_far_branches();
  test_f64_constants();
  test_int_to_f64_live();
  test_trap_if();
  test_const_operands();
  test_branch_on_compare();
  test_select_on_compare();
  test_select_on_any_compare();
  test_loop_licm();
  test_licm_lazy_preheader();
  test_licm_address_in_loop();
  test_opt_options_order();
  test_nomem_call_opt();
  test_fp_algebra_opt();
  test_wide_args();
  test_large_frames();
  test_a64_far_slots_keep_fp();
  test_frame_limit();
  test_remat();
  test_x64_addr_fold();
  test_x64_addr_fold_alloc();
  test_x64_mem_encodings();
  test_narrow_memory();
  test_vmovemask();
  test_vgather();
  test_addr_fold_clears_movable();
  test_verify_each_compile();
  test_verify_allocation();
  test_interp_mem_tags();
  g_fail += wasm_report("veclift unit");
  g_fail += native_report("veclift unit", g_runs);
  std::printf("veclift unit: %d cases, %d native runs on", g_cases, g_runs);
  for (const std::string& n : g_targets) std::printf(" %s", n.c_str());
  std::printf("; %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
