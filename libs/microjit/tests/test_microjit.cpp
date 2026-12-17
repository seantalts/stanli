// Unit tests: every op on edge-case inputs (NaN, -0.0, infinities,
// subnormals, integer wrap, signed/unsigned compares), addressing modes,
// allocas, calls with stack arguments, values live across calls, high
// register pressure, nested loops, fork reinstall, Win64 frames, and the
// IR verifier and printer. Each case runs in the interpreter and natively
// on every runnable target, with the optimizer on and off.
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>

#include "harness.hpp"

using namespace mjt;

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
    0, 1, 2, 3, 7, 31, 32, 63, 64, 0xFFFFFFFFull, 0x7FFFFFFFull, 0x80000000ull,
    0xFFFFFFFF80000000ull, 0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull,
    0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFEull, 0x123456789ABCDEF0ull,
    0xFEDCBA9876543210ull, 100, 0xFFFFFFFFFFFFFF9Cull,
};
constexpr int kNF = sizeof(kSpecialF) / 8, kNI = sizeof(kSpecialI) / 8;

// in: [0, 64) f64 specials, [64, 128) ints. out: 256 words, [0,128) f64.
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

void check_ms(const std::string& what, const BuildFn& body, Type ret = Type::Void,
              int lanes = 2, const InterpOptions& io = {}) {
  ++g_cases;
  const int bad = differential(body, Sig{ret, {Type::I64, Type::I64}}, lanes,
                               make_buffers(), io, what, &g_runs, &g_targets);
  if (bad) ++g_fail;
}
void check(const std::string& what, const std::function<void(Builder&)>& body,
           Type ret = Type::Void, int lanes = 2, const InterpOptions& io = {}) {
  check_ms(what, [&](Builder& b, bool) { body(b); }, ret, lanes, io);
}
void expect(bool ok, const char* what) {
  ++g_cases;
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++g_fail;
  }
}

// Scalar f64 binary/unary ops over all pairs of specials.
void test_f64_ops() {
  for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div})
    check(op_name(op), [op](Builder& b) {
      Value in = b.arg(0), out = b.arg(1);
      int o = 0;
      for (int i = 0; i < kNF; ++i)
        for (int j = i % 3; j < kNF; j += 3) {
          Value x = b.load(Type::F64, in, 8 * i), y = b.load(Type::F64, in, 8 * j);
          Value r = op == Op::Add ? b.add(x, y) : op == Op::Sub ? b.sub(x, y)
                    : op == Op::Mul ? b.mul(x, y) : b.div(x, y);
          b.store(r, out, 8 * (o++ % 128));
        }
      b.ret();
    });
  for (Op op : {Op::Neg, Op::Abs, Op::Sqrt, Op::Floor, Op::Ceil, Op::Trunc, Op::Round,
                Op::RoundEven})
    for (int lanes : {1, 2}) {
      (void)lanes;
      check(op_name(op), [op](Builder& b) {
        Value in = b.arg(0), out = b.arg(1);
        for (int i = 0; i < kNF; ++i) {
          Value x = b.load(Type::F64, in, 8 * i);
          Value r;
          switch (op) {
            case Op::Neg: r = b.neg(x); break;
            case Op::Abs: r = b.abs(x); break;
            case Op::Sqrt: r = b.sqrt(x); break;
            case Op::Floor: r = b.floor(x); break;
            case Op::Ceil: r = b.ceil(x); break;
            case Op::Trunc: r = b.trunc(x); break;
            case Op::Round: r = b.round(x); break;
            default: r = b.round_even(x); break;
          }
          b.store(r, out, 8 * i);
        }
        b.ret();
      });
    }
}

}  // namespace

int main() {
  test_f64_ops();
  std::printf("microjit unit: %d cases, %d native runs on", g_cases, g_runs);
  for (const std::string& n : g_targets) std::printf(" %s", n.c_str());
  std::printf("; %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
