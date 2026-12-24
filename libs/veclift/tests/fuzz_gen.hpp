// Random SSA programs for the differential fuzzer: straight-line code over
// every legal (op, type) pair, if/else diamonds and counted loops (top-
// and bottom-tested) with block parameters, which code after the loop may
// read, calls with stack arguments
// and values live across them, allocas, every addressing mode, and runs
// of many simultaneously live values.
//
// Programs have the test signature (i64 in, i64 out) -> ret. Memory is
// typed by region so that NaN payloads (unspecified) never reach an
// integer: in[0,64) and out[0,128) hold f64 bits, in[64,128) and
// out[128,256) integers. An f64 -> i64 bitcast first maps NaN to 0.0.
// Most accesses carry memory tags (ir.hpp), which the regions make true:
// in is readonly (alias class kIn), out's f64 words are class kOutF and
// its integer words kOutI, every address is in bounds (movable). The rest
// carry no tag, so tagged and untagged accesses to one word meet. Programs
// read out back, update fixed words in loops (promotion), reach out's f64
// words through a second base and through h_bump, a call that writes
// memory.
#ifndef VECLIFT_TESTS_FUZZ_GEN_HPP
#define VECLIFT_TESTS_FUZZ_GEN_HPP

#include "harness.hpp"

namespace vlt {

inline void vlt_clobber_regs();

// --- call targets (SysV/AAPCS and, on x86-64, ms_abi copies) ----------------
#define VLT_HELPERS(ATTR, SUF)                                                \
  ATTR double h_dd##SUF(double a, double b) { return a * 0.5 + b; }           \
  ATTR int64_t h_ll##SUF(int64_t a, int64_t b) {                              \
    return (int64_t)(((uint64_t)a * 3u) ^ (uint64_t)b);                       \
  }                                                                           \
  ATTR int32_t h_idl##SUF(int32_t a, double d, int64_t c) {                   \
    return (int32_t)((uint32_t)a ^ (uint32_t)(d > 0.25) ^ (uint32_t)c);       \
  }                                                                           \
  ATTR double h_mix12##SUF(int64_t a, double b, int64_t c, int64_t d,         \
                           double e, int64_t f, int64_t g, int64_t h,         \
                           int64_t i, double j, int64_t k, int32_t l) {       \
    const uint64_t s = (uint64_t)a + 3u * (uint64_t)c + 5u * (uint64_t)d +    \
                       7u * (uint64_t)f + 11u * (uint64_t)g +                 \
                       13u * (uint64_t)h + 17u * (uint64_t)i +                \
                       19u * (uint64_t)k + 23u * (uint32_t)l;                 \
    return ((b - e) * j) + (double)(int64_t)(s >> 12);                        \
  }                                                                           \
  ATTR double h_d10##SUF(double a, double b, double c, double d, double e,    \
                         double f, double g, double h, double i, double j) {  \
    return ((((((((a - b) + c) - d) + e) - f) + g) - h) + i) * j;             \
  }                                                                           \
  ATTR int32_t h_i10##SUF(int32_t a, int32_t b, int32_t c, int32_t d,         \
                          int32_t e, int32_t f, int32_t g, int32_t h,         \
                          int32_t i, int32_t j) {                             \
    return (int32_t)((uint32_t)a + 2u * (uint32_t)b + 3u * (uint32_t)c +      \
                     4u * (uint32_t)d + 5u * (uint32_t)e + 6u * (uint32_t)f + \
                     7u * (uint32_t)g + 8u * (uint32_t)h + 9u * (uint32_t)i + \
                     10u * (uint32_t)j);                                      \
  }                                                                           \
  ATTR void h_void##SUF(int64_t) {}                                           \
  ATTR double h_bump##SUF(int64_t p, double x) {                              \
    double* w = (double*)(uintptr_t)p;                                        \
    *w = *w * 0.5 + x;                                                        \
    return *w;                                                                \
  }                                                                           \
  ATTR double h_clobber##SUF(double x) {                                      \
    vlt_clobber_regs();                                                       \
    return x * 0.5 + 1.0;                                                     \
  }

// Overwrites every register that a callee may change under the ABI
// (vector registers whole: AAPCS64 preserves only the low 64 bits of
// v8-v15), so that a value the JIT wrongly keeps there is destroyed.
inline void vlt_clobber_regs() {
#if defined(__aarch64__)
  asm volatile(
      "movi v0.2d, #0xff00ff00ff00ff00\n movi v1.2d, #0xff00ff00ff00ff00\n"
      "movi v2.2d, #0xff00ff00ff00ff00\n movi v3.2d, #0xff00ff00ff00ff00\n"
      "movi v4.2d, #0xff00ff00ff00ff00\n movi v5.2d, #0xff00ff00ff00ff00\n"
      "movi v6.2d, #0xff00ff00ff00ff00\n movi v7.2d, #0xff00ff00ff00ff00\n"
      "movi v8.2d, #0xff00ff00ff00ff00\n movi v9.2d, #0xff00ff00ff00ff00\n"
      "movi v10.2d, #0xff00ff00ff00ff00\n movi v11.2d, #0xff00ff00ff00ff00\n"
      "movi v12.2d, #0xff00ff00ff00ff00\n movi v13.2d, #0xff00ff00ff00ff00\n"
      "movi v14.2d, #0xff00ff00ff00ff00\n movi v15.2d, #0xff00ff00ff00ff00\n"
      "movi v16.2d, #0xff00ff00ff00ff00\n movi v17.2d, #0xff00ff00ff00ff00\n"
      "movi v18.2d, #0xff00ff00ff00ff00\n movi v19.2d, #0xff00ff00ff00ff00\n"
      "movi v20.2d, #0xff00ff00ff00ff00\n movi v21.2d, #0xff00ff00ff00ff00\n"
      "movi v22.2d, #0xff00ff00ff00ff00\n movi v23.2d, #0xff00ff00ff00ff00\n"
      "movi v24.2d, #0xff00ff00ff00ff00\n movi v25.2d, #0xff00ff00ff00ff00\n"
      "movi v26.2d, #0xff00ff00ff00ff00\n movi v27.2d, #0xff00ff00ff00ff00\n"
      "movi v28.2d, #0xff00ff00ff00ff00\n movi v29.2d, #0xff00ff00ff00ff00\n"
      "movi v30.2d, #0xff00ff00ff00ff00\n movi v31.2d, #0xff00ff00ff00ff00\n"
      "mov x0, #0x5a5a\n mov x1, #0x5a5a\n mov x2, #0x5a5a\n mov x3, #0x5a5a\n"
      "mov x4, #0x5a5a\n mov x5, #0x5a5a\n mov x6, #0x5a5a\n mov x7, #0x5a5a\n"
      "mov x8, #0x5a5a\n mov x9, #0x5a5a\n mov x10, #0x5a5a\n mov x11, "
      "#0x5a5a\n"
      "mov x12, #0x5a5a\n mov x13, #0x5a5a\n mov x14, #0x5a5a\n mov x15, "
      "#0x5a5a\n"
      "mov x16, #0x5a5a\n mov x17, #0x5a5a\n" ::
          : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
            "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
            "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
            "v29", "v30", "v31", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7",
            "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17",
            "memory");
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  asm volatile(
      "pcmpeqd %%xmm0, %%xmm0\n pcmpeqd %%xmm1, %%xmm1\n pcmpeqd %%xmm2, "
      "%%xmm2\n"
      "pcmpeqd %%xmm3, %%xmm3\n pcmpeqd %%xmm4, %%xmm4\n pcmpeqd %%xmm5, "
      "%%xmm5\n"
      "pcmpeqd %%xmm6, %%xmm6\n pcmpeqd %%xmm7, %%xmm7\n pcmpeqd %%xmm8, "
      "%%xmm8\n"
      "pcmpeqd %%xmm9, %%xmm9\n pcmpeqd %%xmm10, %%xmm10\n pcmpeqd %%xmm11, "
      "%%xmm11\n"
      "pcmpeqd %%xmm12, %%xmm12\n pcmpeqd %%xmm13, %%xmm13\n pcmpeqd %%xmm14, "
      "%%xmm14\n"
      "pcmpeqd %%xmm15, %%xmm15\n"
      "mov $0x5a5a, %%rax\n mov $0x5a5a, %%rcx\n mov $0x5a5a, %%rdx\n"
      "mov $0x5a5a, %%rsi\n mov $0x5a5a, %%rdi\n mov $0x5a5a, %%r8\n"
      "mov $0x5a5a, %%r9\n mov $0x5a5a, %%r10\n mov $0x5a5a, %%r11\n" ::
          : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
            "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
            "xmm15", "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10",
            "r11", "memory");
#endif
}

VLT_HELPERS(, )
#if defined(VLT_MS_ABI)
VLT_HELPERS(VLT_MSABI, _ms)
#endif

struct Helper {
  const void* sysv;
  const void* ms;
  Thunk thunk;
  Sig sig;
  bool mem = false;  // reads or writes memory (never a nomem call)
};

inline const std::vector<Helper>& helpers() {
  static const std::vector<Helper> h = [] {
    using T = Type;
    std::vector<Helper> v;
#if defined(VLT_MS_ABI)
#define VLT_H(name, ...)                                                      \
  v.push_back({(const void*)&name, (const void*)&name##_ms, thunk_for<&name>, \
               Sig{__VA_ARGS__}})
#else
#define VLT_H(name, ...)                                                 \
  v.push_back({(const void*)&name, (const void*)&name, thunk_for<&name>, \
               Sig{__VA_ARGS__}})
#endif
    VLT_H(h_dd, T::F64, {T::F64, T::F64});
    VLT_H(h_ll, T::I64, {T::I64, T::I64});
    VLT_H(h_idl, T::I32, {T::I32, T::F64, T::I64});
    VLT_H(h_mix12, T::F64,
          {T::I64, T::F64, T::I64, T::I64, T::F64, T::I64, T::I64, T::I64,
           T::I64, T::F64, T::I64, T::I32});
    VLT_H(h_d10, T::F64,
          {T::F64, T::F64, T::F64, T::F64, T::F64, T::F64, T::F64, T::F64,
           T::F64, T::F64});
    VLT_H(h_i10, T::I32,
          {T::I32, T::I32, T::I32, T::I32, T::I32, T::I32, T::I32, T::I32,
           T::I32, T::I32});
    VLT_H(h_void, T::Void, {T::I64});
    VLT_H(h_clobber, T::F64, {T::F64});
    // h_bump(p, x): *p = *p * 0.5 + x, for p an f64 word of out (gen_call
    // makes it apart from the others).
    VLT_H(h_bump, T::F64, {T::I64, T::F64});
    v.back().mem = true;
#undef VLT_H
    return v;
  }();
  return h;
}

inline InterpOptions helper_thunks() {
  InterpOptions o;
  for (const Helper& h : helpers()) {
    o.thunks.push_back({h.sysv, h.thunk});
    o.thunks.push_back({h.ms, h.thunk});
  }
  o.max_steps = 50000000;
  return o;
}

// Input words: f64 specials and random doubles, then integers.
inline Buffers fuzz_buffers(Rng& r) {
  static const uint64_t fs[] = {0,
                                0x8000000000000000ull,
                                0x3FF0000000000000ull,
                                0xBFF0000000000000ull,
                                0x3FE0000000000000ull,
                                0xBFE0000000000000ull,
                                0x4004000000000000ull,
                                0x7FF0000000000000ull,
                                0xFFF0000000000000ull,
                                0x7FF8000000000000ull,
                                0x0000000000000001ull,
                                0x800FFFFFFFFFFFFFull,
                                0x7FEFFFFFFFFFFFFFull,
                                0x43E0000000000000ull,
                                0x41E0000000000000ull,
                                0x3FDFFFFFFFFFFFFFull};
  static const uint64_t is[] = {0,
                                1,
                                2,
                                3,
                                0xFFFFFFFFull,
                                0x7FFFFFFFull,
                                0x80000000ull,
                                0x8000000000000000ull,
                                0x7FFFFFFFFFFFFFFFull,
                                ~0ull,
                                63,
                                64,
                                31,
                                32};
  Buffers b;
  b.in.resize(128);
  for (int i = 0; i < 64; ++i) {
    const uint32_t k = r.below(4);
    if (k == 0)
      b.in[(size_t)i] = fs[r.below(sizeof fs / 8)];
    else {
      double d =
          ((double)(int64_t)(r.next() >> 11) / 9007199254740992.0 - 0.5) *
          (k == 1   ? 4.0
           : k == 2 ? 1e6
                    : 1e-300);
      std::memcpy(&b.in[(size_t)i], &d, 8);
    }
  }
  for (int i = 0; i < 64; ++i)
    b.in[64 + (size_t)i] =
        r.coin(50) ? is[r.below(sizeof is / 8)] : r.next() >> (r.below(4) * 16);
  b.out.assign(256, 0xA5A5A5A5A5A5A5A5ull);
  b.out_is_f64.assign(256, 0);
  for (int i = 0; i < 128; ++i) b.out_is_f64[(size_t)i] = 1;
  return b;
}

// (i64 in, i64 out) followed by 16 scalars: 9 integers and 9 doubles in
// all, so that i64, i32 (4-byte slots under Apple64) and f64 arguments
// land on the stack under SysV, Win64 and AAPCS64.
inline std::vector<Type> wide_sig() {
  const Type F = Type::F64, I = Type::I32, L = Type::I64;
  return {L, L, F, I, F, L, F, I, F, L, F, I, F, F, L, F, I, F};
}
// Values for wide_sig()'s extra arguments (i32 values zero-extended).
inline std::vector<uint64_t> wide_args(Rng& r) {
  static const double fs[] = {0.0,   -0.0,    1.5,   -2.25,
                              1e300, -1e-300, 3.0e9, 0.5};
  std::vector<uint64_t> v;
  const std::vector<Type> ts = wide_sig();
  for (size_t i = 2; i < ts.size(); ++i) {
    if (ts[i] == Type::F64) {
      uint64_t b;
      std::memcpy(&b, &fs[r.below(8)], 8);
      v.push_back(b);
    } else if (ts[i] == Type::I32) {
      v.push_back(r.next() & 0xFFFFFFFFull);
    } else {
      v.push_back(r.coin(50) ? r.next() : r.below(100));
    }
  }
  return v;
}

class FuzzGen {
 public:
  FuzzGen(uint64_t seed, Builder& b, bool ms)
      : r_(seed), b_(b), ms_(ms), W_(b.lanes()) {}

  void program() {
    in_ = b_.arg(0);
    out_ = b_.arg(1);
    in_i_ = b_.add(in_, b_.ci64(64 * 8));
    // A second pointer into out's f64 words (the same alias class).
    out2_off_ = (int)r_.below(8);
    out2_ = b_.add(out_, b_.ci64(8 * (int64_t)out2_off_));
    // Allocas, fully initialized (f64 words and integer words apart).
    af_ = b_.alloca_(64, 16);
    ai_ = b_.alloca_(64, 16);
    for (int k = 0; k < 8; ++k) {
      b_.store(b_.cf64(0.25 * k - 1.0), af_, 8 * k);
      b_.store(b_.ci64(k * 1000003 - 7), ai_, 8 * k);
    }
    // Further arguments (wide_sig()) join the pools; several arrive on
    // the stack under every calling convention.
    for (int i = 2; i < (int)b_.fn().sig.args.size(); ++i)
      P(b_.type(b_.arg(i))).push_back(b_.arg(i));
    budget_ = 20 + (int)r_.below(r_.coin(10) ? 400 : 120);
    if (r_.coin(15)) pressure();
    region(0);
    finish();
  }

 private:
  Rng r_;
  Builder& b_;
  bool ms_;
  int W_;
  Value in_, out_, in_i_, af_, ai_, out2_;
  int out2_off_ = 0;  // out2_ is out_ + 8 * out2_off_
  static constexpr uint8_t kIn = 1, kOutF = 2, kOutI = 3;
  // The tag of an access to region `cls`: usually the true one, sometimes
  // none (class 0 may alias anything; movable alone).
  MemTag tag(uint8_t cls) {
    MemTag t;
    if (r_.coin(85)) {
      t.alias = cls;
      t.readonly = cls == kIn;
    }
    t.movable = r_.coin(85);
    return t;
  }
  std::vector<Value> pool_[kNumTypes];
  int budget_ = 0;
  int fslot_ = 0, islot_ = 0;

  std::vector<Value>& P(Type t) { return pool_[(int)t]; }
  void push(Value v) { P(b_.type(v)).push_back(v); }

  // Random draws are sequenced (argument order is unspecified, and a seed
  // must give one program on every compiler).
  Value ld(Type t, Value base, int disp, uint8_t cls) {
    const MemTag g = tag(cls);
    return b_.load(t, base, disp, g);
  }
  Value ld_f() {
    const int d = 8 * (int)r_.below(64);
    return ld(Type::F64, in_, d, kIn);
  }
  Value ld_i() {
    const int d = 8 * (int)r_.below(64);
    return ld(Type::I64, in_i_, d, kIn);
  }
  void st(Value v, Value base, int disp, uint8_t cls) {
    MemTag g = tag(cls);
    g.readonly = false;
    b_.store(v, base, disp, g);
  }
  Value seed(Type t) {
    switch (t) {
      case Type::I32:
        if (r_.coin(50)) {
          const int d = 4 * (int)r_.below(128);
          return ld(Type::I32, in_i_, d, kIn);
        }
        return b_.ci32((int32_t)r_.next());
      case Type::I64:
        return r_.coin(70) ? ld_i()
                           : b_.ci64((int64_t)(r_.next() >> r_.below(64)));
      case Type::F64:
        return r_.coin(70) ? ld_f()
                           : b_.cf64((double)(int)r_.below(9) * 0.75 - 3.0);
      case Type::F64V:
        if (r_.coin(70)) {
          const int d = 8 * (int)r_.below(64 - W_ + 1);
          return ld(Type::F64V, in_, d, kIn);
        }
        return b_.splat(pick(Type::F64));
      case Type::I64V:
        if (r_.coin(70)) {
          const int d = 8 * (int)r_.below(64 - W_ + 1);
          return ld(Type::I64V, in_i_, d, kIn);
        }
        return b_.splat(pick(Type::I64));
      default:
        return b_.cmp(fcond(), pick(Type::F64V), pick(Type::F64V));
    }
  }
  Value pick(Type t) {
    std::vector<Value>& p = P(t);
    if (p.empty() || r_.coin(8)) {
      Value v = seed(t);
      p.push_back(v);
      return v;
    }
    // Prefer recent values, sometimes reach far back (long live ranges).
    const size_t n = p.size();
    const Value x = r_.coin(70)
                        ? p[n - 1 - r_.below((uint32_t)std::min<size_t>(n, 6))]
                        : p[r_.below((uint32_t)n)];
    if (!r_.coin(25)) return x;
    // A temporary used only here: it dies at its use, so the allocator
    // may give the result its register (operand/result aliasing).
    switch (t) {
      case Type::F64:
      case Type::F64V:
        return b_.neg(x);
      case Type::MV:
        return b_.bxor(x, p[r_.below((uint32_t)n)]);
      default:
        return b_.add(x, x);
    }
  }
  Cond fcond() {
    static const Cond fc[] = {Cond::Eq, Cond::Ne, Cond::Lt,  Cond::Le,
                              Cond::Gt, Cond::Ge, Cond::Ord, Cond::Uno};
    return fc[r_.below(8)];
  }
  Type rand_type() {
    static const Type ts[] = {Type::I32,  Type::I64,  Type::F64, Type::F64,
                              Type::F64V, Type::I64V, Type::MV};
    return ts[r_.below(7)];
  }
  // A cleaned f64: NaN becomes 0.0 (its payload is unspecified).
  Value clean(Value x) {
    if (b_.type(x) == Type::F64)
      return b_.select(b_.cmp(Cond::Eq, x, x), x, b_.cf64(0.0));
    Value z = b_.splat(b_.cf64(0.0));
    return b_.vselect(b_.cmp(Cond::Eq, x, x), x, z);
  }

  void op() {
    --budget_;
    const uint32_t k = r_.below(100);
    if (k < 30) return binary();
    if (k < 40) return unary();
    if (k < 45) {
      const Type t = r_.coin(50) ? Type::F64 : Type::F64V;
      return push(b_.fma(pick(t), pick(t), pick(t), (FmaKind)r_.below(4)));
    }
    if (k < 53) return compare();
    if (k < 58) {
      const Type t = rand_type();
      if (is_vector(t) && r_.coin(60))
        return push(b_.vselect(pick(Type::MV), pick(t), pick(t)));
      return push(b_.select(pick(Type::I32), pick(t), pick(t)));
    }
    if (k < 66) return convert();
    if (k < 74) return memory();
    if (k < 84) return vector();
    if (k < 90) return call();
    return push(seed(rand_type()));
  }
  void binary() {
    static const Op ops[] = {Op::Add, Op::Sub, Op::Mul, Op::Div,  Op::And,
                             Op::Or,  Op::Xor, Op::Shl, Op::Lshr, Op::Ashr};
    for (int tries = 0; tries < 8; ++tries) {
      const Op op = ops[r_.below(10)];
      const Type t = rand_type();
      if (!op_legal(op, t)) continue;
      Value a = pick(t);
      Value b = (t == Type::I64V && (op == Op::Shl || op == Op::Lshr))
                    ? b_.ci64((int64_t)r_.below(70))
                    : pick(t);
      Value v;
      switch (op) {
        case Op::Add:
          v = b_.add(a, b);
          break;
        case Op::Sub:
          v = b_.sub(a, b);
          break;
        case Op::Mul:
          v = b_.mul(a, b);
          break;
        case Op::Div:
          v = b_.div(a, b);
          break;
        case Op::And:
          v = b_.band(a, b);
          break;
        case Op::Or:
          v = b_.bor(a, b);
          break;
        case Op::Xor:
          v = b_.bxor(a, b);
          break;
        case Op::Shl:
          v = b_.shl(a, b);
          break;
        case Op::Lshr:
          v = b_.lshr(a, b);
          break;
        default:
          v = b_.ashr(a, b);
          break;
      }
      return push(v);
    }
  }
  void unary() {
    const uint32_t k = r_.below(9);
    if (k == 0) {
      const Type t = r_.coin(50) ? Type::I32 : Type::I64;
      return push(b_.neg(pick(t)));
    }
    const Type t = r_.coin(60) ? Type::F64 : Type::F64V;
    Value a = pick(t);
    switch (k) {
      case 1:
        return push(b_.neg(a));
      case 2:
        return push(b_.abs(a));
      case 3:
        return push(b_.sqrt(a));
      case 4:
        return push(b_.floor(a));
      case 5:
        return push(b_.ceil(a));
      case 6:
        return push(b_.trunc(a));
      case 7:
        return push(b_.round(a));
      default:
        return push(b_.round_even(a));
    }
  }
  void compare() {
    const uint32_t k = r_.below(4);
    if (k == 0)
      return push(b_.cmp((Cond)r_.below(10), pick(Type::I32), pick(Type::I32)));
    if (k == 1)
      return push(b_.cmp((Cond)r_.below(10), pick(Type::I64), pick(Type::I64)));
    const Cond c = fcond();
    if (k == 2) return push(b_.cmp(c, pick(Type::F64), pick(Type::F64)));
    return push(b_.cmp(c, pick(Type::F64V), pick(Type::F64V)));
  }
  void convert() {
    switch (r_.below(11)) {
      case 0:
        return push(b_.sext(pick(Type::I32)));
      case 1:
        return push(b_.zext(pick(Type::I32)));
      case 2:
        return push(b_.narrow(pick(Type::I64)));
      case 3:
        return push(b_.i32_to_f64(pick(Type::I32)));
      case 4:
        return push(b_.i64_to_f64(pick(Type::I64)));
      case 5:
        return push(b_.f64_to_i32(pick(Type::F64)));
      case 6:
        return push(b_.f64_to_i64(pick(Type::F64)));
      case 7:
        return push(b_.bitcast(clean(pick(Type::F64)), Type::I64));
      case 8:
        return push(b_.bitcast(pick(Type::I64), Type::F64));
      case 9:
        return push(b_.bitcast(clean(pick(Type::F64V)), Type::I64V));
      default:
        return push(r_.coin(50) ? b_.bitcast(pick(Type::I64V), Type::F64V)
                                : b_.bitcast(pick(Type::MV), Type::I64V));
    }
  }
  // An index in [0, n) (n a power of two) computed from a live value.
  Value bounded(int n) { return b_.band(pick(Type::I64), b_.ci64(n - 1)); }
  // An f64 word of out that loops keep coming back to: in [96, 128), which
  // store_out leaves alone, so that a lost update shows in the result.
  int hot_word() { return 96 + (int)r_.below(4) * 8 + (int)r_.below(2); }
  // full: the true tag always (promo_loop), else as tag() draws it.
  void rmw_hot(bool full = false) {
    const int d = 8 * hot_word();
    const MemTag g{kOutF, false, true};
    const Value x =
        full ? b_.load(Type::F64, out_, d, g) : ld(Type::F64, out_, d, kOutF);
    const Value y = b_.add(x, pick(Type::F64));
    if (full)
      b_.store(y, out_, d, g);
    else
      st(y, out_, d, kOutF);
  }
  // if (a < b) h_bump(hot word) in a cold arm: a call in a loop that
  // promotion must store around.
  void cold_bump() {
    // Operands first: pick() may make new values, which the arm would not
    // let reach the join.
    const Value a = pick(Type::I64);
    const Value c = b_.cmp(Cond::Lt, a, pick(Type::I64));
    const Value x = pick(Type::F64);
    const int d = 8 * hot_word();
    const Block arm = b_.block(), join = b_.block();
    b_.set_cold(arm);
    b_.br_cond(c, arm, {}, join, {});
    b_.set_block(arm);
    const Helper& h = helpers().back();
    b_.call(ms_ ? h.ms : h.sysv, h.sig, {b_.add(out_, b_.ci64(d)), x});
    b_.br(join, {});
    b_.set_block(join);
  }
  void memory() {
    const uint32_t k = r_.below(24);
    switch (k) {
      case 0: {  // f64 / f64v, [base + idx << 3]
        const Type t = r_.coin(50) ? Type::F64 : Type::F64V;
        const Value i = bounded(32);
        const MemTag g = tag(kIn);
        return push(b_.load_idx(t, in_, i, 3, g));
      }
      case 1: {  // i32, [base + idx << 2]
        const Value i = bounded(64);
        const MemTag g = tag(kIn);
        return push(b_.load_idx(Type::I32, in_i_, i, 2, g));
      }
      case 2: {  // i64 / i64v, [base + byte offset], scale 1
        const Type t = r_.coin(50) ? Type::I64 : Type::I64V;
        const Value i = b_.shl(bounded(32), b_.ci64(3));
        const MemTag g = tag(kIn);
        return push(b_.load_idx(t, in_i_, i, 0, g));
      }
      case 3: {  // stores to out by computed index
        const Type t = r_.coin(50) ? Type::F64 : Type::F64V;
        const Value v = pick(t), i = bounded(64);
        MemTag g = tag(kOutF);
        b_.store_idx(v, out_, i, 3, g);
        return;
      }
      case 4: {
        const Type t = r_.coin(50) ? Type::I64 : Type::I32;
        const Value v = pick(t), i = bounded(64);
        const Value base = b_.add(out_, b_.ci64(128 * 8));
        MemTag g = tag(kOutI);
        b_.store_idx(v, base, i, 3, g);
        return;
      }
      case 5: {  // alloca round trips
        const int slot = (int)r_.below(8 - W_ + 1);
        if (r_.coin(50))
          b_.store(r_.coin(50) ? pick(Type::F64) : pick(Type::F64V), af_,
                   8 * slot);
        else
          b_.store(r_.coin(50) ? pick(Type::I64) : pick(Type::I64V), ai_,
                   8 * slot);
        return;
      }
      case 6: {
        const int slot = (int)r_.below(8 - W_ + 1);
        switch (r_.below(4)) {
          case 0:
            return push(b_.load(Type::F64, af_, 8 * slot));
          case 1:
            return push(b_.load(Type::F64V, af_, 8 * slot));
          case 2:
            return push(b_.load(Type::I64, ai_, 8 * slot));
          default:
            return push(b_.load(Type::I64V, ai_, 8 * slot));
        }
      }
      case 7: {  // a computed (non-constant) base
        const Value base = b_.add(in_, b_.shl(bounded(16), b_.ci64(3)));
        return push(ld(Type::F64, base, 8, kIn));
      }
      case 8: {  // out's f64 words read back
        if (r_.coin(30)) {
          const Value i = bounded(64);
          const MemTag g = tag(kOutF);
          return push(b_.load_idx(Type::F64, out_, i, 3, g));
        }
        const bool vec = r_.coin(30);
        const int d = vec ? (int)r_.below(128 - W_ + 1) : hot_word();
        return push(ld(vec ? Type::F64V : Type::F64, out_, 8 * d, kOutF));
      }
      case 9: {  // out's integer words read back
        const Type t = r_.coin(50) ? Type::I64 : Type::I32;
        const int d = 8 * (128 + (int)r_.below(128));
        return push(ld(t, out_, d, kOutI));
      }
      case 10:
      case 11:  // word += x: what promotion keeps in a register
        return rmw_hot();
      case 12: {  // the same words through a second base
        const int d = 8 * (int)r_.below(120);
        if (r_.coin(50)) return push(ld(Type::F64, out2_, d, kOutF));
        st(pick(Type::F64), out2_, d, kOutF);
        return;
      }
      case 13:
      case 14:
      case 15: {  // a call that writes an f64 word of out, often read after
        const int d = 8 * hot_word();
        const bool before = r_.coin(50);
        if (before) push(ld(Type::F64, out_, d, kOutF));
        const Value x = pick(Type::F64);
        const Helper& h = helpers().back();
        const Value w = b_.add(out_, b_.ci64(d));
        push(b_.call(ms_ ? h.ms : h.sysv, h.sig, {w, x}));
        if (r_.coin(60)) {
          const bool use_out = r_.coin(70);
          const bool use_d = r_.coin(70);
          push(ld(Type::F64, use_out ? out_ : out2_,
                  use_d ? (use_out ? d : d - 8 * out2_off_) : 0, kOutF));
        }
        return;
      }
      case 16:
      case 17: {  // load, a store that may hit the word, load again
        const int w = out2_off_ + (int)r_.below(8);
        push(ld(Type::F64, out_, 8 * w, kOutF));
        const Value v = pick(Type::F64);
        switch (r_.below(3)) {
          case 0:
            st(v, out2_, 8 * (w - out2_off_), kOutF);
            break;
          case 1: {
            const Value i = b_.band(pick(Type::I64), b_.ci64(15));
            const MemTag g = tag(kOutF);
            b_.store_idx(v, out_, i, 3, g);
            break;
          }
          default:
            b_.store(v, out_, 8 * w);  // untagged
            break;
        }
        push(ld(Type::F64, out_, 8 * w, kOutF));
        return;
      }
      case 20: {  // narrow loads from in_i_
        const bool is8 = r_.coin(50);
        const MemTag g = tag(kIn);
        if (r_.coin(50)) {
          const int d = (is8 ? 1 : 2) * (int)r_.below(256);
          return push(is8 ? b_.load8z(in_i_, d, g) : b_.load16z(in_i_, d, g));
        }
        const int s = (int)r_.below(4);
        const Value i = bounded(64);
        return push(is8 ? b_.load8z_idx(in_i_, i, s, g)
                        : b_.load16z_idx(in_i_, i, s, g));
      }
      case 21: {  // narrow stores to out's integer half
        const bool is8 = r_.coin(50);
        const Value v = pick(Type::I32);
        const Value base = b_.add(out_, b_.ci64(128 * 8));
        MemTag g = tag(kOutI);
        g.readonly = false;
        if (r_.coin(50)) {
          const int d = (is8 ? 1 : 2) * (int)r_.below(256);
          if (is8)
            b_.store8(v, base, d, g);
          else
            b_.store16(v, base, d, g);
        } else {
          const int s = (int)r_.below(4);
          const Value i = bounded(64);
          if (is8)
            b_.store8_idx(v, base, i, s, g);
          else
            b_.store16_idx(v, base, i, s, g);
        }
        return;
      }
      case 22: {  // narrow loads from ai_
        if (r_.coin(50)) return push(b_.load8z(ai_, (int)r_.below(64)));
        return push(b_.load16z(ai_, 2 * (int)r_.below(32)));
      }
      case 23: {  // narrow stores to ai_
        const Value v = pick(Type::I32);
        if (r_.coin(50))
          b_.store8(v, ai_, (int)r_.below(64));
        else
          b_.store16(v, ai_, 2 * (int)r_.below(32));
        return;
      }
      default:
        store_out(pick(rand_type()));
        return;
    }
  }
  void vector() {
    switch (r_.below(8)) {
      case 0:
        return push(b_.splat(pick(r_.coin(50) ? Type::F64 : Type::I64)));
      case 1: {
        const Type t = r_.coin(50) ? Type::F64V : Type::I64V;
        return push(b_.extract(pick(t), (int)r_.below((uint32_t)W_)));
      }
      case 2: {
        const bool f = r_.coin(50);
        return push(b_.insert(pick(f ? Type::F64V : Type::I64V),
                              pick(f ? Type::F64 : Type::I64),
                              (int)r_.below((uint32_t)W_)));
      }
      case 3:
        return push(b_.hadd(pick(Type::F64V)));
      case 4:
        return push(b_.any(pick(Type::MV)));
      case 5:
        return push(b_.all(pick(Type::MV)));
      case 6:
        return push(b_.movemask(pick(Type::MV)));
      default:
        return push(r_.coin(50) ? b_.band(pick(Type::MV), pick(Type::MV))
                                : b_.bxor(pick(Type::MV), pick(Type::MV)));
    }
  }
  void call() {
    const std::vector<Helper>& hs = helpers();
    // The helpers that touch no memory (h_bump is the last).
    const Helper& h = hs[r_.below((uint32_t)hs.size() - 1)];
    std::vector<Value> args;
    for (Type t : h.sig.args) args.push_back(pick(t));
    const bool nomem = !h.mem && r_.coin(50);
    Value v = b_.call(ms_ ? h.ms : h.sysv, h.sig, args, nomem);
    if (h.sig.ret != Type::Void) push(v);
  }
  void store_out(Value v) {
    const Type t = b_.type(v);
    if (t == Type::F64) {
      st(v, out_, 8 * (fslot_++ % 96), kOutF);
    } else if (t == Type::F64V) {
      fslot_ = (fslot_ + W_ - 1) / W_ * W_;
      st(v, out_, 8 * (fslot_ % 96), kOutF);
      fslot_ += W_;
    } else if (t == Type::I32 || t == Type::I64) {
      st(v, out_, 8 * (128 + islot_++ % 128), kOutI);
    } else {
      if (t == Type::MV) v = b_.bitcast(v, Type::I64V);
      islot_ = (islot_ + W_ - 1) / W_ * W_;
      st(v, out_, 8 * (128 + islot_ % 128), kOutI);
      islot_ += W_;
    }
  }
  // Many values live at once: they all reach the final stores.
  void pressure() {
    const int n = 24 + (int)r_.below(30);
    for (int i = 0; i < n; ++i) push(r_.coin(50) ? ld_f() : ld_i());
    for (int i = 0; i < 6; ++i) {
      const int d = 8 * (int)r_.below(64 - W_ + 1);
      push(ld(Type::F64V, in_, d, kIn));
    }
  }

  void region(int depth) {
    const int n = 3 + (int)r_.below(12);
    for (int i = 0; i < n && budget_ > 0; ++i) {
      const uint32_t k = r_.below(100);
      if (depth < 3 && k < 8)
        diamond(depth);
      else if (depth < 3 && k < 15)
        loop(depth, r_.coin(50));
      else if (depth < 3 && k < 17)
        promo_loop(depth);
      else if (k < 19 && int_ret())
        trap();
      else
        op();
    }
  }
  bool int_ret() const {
    const Type t = b_.fn().sig.ret;
    return t == Type::I32 || t == Type::I64;
  }
  // A cold exit, often on a compare that only it reads (which the backends
  // fuse into the branch), sometimes on one that later ops read as well.
  void trap() {
    --budget_;
    Value c;
    switch (r_.below(4)) {
      case 0:
        c = b_.cmp((Cond)r_.below(10), pick(Type::I64), pick(Type::I64));
        break;
      case 1:
        c = b_.cmp(fcond(), pick(Type::F64), pick(Type::F64));
        break;
      case 2:
        c = b_.cmp((Cond)r_.below(10), pick(Type::I32), pick(Type::I32));
        break;
      default:
        c = pick(Type::I32);
        break;
    }
    if (r_.coin(20)) push(c);
    const int32_t code =
        r_.coin(50) ? (int32_t)r_.below(4) : (int32_t)(uint32_t)r_.next();
    // Sometimes a word stored before the exit and again after it: the
    // first store is not dead, as the exit hands memory back.
    const bool around = r_.coin(30);
    const int d = 8 * hot_word();
    if (around) st(pick(Type::F64), out_, d, kOutF);
    b_.trap_if(c, code);
    if (around) st(pick(Type::F64), out_, d, kOutF);
  }
  std::vector<Type> merge_types() {
    std::vector<Type> ts;
    const int k = (int)r_.below(5);
    for (int i = 0; i < k; ++i) ts.push_back(rand_type());
    return ts;
  }
  std::vector<Value> picks(const std::vector<Type>& ts) {
    std::vector<Value> v;
    for (Type t : ts) v.push_back(pick(t));
    return v;
  }
  void diamond(int depth) {
    Value c = r_.coin(70)
                  ? b_.cmp((Cond)r_.below(6), pick(Type::I64), pick(Type::I64))
                  : pick(Type::I32);
    const std::vector<Type> mt = merge_types();
    // Arms sometimes take parameters of their own (BrCond edge arguments).
    const std::vector<Type> at =
        r_.coin(30) ? merge_types() : std::vector<Type>{};
    Block bt = b_.block(at), bf = b_.block(at), bm = b_.block(mt);
    // Cold arms are laid out after the hot code (and so is the merge when
    // both are cold).
    if (r_.coin(25)) b_.set_cold(bt);
    if (r_.coin(15)) b_.set_cold(bf);
    b_.br_cond(c, bt, picks(at), bf, picks(at));
    std::vector<Value> saved[kNumTypes];
    for (int i = 0; i < kNumTypes; ++i) saved[i] = pool_[i];
    for (Block arm : {bt, bf}) {
      for (int i = 0; i < kNumTypes; ++i) pool_[i] = saved[i];
      b_.set_block(arm);
      for (size_t i = 0; i < at.size(); ++i) push(b_.param(arm, (int)i));
      region(depth + 1);
      b_.br(bm, picks(mt));
    }
    for (int i = 0; i < kNumTypes; ++i) pool_[i] = saved[i];
    b_.set_block(bm);
    for (size_t i = 0; i < mt.size(); ++i) push(b_.param(bm, (int)i));
  }
  void loop(int depth, bool top_tested) {
    Value trip = r_.coin(50) ? b_.ci64((int64_t)r_.below(5))
                             : b_.band(pick(Type::I64), b_.ci64(3));
    const std::vector<Type> ct = merge_types();
    std::vector<Type> ht = {Type::I64};
    ht.insert(ht.end(), ct.begin(), ct.end());
    std::vector<Value> init = {b_.ci64(0)};
    for (Value v : picks(ct)) init.push_back(v);
    std::vector<Value> saved[kNumTypes];
    for (int i = 0; i < kNumTypes; ++i) saved[i] = pool_[i];
    Block exit = b_.block(ct);
    Block head;  // dominates the exit: code after the loop may read its
                 // parameters (compile() then passes them out)
    if (top_tested) {
      head = b_.block(ht);
      Block body = b_.block();
      if (r_.coin(10)) b_.set_cold(body);
      if (r_.coin(10)) b_.set_cold(exit);
      b_.br(head, init);
      b_.set_block(head);
      Value i = b_.param(head, 0);
      std::vector<Value> cs;
      for (size_t k = 0; k < ct.size(); ++k)
        cs.push_back(b_.param(head, (int)k + 1));
      b_.br_cond(b_.cmp(Cond::Lt, i, trip), body, {}, exit, cs);
      b_.set_block(body);
      for (Value v : cs) push(v);
      if (r_.coin(50)) rmw_hot();
      if (r_.coin(25)) cold_bump();
      region(depth + 1);
      std::vector<Value> next = {b_.add(i, b_.ci64(1))};
      for (Value v : picks(ct)) next.push_back(v);
      b_.br(head, next);
    } else {
      // do { ... } while (++i < trip): BrCond with arguments on both edges.
      Block body = b_.block(ht);
      head = body;
      b_.br(body, init);
      b_.set_block(body);
      Value i = b_.param(body, 0);
      for (size_t k = 0; k < ct.size(); ++k) push(b_.param(body, (int)k + 1));
      if (r_.coin(50)) rmw_hot();
      if (r_.coin(25)) cold_bump();
      region(depth + 1);
      Value i2 = b_.add(i, b_.ci64(1));
      std::vector<Value> next = {i2};
      std::vector<Value> vals = picks(ct);
      next.insert(next.end(), vals.begin(), vals.end());
      b_.br_cond(b_.cmp(Cond::Lt, i2, trip), body, next, exit, picks(ct));
    }
    for (int i = 0; i < kNumTypes; ++i) pool_[i] = saved[i];
    b_.set_block(exit);
    for (size_t k = 0; k < ct.size(); ++k) push(b_.param(exit, (int)k));
    if (r_.coin(50))
      for (size_t k = 0; k < ht.size(); ++k) push(b_.param(head, (int)k));
  }
  // A loop whose memory accesses all carry their true tags, so that
  // promotion takes its words: updates of hot words (also in one arm of a
  // diamond, which merges two values), traps, cold calls that write a hot
  // word, nested loops of the same kind.
  void promo_loop(int depth) {
    --budget_;
    const Value trip = r_.coin(50) ? b_.ci64((int64_t)r_.below(5))
                                   : b_.band(pick(Type::I64), b_.ci64(3));
    std::vector<Value> saved[kNumTypes];
    for (int i = 0; i < kNumTypes; ++i) saved[i] = pool_[i];
    // exit(x): reached from the header and from early exits in the body,
    // each edge with an argument.
    const Block head = b_.block({Type::I64}), body = b_.block(),
                exit = b_.block({Type::F64});
    const Value x0 = pick(Type::F64);
    b_.br(head, {b_.ci64(0)});
    b_.set_block(head);
    const Value i = b_.param(head, 0);
    b_.br_cond(b_.cmp(Cond::Lt, i, trip), body, {}, exit, {x0});
    b_.set_block(body);
    const int n = 1 + (int)r_.below(5);
    for (int k = 0; k < n; ++k) {
      switch (r_.below(10)) {
        case 0:
        case 1:
          rmw_hot(true);
          break;
        case 2:
          if (int_ret()) trap();
          break;
        case 3:
          cold_bump();
          break;
        case 4: {  // the word updated in one arm only
          const Value c = b_.cmp(Cond::Lt, pick(Type::I64), pick(Type::I64));
          const Value x = pick(Type::F64);
          const int d = 8 * hot_word();
          const Block t = b_.block(), j = b_.block();
          b_.br_cond(c, t, {}, j, {});
          b_.set_block(t);
          const Value w = b_.load(Type::F64, out_, d, {kOutF, false, true});
          b_.store(b_.mul(w, x), out_, d, {kOutF, false, true});
          b_.br(j, {});
          b_.set_block(j);
          break;
        }
        case 5:
          if (depth < 3) promo_loop(depth + 1);
          break;
        case 6:
          push(b_.load(Type::F64, in_, 8 * (int)r_.below(64),
                       {kIn, true, true}));
          break;
        case 7: {  // an irreducible cycle: A and B both entered from here
          const Value c = b_.cmp(Cond::Lt, pick(Type::I64), pick(Type::I64));
          const Value x = pick(Type::F64);
          const int d = 8 * hot_word();
          // The store is not always movable: then the word may not be
          // written back where no store ran.
          const MemTag st_tag{kOutF, false, r_.coin(70)};
          const Block a = b_.block({Type::I64}), bb = b_.block({Type::I64}),
                      j = b_.block();
          b_.br_cond(c, a, {b_.ci64(0)}, bb, {b_.ci64(0)});
          b_.set_block(a);
          const Value ja = b_.param(a, 0);
          const Value w = b_.load(Type::F64, out_, d, {kOutF, false, true});
          b_.store(b_.fma(w, b_.cf64(0.5), x), out_, d, st_tag);
          b_.br(bb, {b_.add(ja, b_.ci64(1))});
          b_.set_block(bb);
          const Value jb = b_.param(bb, 0);
          b_.br_cond(b_.cmp(Cond::Lt, jb, b_.ci64(2)), a, {jb}, j, {});
          b_.set_block(j);
          break;
        }
        case 8: {  // an early exit with an argument
          const Value c = b_.cmp(Cond::Lt, pick(Type::I64), pick(Type::I64));
          const Block cont = b_.block();
          b_.br_cond(c, exit, {pick(Type::F64)}, cont, {});
          b_.set_block(cont);
          break;
        }
        default:
          push(b_.add(pick(Type::F64), pick(Type::F64)));
          break;
      }
    }
    b_.br(head, {b_.add(i, b_.ci64(1))});
    for (int k = 0; k < kNumTypes; ++k) pool_[k] = saved[k];
    b_.set_block(exit);
    push(b_.param(exit, 0));
    if (r_.coin(50)) push(ld(Type::F64, out_, 8 * hot_word(), kOutF));
  }
  void finish() {
    // Store a sample of everything live (all of it for small pools).
    for (int t = 1; t < kNumTypes; ++t) {
      std::vector<Value> p = pool_[t];
      const size_t keep = std::min<size_t>(p.size(), 48);
      for (size_t i = 0; i < keep; ++i) store_out(p[p.size() - 1 - i]);
    }
    const Type rt = b_.fn().sig.ret;
    if (rt == Type::Void)
      b_.ret();
    else
      b_.ret(pick(rt));
  }
};

}  // namespace vlt

#endif
