// Test harness: runs a Function in the interpreter and natively on every
// target that this machine can execute, and compares the results.
//
// Test functions have the signature (i64 in, i64 out) -> i32/i64/f64/void:
// they read inputs from `in` and write results to `out`. Win64 targets run
// on x86-64 Linux/macOS through ms_abi function pointers.
#ifndef MICROJIT_TESTS_HARNESS_HPP
#define MICROJIT_TESTS_HARNESS_HPP

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "microjit/codegen.hpp"
#include "microjit/exec.hpp"
#include "microjit/interp.hpp"
#include "microjit/ir.hpp"

namespace mjt {

using namespace microjit;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define MJT_MS_ABI 1
#define MJT_MSABI __attribute__((ms_abi))
#else
#define MJT_MSABI
#endif

// Splitmix64: the same stream on every platform and standard library.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)(next() % n); }
  bool coin(uint32_t pct) { return below(100) < pct; }
};

// The targets this machine runs, for functions with `lanes` lanes.
inline std::vector<Target> runnable_targets(int lanes) {
  std::vector<Target> all;
#if defined(__aarch64__)
  all.push_back(Target::a64_neon(Target::host_abi()));
#elif defined(__x86_64__)
  for (Abi abi : {Abi::SysV, Abi::Win64}) {
    all.push_back(Target::x64_sse2(abi));
    all.push_back(Target::x64_sse41(abi));
    all.push_back(Target::x64_avx2(abi));
  }
#endif
  std::vector<Target> out;
  for (const Target& t : all)
    if (t.lanes == lanes && host_can_run(t)) {
#if !defined(MJT_MS_ABI)
      if (t.abi != Target::host_abi()) continue;
#endif
      out.push_back(t);
    }
  return out;
}

inline uint64_t canon(uint64_t b) {
  // NaN payloads and signs are unspecified: compare every NaN as one value.
  return ((b >> 52) & 0x7FF) == 0x7FF && (b & 0xFFFFFFFFFFFFFull)
             ? 0x7FF8000000000000ull
             : b;
}

// Runs code compiled for t with (a0, a1); returns the result bits.
inline bool run_code(const Code& code, Type ret, uint64_t a0, uint64_t a1,
                     uint64_t* out, std::string* err) {
  ExecMem m;
  if (!install(code, m, err)) return false;
  const bool ms = code.target.abi == Abi::Win64 && Target::host_abi() != Abi::Win64;
  uint64_t r = 0;
#if defined(MJT_MS_ABI)
  if (ms) {
    switch (ret) {
      case Type::F64: {
        double d = entry_as<double(MJT_MSABI*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
        std::memcpy(&r, &d, 8);
        break;
      }
      case Type::I32:
        r = (uint64_t)(int64_t)entry_as<int32_t(MJT_MSABI*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
        break;
      case Type::Void:
        entry_as<void(MJT_MSABI*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
        break;
      default:
        r = (uint64_t)entry_as<int64_t(MJT_MSABI*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
    }
    release(m);
    *out = r;
    return true;
  }
#else
  (void)ms;
#endif
  switch (ret) {
    case Type::F64: {
      double d = entry_as<double (*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
      std::memcpy(&r, &d, 8);
      break;
    }
    case Type::I32:
      r = (uint64_t)(int64_t)entry_as<int32_t (*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
      break;
    case Type::Void:
      entry_as<void (*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
      break;
    default:
      r = (uint64_t)entry_as<int64_t (*)(int64_t, int64_t)>(m)((int64_t)a0, (int64_t)a1);
  }
  release(m);
  *out = r;
  return true;
}

struct Buffers {
  std::vector<uint64_t> in, out;
  // Which out words hold f64 bits (compared modulo NaN payload).
  std::vector<uint8_t> out_is_f64;
};

// Builds the function under test. ms: call targets must be the ms_abi
// variants (a Win64 target on a non-Windows host).
using BuildFn = std::function<void(Builder&, bool ms)>;

inline bool build_fn(Function& fn, const BuildFn& body, const Sig& sig,
                     int lanes, bool ms) {
  Builder b(fn, lanes, sig);
  body(b, ms);
  return true;
}

// Interpreter vs every runnable target (optimizer on and off). Returns
// the number of mismatches; prints the first few.
inline int differential(const BuildFn& body, const Sig& sig, int lanes,
                        const Buffers& buf, const InterpOptions& iopt,
                        const std::string& what, int* runs = nullptr,
                        std::vector<std::string>* names = nullptr) {
  std::string err;
  Function fn;
  build_fn(fn, body, sig, lanes, false);
  if (!verify(fn, &err)) {
    std::printf("%s: verify failed: %s\n%s", what.c_str(), err.c_str(), dump(fn).c_str());
    return 1;
  }
  std::vector<uint64_t> in = buf.in, ref_out = buf.out;
  uint64_t args[2] = {(uint64_t)(uintptr_t)in.data(), (uint64_t)(uintptr_t)ref_out.data()};
  uint64_t ref = 0;
  if (!interp(fn, fn.lanes, args, &ref, &err, iopt)) {
    std::printf("%s: interp failed: %s\n", what.c_str(), err.c_str());
    return 1;
  }
  // The optimizer must not change the interpreter's answer either.
  {
    Function f2 = fn;
    optimize(f2);
    if (!verify(f2, &err)) {
      std::printf("%s: optimized IR fails verify: %s\n%s", what.c_str(), err.c_str(),
                  dump(f2).c_str());
      return 1;
    }
    std::vector<uint64_t> in3 = buf.in, out3 = buf.out;
    uint64_t a3[2] = {(uint64_t)(uintptr_t)in3.data(), (uint64_t)(uintptr_t)out3.data()};
    uint64_t r3 = 0;
    bool same = interp(f2, f2.lanes, a3, &r3, &err, iopt);
    const Type rt0 = fn.sig.ret;
    same = same && (rt0 == Type::F64 ? canon(r3) == canon(ref)
                    : rt0 == Type::I32 ? (uint32_t)r3 == (uint32_t)ref
                    : rt0 == Type::I64 ? r3 == ref : true);
    for (size_t i = 0; same && i < out3.size(); ++i) {
      const bool fl = i < buf.out_is_f64.size() && buf.out_is_f64[i];
      same = fl ? canon(out3[i]) == canon(ref_out[i]) : out3[i] == ref_out[i];
    }
    if (!same) {
      std::printf("%s: the optimizer changed the interpreter's result\n", what.c_str());
      return 1;
    }
  }
  const Type rt = fn.sig.ret;
  int bad = 0;
  Function fn_ms;
  bool have_ms = false;
  for (const Target& t : runnable_targets(lanes)) {
    const bool ms = t.abi == Abi::Win64 && Target::host_abi() != Abi::Win64;
    if (ms && !have_ms) {
      build_fn(fn_ms, body, sig, lanes, true);
      have_ms = true;
    }
    const Function& f = ms ? fn_ms : fn;
    for (int o = 0; o < 2; ++o) {
      CompileOptions co;
      co.optimize = o == 1;
      Code code;
      if (!compile(f, t, code, &err, co)) {
        std::printf("%s [%s opt=%d]: compile failed: %s\n", what.c_str(), t.name(), o, err.c_str());
        ++bad;
        continue;
      }
      std::vector<uint64_t> in2 = buf.in, out2 = buf.out;
      uint64_t r = 0;
      if (!run_code(code, rt, (uint64_t)(uintptr_t)in2.data(), (uint64_t)(uintptr_t)out2.data(), &r, &err)) {
        std::printf("%s [%s]: run failed: %s\n", what.c_str(), t.name(), err.c_str());
        ++bad;
        continue;
      }
      if (runs) ++*runs;
      if (names) {
        bool seen = false;
        for (const std::string& n : *names) seen |= n == t.name();
        if (!seen) names->push_back(t.name());
      }
      bool ok = true;
      if (rt == Type::F64) ok &= canon(r) == canon(ref);
      else if (rt == Type::I32) ok &= (uint32_t)r == (uint32_t)ref;
      else if (rt == Type::I64) ok &= r == ref;
      int first_bad = -1;
      for (size_t i = 0; i < out2.size(); ++i) {
        const bool fl = i < buf.out_is_f64.size() && buf.out_is_f64[i];
        const bool eq = fl ? canon(out2[i]) == canon(ref_out[i]) : out2[i] == ref_out[i];
        if (!eq && first_bad < 0) first_bad = (int)i;
        ok &= eq;
      }
      ok &= in2 == in;  // inputs are read-only by convention
      if (!ok) {
        if (bad < 3) {
          std::printf("%s [%s opt=%d]: MISMATCH ret native=%016" PRIx64 " interp=%016" PRIx64,
                      what.c_str(), t.name(), o, r, ref);
          if (first_bad >= 0)
            std::printf(" out[%d] native=%016" PRIx64 " interp=%016" PRIx64, first_bad,
                        out2[(size_t)first_bad], ref_out[(size_t)first_bad]);
          std::printf("\n");
        }
        ++bad;
      }
    }
  }
  return bad;
}

}  // namespace mjt

#endif
