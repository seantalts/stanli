// Test harness: runs a Function in the interpreter and natively on every
// target that this machine can execute, and compares the results.
//
// Test functions have the signature (i64 in, i64 out) -> i32/i64/f64/void:
// they read inputs from `in` and write results to `out`. Win64 targets run
// on x86-64 Linux/macOS through ms_abi function pointers.
#ifndef VECLIFT_TESTS_HARNESS_HPP
#define VECLIFT_TESTS_HARNESS_HPP

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"
#include "veclift/interp.hpp"
#include "veclift/ir.hpp"
#include "../src/regalloc.hpp"
#include "abi_call.hpp"

namespace vlt {

using namespace veclift;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_WIN32)
#define VLT_MS_ABI 1
#define VLT_MSABI __attribute__((ms_abi))
#else
#define VLT_MSABI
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

// A build configured with VECLIFT_TEST_NATIVE on must run native code,
// which needs the checking trampoline.
#if defined(VECLIFT_TEST_NATIVE) && !defined(VLT_HAVE_CALL_CHECKED)
#error "VECLIFT_TEST_NATIVE: abi_call.hpp has no trampoline for this compiler"
#endif

// The targets this machine runs, for functions with `lanes` lanes (none
// in a build configured without native tests: only the interpreter runs
// then).
inline std::vector<Target> runnable_targets(int lanes) {
  std::vector<Target> all;
#if !defined(VLT_HAVE_CALL_CHECKED) || !defined(VECLIFT_TEST_NATIVE)
  (void)lanes;
  return all;
#endif
#if defined(__aarch64__)
  all.push_back(Target::a64_neon(Target::host_abi()));
#elif defined(__x86_64__)
  for (Abi abi : {Abi::SysV, Abi::Win64}) {
    all.push_back(Target::x64_sse2(abi));
    all.push_back(Target::x64_sse41(abi));
    all.push_back(Target::x64_avx2(abi));
    all.push_back(Target::x64_avx512(abi));
  }
#endif
  std::vector<Target> out;
  for (const Target& t : all)
    if (t.lanes == lanes && host_can_run(t)) {
#if !defined(VLT_MS_ABI)
      if (t.abi != Target::host_abi()) continue;
#endif
      out.push_back(t);
    }
  return out;
}

// Prints one line about native runs and returns the failures: 1 when the
// build should run native code (VECLIFT_TEST_NATIVE), some case had a
// target to run on (`expected`), and no case ran natively.
inline int native_report(const char* who, int runs, bool expected = true) {
#ifdef VECLIFT_TEST_NATIVE
  if (expected && runs == 0) {
    std::printf(
        "%s native: FAILED: configured to run native code, but no "
        "case ran on a native target\n",
        who);
    return 1;
  }
#else
  (void)expected;
  if (runs == 0)
    std::printf("%s native: off (configured without native tests)\n", who);
#endif
  return 0;
}

inline uint64_t canon(uint64_t b) {
  // NaN payloads and signs are unspecified: compare every NaN as one value.
  return ((b >> 52) & 0x7FF) == 0x7FF && (b & 0xFFFFFFFFFFFFFull)
             ? 0x7FF8000000000000ull
             : b;
}

// Runs code with arguments of signature sig through the ABI-checking
// trampoline; returns the result bits.
inline bool run_code(const Code& code, const Sig& sig,
                     const std::vector<uint64_t>& args, uint64_t* out,
                     std::string* err, uint64_t salt) {
  ExecMem m;
  if (!install(code, m, err)) return false;
  const bool ok =
      call_checked(code.target, m.mem, sig.args, args, sig.ret, out, err, salt);
  release(m);
  return ok;
}

struct Buffers {
  std::vector<uint64_t> in, out;
  // Which out words hold f64 bits (compared modulo NaN payload).
  std::vector<uint8_t> out_is_f64;
};

// Builds the function under test. ms: call targets must be the ms_abi
// variants (a Win64 target on a non-Windows host).
using BuildFn = std::function<void(Builder&, bool ms)>;

// Called by differential() for each function with W = 2, with the
// interpreter's result (wasm_node.hpp runs it as WebAssembly under Node).
using WasmHook = std::function<void(
    const Function& fn, const Buffers& buf, const std::vector<uint64_t>& extra,
    uint64_t ref, const std::vector<uint64_t>& ref_out,
    const std::string& what)>;
inline WasmHook& wasm_hook() {
  static WasmHook h;
  return h;
}

inline bool build_fn(Function& fn, const BuildFn& body, const Sig& sig,
                     int lanes, bool ms) {
  Builder b(fn, lanes, sig);
  body(b, ms);
  return true;
}

// Batches compiled Code blobs into page-rounded executable slabs via
// veclift::install_batch() to avoid one mmap/mprotect/munmap per variant.
// Preserves exact per-entry checking and error attribution on flush().
struct ExecBatch {
  static constexpr size_t kMaxCodes = 256;
  static constexpr size_t kMaxBytes = 4u << 20;

  struct Entry {
    Sig sig;
    std::vector<uint64_t> args;
    std::vector<uint64_t> in_orig;
    std::vector<uint64_t> init_out;
    std::vector<uint64_t> ref_out;
    std::vector<uint8_t> out_is_f64;
    uint64_t ref = 0;
    uint64_t salt = 0;
    uint64_t group_id = 0;
    std::string what;
    std::string target_name;
    int opt = 0;
    int* runs = nullptr;
    std::vector<std::string>* names = nullptr;
  };

  std::vector<Code> codes;
  std::vector<Entry> entries;
  size_t total_bytes = 0;
  std::set<uint64_t> failed_groups;
  int total_bad = 0;

  void add(Code code, Entry entry) {
    total_bytes += code.bytes.size();
    codes.push_back(std::move(code));
    entries.push_back(std::move(entry));
    if (codes.size() >= kMaxCodes || total_bytes >= kMaxBytes) flush();
  }

  void check_result(size_t k, bool ok_run, uint64_t r,
                    const std::vector<uint64_t>& in2,
                    const std::vector<uint64_t>& out2,
                    const std::string& err) {
    Entry& e = entries[k];
    if (!ok_run) {
      std::printf("%s [%s opt=%d]: run failed: %s\n", e.what.c_str(),
                  e.target_name.c_str(), e.opt, err.c_str());
      ++total_bad;
      failed_groups.insert(e.group_id);
      return;
    }
    if (e.runs) ++*e.runs;
    if (e.names) {
      bool seen = false;
      for (const std::string& n : *e.names) seen |= n == e.target_name;
      if (!seen) e.names->push_back(e.target_name);
    }
    const Type rt = e.sig.ret;
    bool ok = true;
    if (rt == Type::F64)
      ok &= canon(r) == canon(e.ref);
    else if (rt == Type::I32)
      ok &= (uint32_t)r == (uint32_t)e.ref;
    else if (rt == Type::I64)
      ok &= r == e.ref;
    int first_bad = -1;
    for (size_t i = 0; i < out2.size(); ++i) {
      const bool fl = i < e.out_is_f64.size() && e.out_is_f64[i];
      const bool eq =
          fl ? canon(out2[i]) == canon(e.ref_out[i]) : out2[i] == e.ref_out[i];
      if (!eq && first_bad < 0) first_bad = (int)i;
      ok &= eq;
    }
    ok &= in2 == e.in_orig;  // inputs are read-only by convention
    if (!ok) {
      if (total_bad < 30) {
        std::printf("%s [%s opt=%d]: MISMATCH ret native=%016" PRIx64
                    " interp=%016" PRIx64,
                    e.what.c_str(), e.target_name.c_str(), e.opt, r, e.ref);
        if (first_bad >= 0)
          std::printf(" out[%d] native=%016" PRIx64 " interp=%016" PRIx64,
                      first_bad, out2[(size_t)first_bad],
                      e.ref_out[(size_t)first_bad]);
        std::printf("\n");
      }
      ++total_bad;
      failed_groups.insert(e.group_id);
    }
  }

  void flush() {
    if (codes.empty()) return;
    ExecMem slab;
    std::vector<size_t> offs;
    std::string err;
    const bool batch_ok =
        install_batch(codes.data(), codes.size(), slab, offs, &err);
    for (size_t k = 0; k < codes.size(); ++k) {
      Entry& e = entries[k];
      std::vector<uint64_t> in2 = e.in_orig, out2 = e.init_out;
      // Use caller-provided args[0..1] only to preserve extra args at [2..].
      std::vector<uint64_t> args = e.args;
      args[0] = (uint64_t)(uintptr_t)in2.data();
      args[1] = (uint64_t)(uintptr_t)out2.data();
      uint64_t r = 0;
      bool ok_run = false;
      std::string rerr;
      if (batch_ok) {
        void* fn_ptr = static_cast<uint8_t*>(slab.mem) + offs[k];
        ok_run = call_checked(codes[k].target, fn_ptr, e.sig.args, args,
                              e.sig.ret, &r, &rerr, e.salt);
      } else {
        ok_run = run_code(codes[k], e.sig, args, &r, &rerr, e.salt);
      }
      check_result(k, ok_run, r, in2, out2, rerr);
    }
    if (batch_ok) release(slab);
    codes.clear();
    entries.clear();
    total_bytes = 0;
  }
};

// Interpreter vs every runnable target: optimizer off, on, and on with
// two register-allocation stress seeds (or the subset given by opt_modes).
// sig starts with (i64 in, i64 out); extra holds the values of any further
// arguments. Returns the number of immediate mismatches/compile failures.
inline int differential(const BuildFn& body, const Sig& sig, int lanes,
                        const Buffers& buf, const InterpOptions& iopt,
                        const std::string& what, int* runs = nullptr,
                        std::vector<std::string>* names = nullptr,
                        const std::vector<uint64_t>& extra = {},
                        const std::vector<int>& opt_modes = {0, 1, 2, 3},
                        ExecBatch* batch = nullptr, uint64_t group_id = 0) {
  std::string err;
  Function fn;
  build_fn(fn, body, sig, lanes, false);
  if (!verify(fn, &err)) {
    std::printf("%s: verify failed: %s\n%s", what.c_str(), err.c_str(),
                dump(fn).c_str());
    return 1;
  }
  std::vector<uint64_t> in = buf.in, ref_out = buf.out;
  auto argv = [&](std::vector<uint64_t>& i, std::vector<uint64_t>& o) {
    std::vector<uint64_t> a = {(uint64_t)(uintptr_t)i.data(),
                               (uint64_t)(uintptr_t)o.data()};
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
  };
  std::vector<uint64_t> args = argv(in, ref_out);
  uint64_t ref = 0;
  if (!interp(fn, fn.lanes, args.data(), &ref, &err, iopt)) {
    std::printf("%s: interp failed: %s\n", what.c_str(), err.c_str());
    return 1;
  }
  if (lanes == 2 && wasm_hook())
    wasm_hook()(fn, buf, extra, ref, ref_out, what);
  // The optimizer must not change the interpreter's answer either, and
  // nor may close_loops, which compile() runs before allocation (at every
  // W: this is the only check of W = 8).
  {
    Function f2 = fn;
    optimize(f2);
    if (!verify(f2, &err)) {
      std::printf("%s: optimized IR fails verify: %s\n%s", what.c_str(),
                  err.c_str(), dump(f2).c_str());
      return 1;
    }
    close_loops(f2);
    if (!verify(f2, &err)) {
      std::printf("%s: IR after close_loops fails verify: %s\n%s", what.c_str(),
                  err.c_str(), dump(f2).c_str());
      return 1;
    }
    std::vector<uint64_t> in3 = buf.in, out3 = buf.out;
    std::vector<uint64_t> a3 = argv(in3, out3);
    uint64_t r3 = 0;
    bool same = interp(f2, f2.lanes, a3.data(), &r3, &err, iopt);
    const Type rt0 = fn.sig.ret;
    same = same && (rt0 == Type::F64   ? canon(r3) == canon(ref)
                    : rt0 == Type::I32 ? (uint32_t)r3 == (uint32_t)ref
                    : rt0 == Type::I64 ? r3 == ref
                                       : true);
    for (size_t i = 0; same && i < out3.size(); ++i) {
      const bool fl = i < buf.out_is_f64.size() && buf.out_is_f64[i];
      same = fl ? canon(out3[i]) == canon(ref_out[i]) : out3[i] == ref_out[i];
    }
    if (!same) {
      std::printf(
          "%s: the optimizer or close_loops changed the interpreter's "
          "result\n",
          what.c_str());
      return 1;
    }
  }
  ExecBatch local_batch;
  ExecBatch& dst_batch = batch ? *batch : local_batch;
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
    for (int o : opt_modes) {
      CompileOptions co;
      co.optimize = o >= 1;
      if (o >= 2)
        co.regalloc_stress =
            mix64((uint64_t)o * 0x51ED + std::hash<std::string>()(what));
      co.far_branches = o == 3;
      co.loop_align = o == 2 ? 64 : -1;
      co.verify_each = true;
      Code code;
      if (!compile(f, t, code, &err, co)) {
        std::printf("%s [%s opt=%d]: compile failed: %s\n", what.c_str(),
                    t.name(), o, err.c_str());
        ++bad;
        continue;
      }
      ExecBatch::Entry e;
      e.sig = sig;
      e.args = argv(in, ref_out);
      e.in_orig = buf.in;
      e.init_out = buf.out;
      e.ref_out = ref_out;
      e.out_is_f64 = buf.out_is_f64;
      e.ref = ref;
      e.salt = (uint64_t)o + 7 * (uint64_t)bad;
      e.group_id = group_id;
      e.what = what;
      e.target_name = t.name();
      e.opt = o;
      e.runs = runs;
      e.names = names;
      dst_batch.add(std::move(code), std::move(e));
    }
  }
  if (!batch) {
    local_batch.flush();
    bad += local_batch.total_bad;
  }
  return bad;
}

}  // namespace vlt

#endif
