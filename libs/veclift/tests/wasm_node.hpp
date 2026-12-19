// WebAssembly under Node: differential() hands each W = 2 function to this
// queue (harness.hpp's wasm_hook), which compiles it with compile_wasm in
// three variants (optimizer off, on, and on through the dispatch loop),
// runs the modules in batches in one Node process (wasm_run.cjs), and
// compares each result with the interpreter's, as differential() compares
// native code. The helpers that programs call (fuzz_gen.hpp) and the Fma
// builtin run as JavaScript behind a function table.
//
// Node comes from $VECLIFT_NODE, else the node that CMake found
// (VECLIFT_NODE_DEFAULT). A build configured with VECLIFT_TEST_WASM on
// (the macro VECLIFT_TEST_WASM) must run the modules: wasm_report() fails
// when it ran none. A build configured without it runs none, and fails
// when $VECLIFT_NODE asks for them.
#ifndef VECLIFT_TESTS_WASM_NODE_HPP
#define VECLIFT_TESTS_WASM_NODE_HPP

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

#include "fuzz_gen.hpp"
#include "veclift/wasm.hpp"

namespace vlt {

struct WasmVariant {
  std::string name;
  std::vector<uint8_t> module;
  uint32_t frame = 0;
};
struct WasmCase {
  std::string what;
  Sig sig;
  std::vector<uint64_t> extra, in, out, ref_out;
  std::vector<uint8_t> out_is_f64;
  uint64_t ref = 0;
  std::vector<WasmVariant> variants;
};
struct WasmState {
  bool on = false;
  std::string node, runner, dir, tag;
  std::vector<WasmCase> cases;
  int programs = 0, runs = 0, fails = 0, batches = 0, declined = 0;
};
inline WasmState& wasm_state() {
  static WasmState s;
  return s;
}

// Call targets of single tests, which wasm_run.cjs implements by name.
struct WasmExtra {
  const void* fn;
  std::string name;
  Sig sig;
};
inline std::vector<WasmExtra>& wasm_extras() {
  static std::vector<WasmExtra> v;
  return v;
}

// The table: fuzz_gen.hpp's helpers in order, then wasm_builtins(), then
// wasm_extras().
inline uint32_t wasm_table_index(const void* p, void*) {
  const std::vector<Helper>& hs = helpers();
  for (size_t k = 0; k < hs.size(); ++k)
    if (hs[k].sysv == p) return (uint32_t)k;
  const std::vector<WasmBuiltin> bs = wasm_builtins();
  for (size_t k = 0; k < bs.size(); ++k)
    if (bs[k].fn == p) return (uint32_t)(hs.size() + k);
  const std::vector<WasmExtra>& xs = wasm_extras();
  for (size_t k = 0; k < xs.size(); ++k)
    if (xs[k].fn == p) return (uint32_t)(hs.size() + bs.size() + k);
  return 0xFFFFFFFFu;  // out of the table: a trap, reported as a failure
}

namespace wasm_detail {
inline void put32(std::string& s, uint32_t v) {
  for (int i = 0; i < 4; ++i) s.push_back((char)(v >> (8 * i)));
}
inline void put64(std::string& s, uint64_t v) {
  for (int i = 0; i < 8; ++i) s.push_back((char)(v >> (8 * i)));
}
inline void put_sig(std::string& s, const Sig& g) {
  put32(s, (uint32_t)g.args.size());
  for (Type t : g.args) s.push_back((char)t);
  s.push_back((char)g.ret);
  put32(s, g.ptr_args);
  s.push_back((char)g.ptr_ret);
}
struct Reader {
  const std::string& s;
  size_t p = 0;
  bool ok = true;
  uint8_t u8() {
    if (p + 1 > s.size()) return ok = false, 0;
    return (uint8_t)s[p++];
  }
  uint32_t u32() {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)u8() << (8 * i);
    return v;
  }
  uint64_t u64() {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)u8() << (8 * i);
    return v;
  }
};
}  // namespace wasm_detail

// Runs the queued cases in Node and compares; returns the mismatches.
inline int wasm_flush() {
  using namespace wasm_detail;
  WasmState& st = wasm_state();
  if (!st.on || st.cases.empty()) return 0;
  ++st.batches;
  // The batch: helper signatures (by name), then the cases.
  std::string b;
  put32(b, 0x4D4A5731u);  // "1WJM"
  const std::vector<Helper>& hs = helpers();
  const std::vector<WasmBuiltin> bs = wasm_builtins();
  static const char* names[] = {"h_dd",    "h_ll",      "h_idl",
                                "h_mix12", "h_d10",     "h_i10",
                                "h_void",  "h_clobber", "h_bump"};
  const std::vector<WasmExtra>& xs = wasm_extras();
  put32(b, (uint32_t)(hs.size() + bs.size() + xs.size()));
  for (size_t k = 0; k < hs.size(); ++k) {
    const std::string n = k < sizeof names / sizeof *names ? names[k] : "?";
    put32(b, (uint32_t)n.size());
    b += n;
    put_sig(b, hs[k].sig);
  }
  for (const WasmBuiltin& w : bs) {
    const std::string n = w.name;
    put32(b, (uint32_t)n.size());
    b += n;
    put_sig(b, w.sig);
  }
  for (const WasmExtra& x : xs) {
    put32(b, (uint32_t)x.name.size());
    b += x.name;
    put_sig(b, x.sig);
  }
  put32(b, (uint32_t)st.cases.size());
  for (const WasmCase& c : st.cases) {
    put_sig(b, c.sig);
    put32(b, (uint32_t)c.extra.size());
    for (uint64_t x : c.extra) put64(b, x);
    put32(b, (uint32_t)c.in.size());
    for (uint64_t x : c.in) put64(b, x);
    put32(b, (uint32_t)c.out.size());
    for (uint64_t x : c.out) put64(b, x);
    put32(b, (uint32_t)c.variants.size());
    for (const WasmVariant& v : c.variants) {
      put32(b, v.frame);
      put32(b, (uint32_t)v.module.size());
      b.append((const char*)v.module.data(), v.module.size());
    }
  }
  const std::string in_path = st.dir + "/" + st.tag + ".batch";
  const std::string out_path = st.dir + "/" + st.tag + ".result";
  {
    std::ofstream f(in_path, std::ios::binary);
    f.write(b.data(), (std::streamsize)b.size());
  }
  std::remove(out_path.c_str());
  std::string cmd = "\"" + st.node + "\" \"" + st.runner + "\" \"" + in_path +
                    "\" \"" + out_path + "\"";
#ifdef _WIN32
  cmd = "\"" + cmd + "\"";  // cmd.exe strips the outer pair
#endif
  const int rc = std::system(cmd.c_str());
  std::string r;
  {
    std::ifstream f(out_path, std::ios::binary);
    r.assign(std::istreambuf_iterator<char>(f),
             std::istreambuf_iterator<char>());
  }
  std::remove(in_path.c_str());
  std::remove(out_path.c_str());
  int bad = 0;
  if (rc != 0 || r.empty()) {
    std::printf("wasm: node failed (exit %d) on a batch of %zu cases\n", rc,
                st.cases.size());
    bad = (int)st.cases.size();
    st.fails += bad;
    st.cases.clear();
    return bad;
  }
  Reader rd{r};
  for (const WasmCase& c : st.cases) {
    const uint32_t nv = rd.u32();
    for (uint32_t k = 0; k < nv && rd.ok; ++k) {
      const std::string label =
          c.what + " [wasm " +
          (k < c.variants.size() ? c.variants[k].name : std::string("?")) + "]";
      const uint8_t status = rd.u8();
      if (status != 0) {
        const uint32_t n = rd.u32();
        std::string msg;
        for (uint32_t i = 0; i < n; ++i) msg.push_back((char)rd.u8());
        if (bad < 5) std::printf("%s: %s\n", label.c_str(), msg.c_str());
        ++bad;
        continue;
      }
      const uint64_t ret = rd.u64();
      const uint32_t no = rd.u32();
      std::vector<uint64_t> out(no);
      for (uint32_t i = 0; i < no; ++i) out[i] = rd.u64();
      ++st.runs;
      bool ok = no == c.ref_out.size();
      const Type rt = c.sig.ret;
      if (rt == Type::F64)
        ok &= canon(ret) == canon(c.ref);
      else if (rt == Type::I32)
        ok &= (uint32_t)ret == (uint32_t)c.ref;
      else if (rt == Type::I64)
        ok &= ret == c.ref;
      int first = -1;
      for (size_t i = 0; ok && i < out.size(); ++i) {
        const bool fl = i < c.out_is_f64.size() && c.out_is_f64[i];
        const bool eq =
            fl ? canon(out[i]) == canon(c.ref_out[i]) : out[i] == c.ref_out[i];
        if (!eq) {
          first = (int)i;
          ok = false;
        }
      }
      if (!ok) {
        if (bad < 5) {
          std::printf("%s: MISMATCH ret wasm=%016" PRIx64 " interp=%016" PRIx64,
                      label.c_str(), ret, c.ref);
          if (first >= 0)
            std::printf(" out[%d] wasm=%016" PRIx64 " interp=%016" PRIx64,
                        first, out[(size_t)first], c.ref_out[(size_t)first]);
          std::printf("\n");
        }
        ++bad;
      }
    }
  }
  if (!rd.ok) {
    std::printf("wasm: truncated results from node\n");
    ++bad;
  }
  st.fails += bad;
  st.cases.clear();
  return bad;
}

// Turns the queue on when Node is found. The batch files go to the
// current directory, named after `who` and the clock so that test
// processes running at once never share one.
inline void wasm_enable(const std::string& who) {
  WasmState& st = wasm_state();
  st.tag = "veclift_wasm_" + who + "_" +
           std::to_string((unsigned long long)std::chrono::steady_clock::now()
                              .time_since_epoch()
                              .count());
  const char* env = std::getenv("VECLIFT_NODE");
#ifdef VECLIFT_NODE_DEFAULT
  st.node = env && *env ? env : VECLIFT_NODE_DEFAULT;
#else
  st.node = env && *env ? env : "";
#endif
#ifdef VECLIFT_WASM_RUNNER
  st.runner = VECLIFT_WASM_RUNNER;
#endif
  st.dir = ".";
  st.on = !st.node.empty() && !st.runner.empty();
  if (!st.on) return;
  wasm_hook() = [](const Function& fn, const Buffers& buf,
                   const std::vector<uint64_t>& extra, uint64_t ref,
                   const std::vector<uint64_t>& ref_out,
                   const std::string& what) {
    WasmState& s = wasm_state();
    WasmCase c;
    c.what = what;
    c.sig = fn.sig;
    c.extra = extra;
    c.in = buf.in;
    c.out = buf.out;
    c.out_is_f64 = buf.out_is_f64;
    c.ref = ref;
    c.ref_out = ref_out;
    for (int k = 0; k < 3; ++k) {
      WasmOptions o;
      o.optimize = k >= 1;
      o.force_dispatch = k == 2;
      o.table_index = &wasm_table_index;
      WasmModule m;
      std::string err;
      WasmVariant v;
      v.name = k == 0 ? "opt=0" : k == 1 ? "opt=1" : "dispatch";
      if (!compile_wasm({{&fn, "f"}}, o, m, &err)) {
        // A body over the engines' size limit is refused by design.
        const bool big =
            err.find("over the WebAssembly limit") != std::string::npos;
        std::printf("%s [wasm %s]: %s: %s\n", what.c_str(), v.name.c_str(),
                    big ? "declined" : "compile failed", err.c_str());
        ++(big ? s.declined : s.fails);
        continue;
      }
      v.module = std::move(m.bytes);
      v.frame = m.frame_bytes[0];
      c.variants.push_back(std::move(v));
    }
    ++s.programs;
    s.cases.push_back(std::move(c));
    if (s.cases.size() >= 1500) wasm_flush();
  };
}

// Flushes and prints one line; returns the failures. A build that should
// run WebAssembly and ran none although some W = 2 program was queued
// (`expected`) fails, as does one that $VECLIFT_NODE asks to run it but
// that was configured without it.
inline int wasm_report(const char* who, bool expected = true) {
  WasmState& st = wasm_state();
  if (!st.on) {
#ifdef VECLIFT_TEST_WASM
    std::printf(
        "%s wasm: FAILED: configured to run WebAssembly under Node, "
        "but no node is set\n",
        who);
    return 1;
#else
    const char* env = std::getenv("VECLIFT_NODE");
    if (env && *env) {
      std::printf(
          "%s wasm: FAILED: VECLIFT_NODE is set, but this build was "
          "configured without WebAssembly tests (configure with "
          "VECLIFT_TEST_WASM=ON)\n",
          who);
      return 1;
    }
    std::printf("%s wasm: off (configured without Node)\n", who);
    return 0;
#endif
  }
  wasm_flush();
  std::printf(
      "%s wasm: %d programs, %d runs in node (%d batches), %d over the "
      "size limit; %d failed\n",
      who, st.programs, st.runs, st.batches, st.declined, st.fails);
  if (expected && st.runs == 0) {
    std::printf("%s wasm: FAILED: no module ran\n", who);
    return st.fails + 1;
  }
  return st.fails;
}

}  // namespace vlt

#endif
