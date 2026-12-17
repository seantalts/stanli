// JitRunner: StanLIR modules compiled by rust/stanli_jit, with the
// interpreter as the fallback. See stanlir_jit_runner.hpp.
#include <stanli/stanlir_jit_runner.hpp>
#ifdef STANLI_HAS_CPP_JIT
#include "jit_microjit.hpp"
#endif

#include <stanli/message_sink.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef STANLI_HAS_JIT
#include <stanli_jit_exec.h>
#elif defined(__EMSCRIPTEN__)
#include <emscripten/em_js.h>
#include <stanli/stanlir_wasm_emit.hpp>
#endif

#if defined(__EMSCRIPTEN__)
// The WebAssembly JIT runs in both Emscripten builds: the browser build,
// which is a main module, and the webR runtime, which is a side module that
// webR's main module loads with dlopen. The JavaScript below must work in
// both. The loader evaluates a side module's EM_JS bodies inside the main
// module's JavaScript, so they can name only what every main module defines
// (Module, wasmMemory, wasmTable). The C helpers that the emitted module
// imports are hidden in the side module, so they reach JavaScript as
// function pointers, that is, as indices into the shared function table.
//
// The two builds install the JavaScript differently. The browser build
// declares each hook with EM_JS, which Emscripten compiles into stanli.js at
// link time. A side module's EM_JS bodies are different: webR's loader
// installs them with eval() inside dlopen, and a page whose
// Content-Security-Policy omits 'unsafe-eval' makes eval throw. dyn.load()
// would then fail, and the interpreter could not run either. So in the side
// module each hook is a function pointer, null until the first JIT probe.
// The probe evaluates the bodies once, behind a guard that turns a
// JavaScript exception into "no JIT" (see install_wasm_jit_hooks below).
//
// STANLI_JIT_JS(ret, name, sig, (params), { body }) declares one hook. sig
// is the Emscripten signature of the function pointer that the side module
// calls through: i is int32_t or a pointer, d is double, v is void.
#ifdef STANLI_WASM_SIDE
#define STANLI_JIT_JS(ret, name, sig, params, ...) \
  static ret(*name) params = nullptr;              \
  static constexpr const char name##_sig[] = sig;  \
  static constexpr const char name##_src[] = #params "<::>" #__VA_ARGS__;
#else
// EM_JS declarations must live at global scope so Emscripten links all
// __em_js__* symbols cleanly.
#define STANLI_JIT_JS(ret, name, sig, params, ...) \
  EM_JS(ret, name, params, __VA_ARGS__)
#endif
// clang-format off: the bodies are JavaScript, which clang-format breaks.
STANLI_JIT_JS(int32_t, stanli_wasm_jit_probe, "i", (), {
  if (typeof Module._stanliWasmJitAvail === "number") {
    return Module._stanliWasmJitAvail;
  }
  // A host without the JS API, or a main module that does not expose its
  // memory and function table, cannot run an emitted module: interpret.
  if (typeof WebAssembly !== "object" ||
      typeof WebAssembly.Module !== "function" ||
      typeof WebAssembly.validate !== "function" ||
      typeof wasmMemory === "undefined" ||
      !(wasmMemory instanceof WebAssembly.Memory) ||
      typeof wasmTable === "undefined" ||
      !(wasmTable instanceof WebAssembly.Table)) {
    Module._stanliWasmJitAvail = 0;
    Module._stanliWasmSimd128 = 0;
    return 0;
  }
  // Minimal valid SIMD128 probe: () -> v128 { v128.const 0; end }
  // Code section payload = 22 (0x16) bytes, function body = 20 (0x14) bytes.
  var simdProbe = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x16, 0x01, 0x14, 0x00,
    0xfd, 0x0c,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0x0b
  ]);
  try {
    Module._stanliWasmSimd128 = WebAssembly.validate(simdProbe) ? 1 : 0;
    Module._stanliWasmJitAvail = 1;
  } catch (e) {
    Module._stanliWasmSimd128 = 0;
    Module._stanliWasmJitAvail = 0;
  }
  return Module._stanliWasmJitAvail;
});

STANLI_JIT_JS(int32_t, stanli_wasm_jit_has_simd128, "i", (), {
  if (typeof Module._stanliWasmSimd128 !== "number") {
    return 0;
  }
  return Module._stanliWasmSimd128;
});

STANLI_JIT_JS(int32_t, stanli_wasm_jit_instantiate, "iiii",
      (const uint8_t* ptr, int32_t len, const uint32_t* helpers), {
  try {
    var bytes = new Uint8Array(wasmMemory.buffer).slice(ptr, ptr + len);
    // A test or a developer can see each generated module (wasm-dis it).
    if (typeof Module.onStanliJitModule === "function")
      Module.onStanliJitModule(bytes);
    // The order of wasm_jit_helpers() below.
    var names = [
      "math_unary", "math_ternary", "table_value", "table_pullback",
      "binary_value", "binary_pullback", "ternary_pullback", "call_kernel",
      "block_unary", "block_binary", "tape_grow", "message", "check_index",
      "dot_value", "dot_pullback", "cast_i32_fail", "tape_underflow"
    ];
    var env = { memory: wasmMemory };
    var fns = new Uint32Array(wasmMemory.buffer, helpers, names.length);
    for (var i = 0; i < names.length; ++i) {
      var fn = wasmTable.get(fns[i]);
      if (typeof fn !== "function") return -1;
      env[names[i]] = fn;
    }
    var imports = { env: env };
    if (!Module._stanliJitSlots) Module._stanliJitSlots = [];
    var slots = Module._stanliJitSlots;
    var handle = slots.indexOf(null);
    if (handle < 0) {
      handle = slots.length;
      slots.push(null);
    }
    var isMainBrowser = (typeof window !== "undefined" &&
                         typeof WorkerGlobalScope === "undefined");
    if (!isMainBrowser || len <= 4096) {
      var mod = new WebAssembly.Module(bytes);
      var inst = new WebAssembly.Instance(mod, imports);
      slots[handle] = { ready: 1, exports: inst.exports };
      return handle;
    }
    var slot = { ready: 0, exports: null };
    slots[handle] = slot;
    WebAssembly.compile(bytes).then(function(mod) {
      return WebAssembly.instantiate(mod, imports);
    }).then(function(inst) {
      if (slots[handle] === slot) {
        slot.exports = inst.exports;
        slot.ready = 1;
      }
    }).catch(function() {
      if (slots[handle] === slot) slot.ready = -1;
    });
    return handle;
  } catch (e) {
    return -1;
  }
});

STANLI_JIT_JS(int32_t, stanli_wasm_jit_state, "ii", (int32_t handle), {
  var slots = Module._stanliJitSlots;
  if (!slots || handle < 0 || handle >= slots.length || !slots[handle]) {
    return -1;
  }
  return slots[handle].ready;
});

// All child WASM invocations catch JS/WASM traps and return -1 so C++ can
// mark wasm_broken and fall back cleanly to InterpRunner without terminating
// across noexcept.
STANLI_JIT_JS(int32_t, stanli_wasm_jit_run_f64, "iiii",
      (int32_t handle, int32_t which, int32_t ctx), {
  try {
    var ex = Module._stanliJitSlots[handle].exports;
    if (which === 0) ex.run_forward(ctx);
    else if (which === 2) ex.run_fwd_bwd(ctx);
    else ex.run_plain(ctx);
    return 0;
  } catch (e) {
    return -1;
  }
});

STANLI_JIT_JS(int32_t, stanli_wasm_jit_run_bwd, "iiid",
      (int32_t handle, int32_t ctx, double seed), {
  try {
    Module._stanliJitSlots[handle].exports.run_backward(ctx, seed);
    return 0;
  } catch (e) {
    return -1;
  }
});

STANLI_JIT_JS(int32_t, stanli_wasm_jit_run_wa, "iii", (int32_t handle, int32_t ctx), {
  try {
    return Module._stanliJitSlots[handle].exports.run_write_array(ctx);
  } catch (e) {
    return -1;
  }
});

STANLI_JIT_JS(void, stanli_wasm_jit_free, "vi", (int32_t handle), {
  var slots = Module._stanliJitSlots;
  if (slots && handle >= 0 && handle < slots.length) {
    slots[handle] = null;
  }
});
// clang-format on

#ifdef STANLI_WASM_SIDE
// emscripten_run_script_int(script), except that a JavaScript exception
// returns 0 instead of unwinding through C++. C++ catch (...) catches only
// C++ exceptions under -fwasm-exceptions, so the guard is written in
// WebAssembly: catch_all catches anything that JavaScript throws, such as
// the EvalError that a Content-Security-Policy raises.
extern "C" int32_t stanli_run_script_guarded(const char* script);
__asm__(
    ".functype emscripten_run_script_int (i32) -> (i32)\n"
    ".hidden stanli_run_script_guarded\n"
    ".globl stanli_run_script_guarded\n"
    ".type stanli_run_script_guarded,@function\n"
    "stanli_run_script_guarded:\n"
    ".functype stanli_run_script_guarded (i32) -> (i32)\n"
    "try i32\n"
    "local.get 0\n"
    "call emscripten_run_script_int\n"
    "catch_all\n"
    "i32.const 0\n"
    "end_try\n"
    "end_function\n");

// Install the hooks above, once. The script evaluates each body in the
// scope of webR's main-module JavaScript, the scope in which the loader
// would evaluate an EM_JS body, and turns it into a function pointer with
// Module.addFunction. It writes the pointers only after every hook is
// ready, so a failure leaves them all null. Returns whether the hooks are
// installed.
static bool install_wasm_jit_hooks() {
  struct Hook {
    const char* src;
    size_t len;
    void* slot;
    const char* sig;
  };
#define STANLI_JIT_HOOK(name)                            \
  {                                                      \
    name##_src, sizeof name##_src - 1, &name, name##_sig \
  }
  const Hook hooks[] = {
      STANLI_JIT_HOOK(stanli_wasm_jit_probe),
      STANLI_JIT_HOOK(stanli_wasm_jit_has_simd128),
      STANLI_JIT_HOOK(stanli_wasm_jit_instantiate),
      STANLI_JIT_HOOK(stanli_wasm_jit_state),
      STANLI_JIT_HOOK(stanli_wasm_jit_run_f64),
      STANLI_JIT_HOOK(stanli_wasm_jit_run_bwd),
      STANLI_JIT_HOOK(stanli_wasm_jit_run_wa),
      STANLI_JIT_HOOK(stanli_wasm_jit_free),
  };
#undef STANLI_JIT_HOOK
  // Each source is "(C params)<::>{ body }", as EM_JS stores it. The
  // parameter names are what is left of each C parameter after its type,
  // as in Emscripten's loader. The script names only Module, wasmMemory
  // and wasmTable, like the bodies, because a host may evaluate it in the
  // global scope rather than in the main module's. The $ names keep the
  // script's own variables apart from the names that the bodies use.
  std::string specs;
  for (const Hook& h : hooks) {
    specs += "[" + std::to_string(reinterpret_cast<uintptr_t>(h.src)) + "," +
             std::to_string(h.len) + "," +
             std::to_string(reinterpret_cast<uintptr_t>(h.slot)) + ",\"" +
             h.sig + "\"],";
  }
  const std::string script =
      "(function ($specs) {\n"
      "  var $fns = [];\n"
      "  for (var $i = 0; $i < $specs.length; ++$i) {\n"
      "    var $src = new TextDecoder().decode(new Uint8Array(\n"
      "        wasmMemory.buffer, $specs[$i][0], $specs[$i][1]));\n"
      "    var $parts = $src.split('<::>');\n"
      "    var $params = $parts[0].slice(1, -1).trim();\n"
      "    var $names = ($params === '' || $params === 'void') ? [] :\n"
      "        $params.split(',').map(function ($p) {\n"
      "          return $p.trim().split(' ').pop().replace(/\\*/g, '');\n"
      "        });\n"
      "    var $fn = eval('(' + $names.join(',') + ') => ' + $parts[1]);\n"
      "    $fns.push(Module.addFunction($fn, $specs[$i][3]));\n"
      "  }\n"
      "  var $heap = new Uint32Array(wasmMemory.buffer);\n"
      "  for (var $i = 0; $i < $specs.length; ++$i)\n"
      "    $heap[$specs[$i][2] >> 2] = $fns[$i];\n"
      "  return 1;\n"
      "})([" +
      specs + "])";
  return stanli_run_script_guarded(script.c_str()) == 1;
}
#endif

// Whether the JavaScript hooks can be called. Always true in the browser
// build, where they are compiled in.
static bool wasm_jit_hooks_ready() {
#ifdef STANLI_WASM_SIDE
  static const bool installed = install_wasm_jit_hooks();
  return installed;
#else
  return true;
#endif
}
#endif

namespace stanli {
namespace ir {

namespace {

// 1, true, yes or on, in any case; anything else (and unset) is false.
bool env_true(const char* v) {
  if (!v) return false;
  std::string s;
  for (const char* p = v; *p; ++p)
    if (!std::isspace((unsigned char)*p))
      s.push_back((char)std::tolower((unsigned char)*p));
  return s == "1" || s == "true" || s == "yes" || s == "on";
}

// Process totals for STANLI_JIT_STATS, printed once at exit.
struct Totals {
  std::atomic<int64_t> compiled{0}, fallback{0}, jit_runs{0}, interp_runs{0};
  std::atomic<int64_t> compile_us{0}, ops{0}, max_ops{0};
};
Totals& totals() {
  static Totals* t = new Totals();  // never destroyed: read at exit
  return *t;
}
// The summary goes straight to stderr, not through emit_diagnostic: it
// runs from atexit, after the static diagnostic sink may be destroyed. A
// STANLI_NO_STDIO build has no stderr, so it prints no summary.
#ifndef STANLI_NO_STDIO
void print_totals() {
  Totals& t = totals();
  std::fprintf(stderr,
               "stanli_jit summary: compiled=%lld fallback=%lld "
               "jit_runs=%lld interp_runs=%lld compile_ms=%.1f "
               "compiled_ops=%lld max_ops=%lld\n",
               (long long)t.compiled.load(), (long long)t.fallback.load(),
               (long long)t.jit_runs.load(), (long long)t.interp_runs.load(),
               (double)t.compile_us.load() / 1000.0, (long long)t.ops.load(),
               (long long)t.max_ops.load());
}
#endif
void register_summary() {
#ifndef STANLI_NO_STDIO
  static std::once_flag once;
  std::call_once(once, [] { std::atexit(print_totals); });
#endif
}

#if defined(STANLI_HAS_JIT) || defined(STANLI_HAS_CPP_JIT)
bool has_loop(const Module& m) {
  for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
    const Op op = m.op(OpId{k});
    if (op.kind == OpKind::For || op.kind == OpKind::While) return true;
  }
  return false;
}
#endif

#if defined(__EMSCRIPTEN__)
// The C helpers that an emitted module imports, as function pointers, in the
// order of the names in stanli_wasm_jit_instantiate. A function pointer is
// an index into the function table, which in webR is shared by the main
// module and every side module.
const uint32_t* wasm_jit_helpers() {
  static const uint32_t helpers[] = {
      (uint32_t)(uintptr_t)&stanli_wasm_math_unary,
      (uint32_t)(uintptr_t)&stanli_wasm_math_ternary,
      (uint32_t)(uintptr_t)&stanli_wasm_table_value,
      (uint32_t)(uintptr_t)&stanli_wasm_table_pullback,
      (uint32_t)(uintptr_t)&stanli_wasm_binary_value,
      (uint32_t)(uintptr_t)&stanli_wasm_binary_pullback,
      (uint32_t)(uintptr_t)&stanli_wasm_ternary_pullback,
      (uint32_t)(uintptr_t)&stanli_wasm_call_kernel,
      (uint32_t)(uintptr_t)&stanli_wasm_block_unary,
      (uint32_t)(uintptr_t)&stanli_wasm_block_binary,
      (uint32_t)(uintptr_t)&stanli_wasm_tape_grow,
      (uint32_t)(uintptr_t)&stanli_wasm_message,
      (uint32_t)(uintptr_t)&stanli_wasm_check_index,
      (uint32_t)(uintptr_t)&stanli_wasm_dot_value,
      (uint32_t)(uintptr_t)&stanli_wasm_dot_pullback,
      (uint32_t)(uintptr_t)&stanli_wasm_cast_i32_fail,
      (uint32_t)(uintptr_t)&stanli_wasm_tape_underflow,
  };
  static_assert(sizeof helpers / sizeof helpers[0] == 17,
                "keep in step with the names in stanli_wasm_jit_instantiate");
  return helpers;
}

// Whether a function body runs a loop. Unlike has_loop, this walks only the
// ops that the functions reach: the arena keeps the loops that passes
// replaced (arK's scalar loops, after vectorization), and those never run.
bool region_runs_loop(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For || op.kind == OpKind::While) return true;
    for (int k = 0; k < op.n_regions; ++k)
      if (region_runs_loop(m, op.region_id(k))) return true;
  }
  return false;
}

bool runs_loop(const Module& m) {
  for (const auto& f : m.functions)
    if (region_runs_loop(m, f.body)) return true;
  return false;
}
#endif

}  // namespace

// Read in every build, unlike the developer switches of debug_switch.hpp:
// generated code computes the interpreter's bits, so the three switches
// change speed and output on stderr, not results. The known exceptions are
// in rust/stanli_jit/README.md (the sign of a NaN, and the exception type of
// an internal tape error).
void JitPolicy::apply_env() {
  if (env_true(std::getenv("STANLI_DISABLE_JIT"))) mode = JitMode::Off;
  if (mode != JitMode::Off && env_true(std::getenv("STANLI_JIT_FORCE")))
    mode = JitMode::Force;
  if (env_true(std::getenv("STANLI_JIT_SYNC"))) compile = JitCompile::Inline;
  if (env_true(std::getenv("STANLI_JIT_STATS"))) stats = true;
  if (const char* v = std::getenv("STANLI_CPP_JIT")) cpp_jit = env_true(v);
}

namespace {
std::atomic<JitCompile> g_compile_default{JitCompile::Background};
}  // namespace

void set_jit_compile_default(JitCompile compile) noexcept {
  g_compile_default.store(compile, std::memory_order_relaxed);
}

JitCompile jit_compile_default() noexcept {
  return g_compile_default.load(std::memory_order_relaxed);
}

uint64_t jit_process_token() noexcept {
#ifdef STANLI_HAS_JIT
  return stanli_jit_process_token();
#elif defined(STANLI_HAS_CPP_JIT)
  return cppjit::fork_epoch();  // nonzero, and new in each forked child
#else
  return 1;
#endif
}

void jit_register_stats_summary() { register_summary(); }

namespace {

constexpr uint64_t kWorkCap = uint64_t(1) << 48;

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > kWorkCap - std::min(b, kWorkCap) ? kWorkCap : a + b;
}
uint64_t sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > kWorkCap / b ? kWorkCap : a * b;
}

struct WorkWalker {
  const Module& m;
  std::vector<OpId> def;  // value -> the op that defines it, or invalid
  bool dynamic = false;
  // The trips of the loops around the op being counted, and the kernel
  // elements so far (WorkEstimate::kernel_elements).
  double trips = 1.0;
  double elements = 0.0;

  explicit WorkWalker(const Module& mod) : m(mod), def(mod.types.size()) {
    for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
      const OpId id{k};
      const Op op = m.op(id);
      for (uint16_t j = 0; j < op.n_out; ++j) {
        const ValueId v = m.out(op, j);
        if (v.v < def.size()) def[v.v] = id;
      }
    }
  }
  // A scalar Const's value, also through the checked bounds of a For
  // (STANLI_JIT_SITE_LOOP_BOUNDS returns its operands unchanged).
  bool constant(ValueId v, double* x) const {
    for (int hops = 0; hops < 4; ++hops) {
      if (v.v >= def.size() || !def[v.v].valid()) return false;
      const Op d = m.op(def[v.v]);
      if (d.kind == OpKind::Const) {
        if (d.aux >= m.pool.size()) return false;
        *x = m.pool[d.aux];
        return true;
      }
      if (d.kind != OpKind::CallKernel || d.aux >= m.sites.size() ||
          m.sites[d.aux].opcode != STANLI_JIT_SITE_LOOP_BOUNDS || d.n_in != 2 ||
          d.n_out != 2)
        return false;
      v = m.in(d, m.out(d, 0) == v ? 0 : 1);
    }
    return false;
  }
  uint64_t region(RegionId r) {
    uint64_t w = 0;
    for (OpId k : m.region(r).ops) w = sat_add(w, op(m.op(k)));
    return w;
  }
  uint64_t op(const Op& op) {
    if (op.kind == OpKind::For) {
      double lo = 0, hi = 0, trip = 0;
      bool known = false;
      if (op.law & kForReverse) {
        known = constant(m.in(op, 0), &trip);
      } else if (constant(m.in(op, 0), &lo) && constant(m.in(op, 1), &hi)) {
        known = true;
        trip = hi - lo + 1;
      }
      known = known && !(trip != trip);
      const double t =
          known ? std::min(std::max(trip, 0.0), (double)kWorkCap) : 1.0;
      const double outer = trips;
      trips *= t;
      const uint64_t body = region(op.region_id(0));
      trips = outer;
      if (known) return sat_add(1, sat_mul((uint64_t)t, body));
      dynamic = true;
      return sat_add(1, body);
    }
    if (op.kind == OpKind::CallKernel && op.aux < m.sites.size()) {
      const KernelSite& s = m.sites[op.aux];
      double n = (double)s.out_len;
      for (uint8_t j = 0; j < s.n_in && j < s.in_len.size(); ++j)
        n += (double)s.in_len[j];
      elements += trips * n;
    }
    if (op.kind == OpKind::While) dynamic = true;
    uint64_t w = 1;
    for (uint16_t k = 0; k < op.n_regions; ++k)
      w = sat_add(w, region(op.region_id(k)));
    return w;
  }
};

}  // namespace

WorkEstimate estimate_work(const Module& m, const uint32_t* fns, size_t n_fns) {
  WorkEstimate e;
  WorkWalker walk(m);
  for (size_t k = 0; k < n_fns; ++k) {
    if (fns[k] == kNone || fns[k] >= m.functions.size()) continue;
    const RegionId body = m.functions[fns[k]].body;
    if (!body.valid() || body.v >= m.regions.size()) continue;
    e.ops = std::max(e.ops, walk.region(body));
    e.kernel_elements = std::max(e.kernel_elements, walk.elements);
    walk.elements = 0.0;
  }
  e.dynamic_loop = walk.dynamic;
  return e;
}

uint32_t jit_compile_after(const WorkEstimate& w, const JitPolicy& policy) {
  if (policy.mode != JitMode::Auto) return 1;
  if (w.dynamic_loop || w.ops >= kJitEagerWork) return 1;
  return std::max<uint32_t>(1, policy.min_runs);
}

bool jit_compiled_in() noexcept {
#if defined(STANLI_HAS_JIT) || defined(STANLI_HAS_CPP_JIT) || \
    defined(__EMSCRIPTEN__)
  return true;
#else
  return false;
#endif
}

bool jit_available() noexcept {
#ifdef STANLI_HAS_JIT
  return stanli_jit_available() != 0;
#elif defined(STANLI_HAS_CPP_JIT)
  return cppjit::target_supported();
#elif defined(__EMSCRIPTEN__)
  return wasm_jit_hooks_ready() && stanli_wasm_jit_probe() != 0;
#else
  return false;
#endif
}

struct JitRunner::Impl {
  std::string fallback;
  std::string label;
  uint64_t ops = 0;
  uint64_t code_bytes = 0;
  double compile_ms = 0;
  bool count = false;
  bool stats = false;
  mutable std::atomic<int64_t> jit_runs{0}, interp_runs{0};
  // Per entry slot, the function it runs.
  uint32_t entry_fn[STANLI_SLR1_ENTRY_COUNT] = {kNone, kNone, kNone, kNone};
  // Whether the code has STANLI_JIT_ENTRY_JACOBIAN for entry_fn[0] and [1].
  bool jacobian = false;
#ifdef STANLI_HAS_CPP_JIT
  // The C++ JIT's code (JitPolicy::cpp_jit); entry_fn names its entries.
  std::shared_ptr<const cppjit::Code> cpp;
#endif
#ifdef STANLI_HAS_JIT
  // The compiled bytes, kept so that a forked child can install them again.
  stanli_jit_code code{};
  bool have_code = false;
  mutable std::atomic<stanli_jit_exec*> exec{nullptr};
  // Interpreter only, after a failed reinstall.
  mutable std::atomic<bool> broken{false};
  mutable std::mutex mu;
  // Execs from before a fork. Another thread may still be inside
  // stanli_jit_exec_run on one (it returns ERR_FORKED without running), so
  // they are freed with the runner. Freeing one never unmaps the parent's
  // code.
  mutable std::vector<stanli_jit_exec*> retired;

  ~Impl() {
    stanli_jit_exec_free(exec.load());
    for (stanli_jit_exec* e : retired) stanli_jit_exec_free(e);
    if (have_code) stanli_jit_code_free(&code);
  }

  // Installs the code again after a fork; null when that failed.
  stanli_jit_exec* reinstall(stanli_jit_exec* stale) const {
    std::lock_guard<std::mutex> lock(mu);
    stanli_jit_exec* now = exec.load(std::memory_order_acquire);
    if (now != stale) return now;  // another thread did it
    stanli_jit_exec* fresh = nullptr;
    char err[256] = {0};
    if (stanli_jit_exec_install(&code, &fresh, err, sizeof err) !=
            STANLI_JIT_OK ||
        !fresh) {
      broken.store(true, std::memory_order_release);
      if (stats)
        emit_diagnostic("stanli_jit: " + label +
                        " reinstall after fork failed, interpreting: " + err);
      return nullptr;
    }
    retired.push_back(stale);
    exec.store(fresh, std::memory_order_release);
    return fresh;
  }
#elif defined(__EMSCRIPTEN__)
  int32_t wasm_handle = -1;
  int64_t wasm_scratch_doubles = 64;
  uint32_t wasm_fwd_fn = kNone;
  uint32_t wasm_bwd_fn = kNone;
  uint32_t wasm_fwdbwd_fn = kNone;
  uint32_t wasm_wa_fn = kNone;
  uint32_t wasm_plain_fn = kNone;
  bool wasm_simd128 = false;
  // The child module's state once it is known (1 ready, -1 failed), so
  // that a run after the first does not ask JavaScript again.
  mutable std::atomic<int32_t> wasm_ready{0};
  mutable std::atomic<bool> wasm_broken{false};

  ~Impl() {
    if (wasm_handle >= 0) stanli_wasm_jit_free(wasm_handle);
  }
#endif
};

JitRunner::JitRunner() : impl_(std::make_unique<Impl>()) {}
JitRunner::~JitRunner() = default;

bool JitRunner::compiled() const noexcept { return impl_->fallback.empty(); }
bool JitRunner::runs_native(uint32_t fn) const noexcept {
#ifdef STANLI_HAS_CPP_JIT
  if (impl_->cpp) {
    if (fn == kNone || !impl_->fallback.empty()) return false;
    for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k)
      if (impl_->entry_fn[k] == fn) return true;
    return false;
  }
#endif
#ifdef STANLI_HAS_JIT
  const Impl& I = *impl_;
  if (fn == kNone || !I.fallback.empty() ||
      I.broken.load(std::memory_order_acquire))
    return false;
  for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k)
    if (I.entry_fn[k] == fn) return true;
#else
  (void)fn;
#endif
  return false;
}
const std::string& JitRunner::fallback() const noexcept {
  return impl_->fallback;
}
uint64_t JitRunner::ops() const noexcept { return impl_->ops; }
uint64_t JitRunner::code_bytes() const noexcept { return impl_->code_bytes; }
double JitRunner::compile_ms() const noexcept { return impl_->compile_ms; }
int64_t JitRunner::jit_runs() const noexcept { return impl_->jit_runs.load(); }
int64_t JitRunner::interp_runs() const noexcept {
  return impl_->interp_runs.load();
}

void JitRunner::bind_sites(const Module& m, IrFrame& frame) noexcept {
  const auto bind = [&](size_t at, const KernelSite& s) {
    if (at >= (size_t)frame.n_ctxs) return;
    KernelCtx& c = frame.ctxs[at];
    c.idata = s.idata.empty() ? nullptr : s.idata.data();
    c.n_idata = (int64_t)s.idata.size();
    c.udata = s.udata.get();
  };
  for (size_t k = 0; k < m.sites.size(); ++k) bind(k, m.sites[k]);
  size_t at = m.sites.size();
  for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
    const Op op = m.op(OpId{k});
    if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng) {
      if (op.aux < m.sites.size()) bind(at, m.sites[op.aux]);
      ++at;
    }
  }
}

std::shared_ptr<const JitRunner> JitRunner::compile(const Module& m,
                                                    const JitEntries& entries,
                                                    const JitPolicy& policy,
                                                    const std::string& label) {
  std::shared_ptr<JitRunner> r(new JitRunner());
  Impl& I = *r->impl_;
  I.label = label;
  I.ops = m.num_ops();
  I.stats = policy.stats;
  I.count = policy.count_runs || policy.stats;
  const uint32_t want[STANLI_SLR1_ENTRY_COUNT] = {
      entries.fwd, entries.bwd, entries.write_array, entries.jvp};
  const bool jacobian = entries.jacobian && entries.fwd != kNone &&
                        entries.bwd != kNone &&
                        m.functions[entries.bwd].multi_sweep;
  auto finish = [&](std::string why) {
    I.fallback = std::move(why);
    if (!policy.stats) return;
    register_summary();
    if (I.fallback.empty()) {
      Totals& t = totals();
      t.compiled.fetch_add(1, std::memory_order_relaxed);
      t.compile_us.fetch_add((int64_t)(I.compile_ms * 1000.0),
                             std::memory_order_relaxed);
      t.ops.fetch_add((int64_t)I.ops, std::memory_order_relaxed);
      int64_t seen = t.max_ops.load(std::memory_order_relaxed);
      while ((int64_t)I.ops > seen &&
             !t.max_ops.compare_exchange_weak(seen, (int64_t)I.ops)) {
      }
      char ms[32];
      std::snprintf(ms, sizeof ms, "%.3f", I.compile_ms);
      emit_diagnostic(
          "stanli_jit: " + label + " compiled ops=" + std::to_string(I.ops) +
          " code_bytes=" + std::to_string(I.code_bytes) + " compile_ms=" + ms);
    } else {
      totals().fallback.fetch_add(1, std::memory_order_relaxed);
      emit_diagnostic("stanli_jit: " + label + " fallback=" + I.fallback +
                      " ops=" + std::to_string(I.ops));
    }
  };
  if (policy.mode == JitMode::Off) {
    finish("disabled");
    return r;
  }
  // SLR1 spends 28 bytes on each op and 4 on each operand, so a module
  // that cannot fit is refused before it is serialized. The C++ JIT takes
  // the same limit: its compile time and memory grow with the module, and
  // a module that Cranelift refuses would take it seconds and gigabytes.
  [[maybe_unused]] const auto too_large = [&]() {
    return 28 * (uint64_t)m.num_ops() + 4 * (uint64_t)m.operands.size() >
           policy.max_ir_bytes;
  };
#ifdef STANLI_HAS_CPP_JIT
  if (policy.cpp_jit) {
    if (policy.mode != JitMode::Force) {
      const uint64_t need = has_loop(m) ? policy.loop_min_ops : policy.min_ops;
      if (I.ops < need) {
        finish("below_threshold");
        return r;
      }
    }
    if (too_large()) {
      finish("too_large");
      return r;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<AdjRange> zero;
    if (jacobian) {
      try {
        const Function& fwd = m.functions[entries.fwd];
        std::vector<ValueId> io = fwd.params;
        io.insert(io.end(), fwd.results.begin(), fwd.results.end());
        zero = touched_adjoint_ranges(m, entries.bwd, io);
      } catch (const std::exception& e) {
        finish(std::string("cppjit: error: ") + e.what());
        return r;
      }
    }
    cppjit::Compiled c = cppjit::compile(m, want, jacobian ? &zero : nullptr);
    if (!c.error.empty()) {
      finish("cppjit: " + c.error);
      return r;
    }
    for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k) I.entry_fn[k] = want[k];
    I.cpp = std::move(c.code);
    I.jacobian = jacobian;
    I.code_bytes = c.stats.code_bytes;
    I.compile_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
    if (policy.stats)
      emit_diagnostic(
          "cppjit: " + label + " target=" + c.stats.target +
          " native_ops=" + std::to_string(c.stats.ops_native) +
          " fallback_ops=" + std::to_string(c.stats.ops_fallback) +
          " kernel_calls=" + std::to_string(c.stats.kernel_calls) +
          " block_loops=" + std::to_string(c.stats.block_loops) +
          " guarded_loops=" + std::to_string(c.stats.guarded_loops) +
          " vm_loops=" + std::to_string(c.stats.vm_loops) +
          " env_spills=" + std::to_string(c.stats.env_spills) +
          " code_bytes=" + std::to_string(c.stats.code_bytes) +
          (c.stats.fallback_kinds.empty()
               ? ""
               : " fallback_kinds=" + c.stats.fallback_kinds));
    finish("");
    return r;
  }
#endif
#if !defined(STANLI_HAS_JIT) && !defined(__EMSCRIPTEN__)
  (void)want;
  (void)jacobian;
  finish("not_built");
  return r;
#elif defined(__EMSCRIPTEN__)
  (void)want;
  (void)jacobian;
  if (!jit_available()) {
    finish("exec_unavailable");
    return r;
  }
  // A module without a loop runs each op once, and most of its work is in
  // kernels, which compiled code reaches through an import and the
  // interpreter calls directly; compiled, it ran slower. Measured under Node
  // (tools/bench_interp_wasm.py, 13 models): the 11 models whose functions
  // run no loop were slower compiled (radon_pooled 22.7 -> 31.3 us, arK
  // 1.65 -> 2.07 us), the 2 that run loops faster (multi_occupancy 61.8 ->
  // 42.3 us, covid19imperial_v2 557 -> 444 us, against the base build).
  if (policy.mode != JitMode::Force) {
    if (!runs_loop(m)) {
      finish("no_loop");
      return r;
    }
    if (I.ops < policy.loop_min_ops) {
      finish("below_threshold");
      return r;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  WasmEmitOptions wopt;
  wopt.emit_simd128 = stanli_wasm_jit_has_simd128() != 0;
  if (entries.fwd != kNone &&
      m.functions[entries.fwd].role == FunctionRole::FwdBwd) {
    wopt.fwdbwd_fn = entries.fwd;
  } else if (entries.fwd != kNone &&
             m.functions[entries.fwd].role == FunctionRole::LogProbDouble) {
    wopt.plain_fn = entries.fwd;
  } else {
    wopt.fwd_fn = entries.fwd;
  }
  wopt.bwd_fn = entries.bwd;
  wopt.wa_fn = entries.write_array;
  const WasmEmitResult emitted = emit_stanlir_wasm(m, wopt);
  if (!emitted.ok) {
    finish("unsupported: " + emitted.reason);
    return r;
  }
  if (policy.stats)
    emit_diagnostic(
        "stanli_jit: " + label + " wasm " +
        (wopt.emit_simd128 ? "simd128" : "scalar") +
        " block_loops=" + std::to_string(emitted.stats.block_loops) +
        " slots_in_locals=" + std::to_string(emitted.stats.slots_in_locals) +
        " chunk_loops=" + std::to_string(emitted.stats.chunk_loops));
  const int32_t handle = stanli_wasm_jit_instantiate(
      emitted.wasm_bytes.data(),
      static_cast<int32_t>(emitted.wasm_bytes.size()), wasm_jit_helpers());
  if (handle < 0) {
    finish("wasm_compile_disabled");
    return r;
  }
  I.wasm_handle = handle;
  I.wasm_scratch_doubles = emitted.scratch_doubles;
  I.wasm_fwd_fn = wopt.fwd_fn;
  I.wasm_bwd_fn = wopt.bwd_fn;
  I.wasm_fwdbwd_fn = wopt.fwdbwd_fn;
  I.wasm_wa_fn = wopt.wa_fn;
  I.wasm_plain_fn = wopt.plain_fn;
  I.wasm_simd128 = wopt.emit_simd128;
  I.code_bytes = emitted.wasm_bytes.size();
  I.compile_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
  finish("");
  return r;
#else
  if (!jit_available()) {
    finish("exec_unavailable");
    return r;
  }
  if (policy.mode != JitMode::Force) {
    const uint64_t need = has_loop(m) ? policy.loop_min_ops : policy.min_ops;
    if (I.ops < need) {
      finish("below_threshold");
      return r;
    }
  }
  if (too_large()) {
    finish("too_large");
    return r;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> slr;
  try {
    std::vector<AdjRange> zero;
    if (jacobian) {
      const Function& fwd = m.functions[entries.fwd];
      std::vector<ValueId> io = fwd.params;
      io.insert(io.end(), fwd.results.begin(), fwd.results.end());
      zero = touched_adjoint_ranges(m, entries.bwd, io);
    }
    slr = serialize_slr1(m, want[0], want[1], want[2], want[3],
                         jacobian ? &zero : nullptr);
  } catch (const std::exception& e) {
    finish(std::string("error: serialize: ") + e.what());
    return r;
  }
  if (slr.size() > policy.max_ir_bytes) {
    finish("too_large");
    return r;
  }
  const stanli_jit_options opt = {STANLI_JIT_ABI_VERSION, 0, 1, 0};
  char err[512] = {0};
  const int32_t rc = stanli_jit_compile(slr.data(), slr.size(), &opt, &I.code,
                                        err, sizeof err);
  if (rc != STANLI_JIT_OK) {
    finish((rc == STANLI_JIT_ERR_UNSUPPORTED ? "unsupported: "
            : rc == STANLI_JIT_ERR_TOO_LARGE
                ? "too_large: "
                : "error: compile " + std::to_string(rc) + ": ") +
           std::string(err));
    return r;
  }
  I.have_code = true;
  for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k) {
    if (want[k] == kNone) continue;
    if (k >= (int)I.code.n_entries ||
        I.code.entry_offset[k] == STANLI_JIT_NO_ENTRY) {
      finish("error: entry " + std::to_string(k) + " missing");
      return r;
    }
    I.entry_fn[k] = want[k];
  }
  if (jacobian) {
    if (STANLI_JIT_ENTRY_JACOBIAN >= (int)I.code.n_entries ||
        I.code.entry_offset[STANLI_JIT_ENTRY_JACOBIAN] == STANLI_JIT_NO_ENTRY) {
      finish("error: the Jacobian entry is missing");
      return r;
    }
    I.jacobian = true;
  }
  stanli_jit_exec* exec = nullptr;
  if (stanli_jit_exec_install(&I.code, &exec, err, sizeof err) !=
          STANLI_JIT_OK ||
      !exec) {
    finish(std::string("exec_unavailable: ") + err);
    return r;
  }
  I.exec.store(exec, std::memory_order_release);
  I.code_bytes = I.code.code_len;
  I.compile_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
  finish("");
  return r;
#endif
}

int32_t JitRunner::run(const Module& m, uint32_t fn,
                       IrFrame& frame) const noexcept {
  const Impl& I = *impl_;
#ifdef STANLI_HAS_CPP_JIT
  if (I.cpp) {
    if (I.fallback.empty())
      for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k) {
        if (I.entry_fn[k] != fn) continue;
        if (!frame.module) frame.module = &m;
        // Provide temporary per-call scratch for callers that pass a bare
        // IrFrame without SiteStorage::bind (so h_block_bank still works).
        std::optional<FrameOpCache> local_cache;
        struct ResetCache {
          IrFrame& frame;
          bool clear;
          ~ResetCache() {
            if (clear) frame.op_cache = nullptr;
          }
        } reset_cache{frame, frame.op_cache == nullptr};
        if (reset_cache.clear) frame.op_cache = &local_cache.emplace();
        const int32_t rc = cppjit::run(*I.cpp, k, frame);
        if (rc >= 0) {
          if (I.count) {
            I.jit_runs.fetch_add(1, std::memory_order_relaxed);
            if (I.stats)
              totals().jit_runs.fetch_add(1, std::memory_order_relaxed);
          }
          return rc;
        }
        break;
      }
    if (I.count) {
      I.interp_runs.fetch_add(1, std::memory_order_relaxed);
      if (I.stats) totals().interp_runs.fetch_add(1, std::memory_order_relaxed);
    }
    return interpret(m, fn, frame);
  }
#endif
#ifdef STANLI_HAS_JIT
  if (I.fallback.empty() && !I.broken.load(std::memory_order_acquire)) {
    int entry = -1;
    for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k)
      if (I.entry_fn[k] == fn) {
        entry = k;
        break;
      }
    if (entry >= 0) {
      // The message and CheckIndex callouts read the module from the frame.
      if (!frame.module) frame.module = &m;
      stanli_jit_exec* exec = I.exec.load(std::memory_order_acquire);
      auto* f = reinterpret_cast<stanli_jit_frame*>(&frame);
      int32_t rc = stanli_jit_exec_run(exec, (uint32_t)entry, f);
      if (rc == STANLI_JIT_EXEC_ERR_FORKED)
        if (stanli_jit_exec* fresh = I.reinstall(exec))
          rc = stanli_jit_exec_run(fresh, (uint32_t)entry, f);
      // 0 or 1: the entry ran. A negative code ran nothing, so the
      // interpreter starts from the same frame.
      if (rc >= 0) {
        if (I.count) {
          I.jit_runs.fetch_add(1, std::memory_order_relaxed);
          if (I.stats)
            totals().jit_runs.fetch_add(1, std::memory_order_relaxed);
        }
        return rc;
      }
    }
  }
#elif defined(__EMSCRIPTEN__)
  if (I.fallback.empty() && I.wasm_handle >= 0 &&
      !I.wasm_broken.load(std::memory_order_acquire)) {
    int32_t st = I.wasm_ready.load(std::memory_order_acquire);
    if (st == 0) {
      st = stanli_wasm_jit_state(I.wasm_handle);
      if (st > 0) {
        I.wasm_ready.store(1, std::memory_order_release);
      } else if (st < 0) {
        I.wasm_ready.store(-1, std::memory_order_release);
      }
    }
    if (st < 0) {
      if (!I.wasm_broken.exchange(true, std::memory_order_acq_rel) && I.stats)
        emit_diagnostic("stanli_jit: " + I.label +
                        " async compile failed, interpreting");
    } else if (st > 0) {
      int which = -1;
      if (fn == I.wasm_fwd_fn)
        which = 0;
      else if (fn == I.wasm_bwd_fn)
        which = 1;
      else if (fn == I.wasm_fwdbwd_fn)
        which = 2;
      else if (fn == I.wasm_wa_fn)
        which = 3;
      else if (fn == I.wasm_plain_fn)
        which = 4;
      if (which >= 0) {
        if (!frame.module) frame.module = &m;
        // Depth-indexed scratch stack (std::deque keeps element references
        // stable across nested growth) so nested WASM runs (e.g. reduce_sum or
        // solver callbacks) never reallocate an outer frame's scratch buffer.
        thread_local std::deque<std::vector<double> > scratch_stack;
        thread_local size_t scratch_depth = 0;
        struct ScratchDepthGuard {
          size_t& depth;
          explicit ScratchDepthGuard(size_t& d) : depth(d) { ++depth; }
          ~ScratchDepthGuard() { --depth; }
        };
        const size_t depth = scratch_depth;
        ScratchDepthGuard depth_guard(scratch_depth);
        if (scratch_stack.size() <= depth) scratch_stack.resize(depth + 1);
        std::vector<double>& scratch = scratch_stack[depth];
        if (static_cast<int64_t>(scratch.size()) < I.wasm_scratch_doubles) {
          scratch.resize(static_cast<size_t>(I.wasm_scratch_doubles), 0.0);
        }
        WasmExecCtx ctx{};
        sync_frame_to_wasm_ctx(frame, scratch.data(), &ctx);
        const int32_t ctx_ptr =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&ctx));
        // Every call into the child module goes through JavaScript, whose
        // try/catch turns a WebAssembly trap into rc = -1. A direct call
        // through the function table would let the trap unwind through the
        // C++ frames above (WebAssembly code cannot catch a trap).
        int32_t rc = 0;
        if (which == 0 || which == 2 || which == 4) {
          rc = stanli_wasm_jit_run_f64(I.wasm_handle, which, ctx_ptr);
        } else if (which == 1) {
          rc = stanli_wasm_jit_run_bwd(I.wasm_handle, ctx_ptr, frame.lp_adj);
        } else {
          rc = stanli_wasm_jit_run_wa(I.wasm_handle, ctx_ptr);
        }
        if (rc < 0) {
          // A trap may have partially mutated vals/adj/tape/lp, so re-running
          // the interpreter on this frame is unsafe. Fail this run and disable
          // WASM execution for subsequent runs on this runner.
          if (!I.wasm_broken.exchange(true, std::memory_order_acq_rel) &&
              I.stats)
            emit_diagnostic("stanli_jit: " + I.label +
                            " wasm trap, failing run");
          if (!frame.exception)
            frame.exception = std::make_exception_ptr(std::runtime_error(
                "StanLIR: WebAssembly trap during execution"));
          return 1;
        } else {
          sync_wasm_ctx_to_frame(ctx, &frame);
          if (ctx.status != 0 || frame.exception) rc = 1;
          if (I.count) {
            // The first run in WebAssembly says so, as a compile does: an
            // Emscripten build never reaches the summary at exit.
            if (I.jit_runs.fetch_add(1, std::memory_order_relaxed) == 0 &&
                I.stats)
              emit_diagnostic("stanli_jit: " + I.label +
                              " ran wasm fn=" + std::to_string(fn) +
                              (I.wasm_simd128 ? " simd128" : " scalar"));
            if (I.stats)
              totals().jit_runs.fetch_add(1, std::memory_order_relaxed);
          }
          return rc;
        }
      }
    }
  }
#endif
  if (I.count) {
    I.interp_runs.fetch_add(1, std::memory_order_relaxed);
    if (I.stats) totals().interp_runs.fetch_add(1, std::memory_order_relaxed);
  }
  return interpret(m, fn, frame);
}

JitDirect JitRunner::direct(uint32_t fwd, uint32_t bwd) const noexcept {
  JitDirect d;
#ifdef STANLI_HAS_CPP_JIT
  if (impl_->cpp) {
    const Impl& I = *impl_;
    if (!I.fallback.empty() || I.count || I.cpp->needs_own_data) return d;
    int fwd_entry = -1, bwd_entry = -1;
    for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k) {
      if (fwd_entry < 0 && I.entry_fn[k] == fwd) fwd_entry = k;
      if (bwd != kNone && bwd_entry < 0 && I.entry_fn[k] == bwd) bwd_entry = k;
    }
    if (fwd_entry < 0 || (bwd != kNone && bwd_entry < 0)) return d;
    // Both entries come from one installation, which d.exec records.
    const cppjit::ExecMem* e = I.cpp->current();
    if (!e) return d;
    const cppjit::EntryFn f = cppjit::entry_fn(*I.cpp, *e, fwd_entry);
    const cppjit::EntryFn b =
        bwd != kNone ? cppjit::entry_fn(*I.cpp, *e, bwd_entry) : nullptr;
    if (!f || (bwd != kNone && !b)) return d;
    d.exec = e;
    d.cpp = true;
    d.fwd = f;
    d.bwd = b;
    // The Jacobian entry belongs to the pair in entries FWD and BWD.
    if (bwd != kNone && I.jacobian && fwd_entry == STANLI_JIT_ENTRY_FWD &&
        bwd_entry == STANLI_JIT_ENTRY_BWD)
      d.jac = cppjit::jacobian_fn(*e);
    return d;
  }
#endif
#ifdef STANLI_HAS_JIT
  const Impl& I = *impl_;
  if (!I.fallback.empty() || I.count ||
      I.broken.load(std::memory_order_acquire))
    return d;
  int fwd_entry = -1, bwd_entry = -1;
  for (int k = 0; k < STANLI_SLR1_ENTRY_COUNT; ++k) {
    if (fwd_entry < 0 && I.entry_fn[k] == fwd) fwd_entry = k;
    if (bwd != kNone && bwd_entry < 0 && I.entry_fn[k] == bwd) bwd_entry = k;
  }
  stanli_jit_exec* exec = I.exec.load(std::memory_order_acquire);
  if (fwd_entry < 0 || (bwd != kNone && bwd_entry < 0) || !exec ||
      !stanli_jit_exec_current(exec))
    return d;
  const void* f = nullptr;
  const void* b = nullptr;
  const void* base = nullptr;
  const void* base_b = nullptr;
  if (stanli_jit_exec_entry(exec, (uint32_t)fwd_entry, &f, &base) !=
      STANLI_JIT_OK)
    return d;
  if (bwd != kNone) {
    if (stanli_jit_exec_entry(exec, (uint32_t)bwd_entry, &b, &base_b) !=
            STANLI_JIT_OK ||
        base != base_b)
      return d;
  }
  d.exec = exec;
  d.fwd = reinterpret_cast<JitDirect::EntryFn>(const_cast<void*>(f));
  d.bwd = reinterpret_cast<JitDirect::EntryFn>(const_cast<void*>(b));
  d.base = base;
  // The Jacobian entry belongs to the pair in entries FWD and BWD.
  const void* j = nullptr;
  const void* base_j = nullptr;
  if (bwd != kNone && I.jacobian && fwd_entry == STANLI_JIT_ENTRY_FWD &&
      bwd_entry == STANLI_JIT_ENTRY_BWD &&
      stanli_jit_exec_entry(exec, STANLI_JIT_ENTRY_JACOBIAN, &j, &base_j) ==
          STANLI_JIT_OK &&
      base_j == base)
    d.jac = reinterpret_cast<JitDirect::JacobianFn>(const_cast<void*>(j));
#else
  (void)fwd;
  (void)bwd;
#endif
  return d;
}

bool JitRunner::current(const JitDirect& d) noexcept {
#ifdef STANLI_HAS_CPP_JIT
  if (d.cpp)
    return d.exec &&
           cppjit::is_current(*static_cast<const cppjit::ExecMem*>(d.exec));
#endif
#ifdef STANLI_HAS_JIT
  return d.exec &&
         stanli_jit_exec_current(static_cast<const stanli_jit_exec*>(d.exec));
#else
  (void)d;
  return false;
#endif
}

}  // namespace ir
}  // namespace stanli
