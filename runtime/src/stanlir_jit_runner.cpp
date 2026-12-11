// JitRunner: StanLIR modules compiled by rust/stanli_jit, with the
// interpreter as the fallback. See stanlir_jit_runner.hpp.
#include <stanli/stanlir_jit_runner.hpp>

#include <stanli/message_sink.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef STANLI_HAS_JIT
#include <stanli_jit_exec.h>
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

#ifdef STANLI_HAS_JIT
bool has_loop(const Module& m) {
  for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
    const Op op = m.op(OpId{k});
    if (op.kind == OpKind::For || op.kind == OpKind::While) return true;
  }
  return false;
}
#endif

}  // namespace

// Read in every build, unlike the developer switches of debug_switch.hpp
// (as STANLI_ISA is): generated code computes the interpreter's bits, so
// the three switches change speed and output on stderr, not results. The
// known exceptions are in rust/stanli_jit/README.md (the sign of a NaN, and
// the exception type of an internal tape error).
void JitPolicy::apply_env() {
  if (env_true(std::getenv("STANLI_DISABLE_JIT"))) mode = JitMode::Off;
  if (mode != JitMode::Off && env_true(std::getenv("STANLI_JIT_FORCE")))
    mode = JitMode::Force;
  if (env_true(std::getenv("STANLI_JIT_SYNC"))) compile = JitCompile::Inline;
  if (env_true(std::getenv("STANLI_JIT_STATS"))) stats = true;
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
#ifdef STANLI_HAS_JIT
  return true;
#else
  return false;
#endif
}

bool jit_available() noexcept {
#ifdef STANLI_HAS_JIT
  return stanli_jit_available() != 0;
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
#endif
};

JitRunner::JitRunner() : impl_(std::make_unique<Impl>()) {}
JitRunner::~JitRunner() = default;

bool JitRunner::compiled() const noexcept { return impl_->fallback.empty(); }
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
#ifndef STANLI_HAS_JIT
  (void)want;
  finish("not_built");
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
  // SLR1 spends 28 bytes on each op and 4 on each operand, so a module
  // that cannot fit is refused before it is serialized.
  if (28 * (uint64_t)m.num_ops() + 4 * (uint64_t)m.operands.size() >
      policy.max_ir_bytes) {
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
#endif
  if (I.count) {
    I.interp_runs.fetch_add(1, std::memory_order_relaxed);
    if (I.stats) totals().interp_runs.fetch_add(1, std::memory_order_relaxed);
  }
  return interpret(m, fn, frame);
}

JitDirect JitRunner::direct(uint32_t fwd, uint32_t bwd) const noexcept {
  JitDirect d;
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
