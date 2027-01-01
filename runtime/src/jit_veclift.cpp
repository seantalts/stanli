// The C++ JIT's driver, environment, control flow and scalar lowering (see
// jit_veclift.hpp and jit_veclift_emit.hpp).
//
// Each function of the module becomes one veclift function,
// int32_t (IrFrame*, const void* base), that returns 0, or 1 with the
// exception stored in the frame.
#include "jit_veclift.hpp"
// A build without the JIT (jit_veclift.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND
#include "jit_veclift_emit.hpp"

#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/wasm.hpp>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <pthread.h>
#endif

namespace stanli {
namespace ir {
namespace cppjit {

using mj::Type;
using mj::Value;
using Sig = mj::Sig;

const char* kind_name(OpKind k) {
  static const char* names[] = {
      "Const",       "Arg",         "Unary",        "Binary",
      "Ternary",     "Cmp",         "Select",       "Cast",
      "Extract",     "Insert",      "Gather",       "ScatterAdd",
      "Broadcast",   "Reshape",     "Concat",       "Reduce",
      "CallKernel",  "For",         "While",        "If",
      "Yield",       "TargetAdd",   "Reject",       "FatalError",
      "Print",       "Rng",         "TapePushF64",  "TapePopF64",
      "TapePushBit", "TapePopBit",  "TapePushTrip", "TapePopTrip",
      "TapeReadF64", "TapeReadBit", "TapeReadTrip", "AdjAccum",
      "AdjZero",     "AdjRead",     "Copy",         "CheckIndex",
      "DotRun",      "CustomVjp"};
  return (size_t)k < sizeof names / sizeof *names ? names[(size_t)k] : "?";
}

// ===========================================================================
// Driver
// ===========================================================================

uint64_t fork_epoch() noexcept { return mj::fork_epoch(); }

bool target_supported() noexcept {
#if defined(__wasm__)
  return true;
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
    defined(_M_X64)
  return mj::host_can_run(mj::Target::host());
#else
  return false;
#endif
}

bool built() noexcept { return target_supported(); }

bool exec_available() noexcept {
#if defined(__wasm__)
  return false;
#else
  if (!target_supported()) return false;
  // The answer for one fork epoch: a child may live under other limits.
  static std::atomic<uint64_t> probed{0};
  static std::atomic<bool> ok{false};
  const uint64_t epoch = fork_epoch();
  if (probed.load(std::memory_order_acquire) == epoch)
    return ok.load(std::memory_order_relaxed);
  bool can = false;
  try {
    // One return instruction, installed and released, never run.
    mj::Code probe;
    probe.target = mj::Target::host();
    if (probe.target.isa == mj::Isa::A64)
      probe.bytes = {0xc0, 0x03, 0x5f, 0xd6};  // ret
    else
      probe.bytes = {0xc3};  // ret
    mj::ExecMem mem;
    can = mj::install(probe, mem, nullptr);
    mj::release(mem);
  } catch (...) {
    can = false;
  }
  ok.store(can, std::memory_order_relaxed);
  probed.store(epoch, std::memory_order_release);
  return can;
#endif
}

namespace {
// veclift::compile, for ARM64 and x86-64. An Emscripten build emits only
// WebAssembly (compile_wasm); leaving the native code generator unreferenced
// there lets the linker drop it and both native backends from stanli.wasm.
bool native_compile(const mj::Function& fn, const mj::Target& t, mj::Code& out,
                    std::string* err, const mj::CompileOptions& opt = {},
                    mj::CompileTimes* times = nullptr) {
#if defined(__wasm__)
  (void)fn, (void)t, (void)out, (void)opt, (void)times;
  if (err) *err = "this build emits WebAssembly only";
  return false;
#else
  return mj::compile(fn, t, out, err, opt, times);
#endif
}

// veclift::compile_wasm, for an Emscripten build. Elsewhere the target is
// never WebAssembly; leaving the WebAssembly emitter unreferenced there lets
// the linker drop it, and lets the R package leave its source out.
bool wasm_compile(const std::vector<mj::WasmFunc>& fns,
                  const mj::WasmOptions& opt, mj::WasmModule& out,
                  std::string* err) {
#if defined(__wasm__)
  return mj::compile_wasm(fns, opt, out, err);
#else
  (void)fns, (void)opt, (void)out;
  if (err) *err = "this build emits native code only";
  return false;
#endif
}

const Sig kEntrySig{Type::I32, {Type::I64, Type::I64}, 0b11};

// The target: the host's best tier, or the one that the debug switch
// STANLI_CPP_JIT_TARGET names (sse2, sse41, avx2, avx512 on x86-64) when the
// host can run it. An Emscripten build emits WebAssembly with SIMD128.
mj::Target pick_target() {
#if defined(__wasm__)
  return mj::Target::wasm_simd128();
#else
  mj::Target t = mj::Target::host();
  const char* v = debug_env("STANLI_CPP_JIT_TARGET");
  if (!v || t.isa != mj::Isa::X64) return t;
  const std::string s(v);
  mj::Target want = t;
  if (s == "sse2")
    want = mj::Target::x64_sse2(t.abi);
  else if (s == "sse41")
    want = mj::Target::x64_sse41(t.abi);
  else if (s == "avx2")
    want = mj::Target::x64_avx2(t.abi);
  else if (s == "avx512")
    want = mj::Target::x64_avx512(t.abi);
  return mj::host_can_run(want) ? want : t;
#endif
}

// The Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN), step for step as the
// runner computes a Jacobian, so that both give the same bits.
// (frame, base, io) -> status: load the inputs, start from an empty tape
// with lp = lp_adj = 0 and mode 0, run the forward at `fwd`, copy its
// results; then per result element zero
// the cells that the backward can touch, rewind the tape, seed the
// element's cell with 1, run the backward at `bwd` and write the row.
bool build_jacobian(const JacPlan& plan, const mj::Target& target,
                    const void* fwd, const void* bwd, mj::Code& out,
                    std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(),
                Sig{Type::I32, {Type::I64, Type::I64, Type::I64}, 0b111});
  const Value frame = b.arg(0), base = b.arg(1), io = b.arg(2);
  const mj::Block fail = b.block({Type::I32});
  b.set_cold(fail);
  // Runs the entry at `at`; a nonzero status returns it.
  const auto call = [&](const void* at) {
    const Value st = b.call(at, kEntrySig, {frame, base});
    const mj::Block ok = b.block();
    b.br_cond(b.cmp(mj::Cond::Ne, st, b.ci32(0)), fail, {st}, ok, {});
    b.set_block(ok);
  };
  // dst[0, n) = src[0, n), or +0.0 without src. Up to 64 elements as
  // stores (a callback's arrays are often a few dozen cells, where a call
  // costs more), longer runs through the bulk helpers.
  const auto fill = [&](Value dst, const Value* src, int64_t n) {
    if (n <= 0) return;
    if (n > 64) {
      if (src)
        b.call((const void*)&h_copy, mj::sig_of(&h_copy),
               {dst, *src, b.ci64(n)});
      else
        b.call((const void*)&h_zero, mj::sig_of(&h_zero), {dst, b.ci64(n)});
      return;
    }
    const Value z = b.cf64(0.0);
    for (int32_t j = 0; j < (int32_t)n; ++j)
      b.store(src ? b.load(Type::F64, *src, 8 * j) : z, dst, 8 * j);
  };
  const auto at = [&](Value p, int64_t bytes) {
    return bytes == 0 ? p : b.add(p, b.ci64(bytes));
  };
  const Value vals = b.load(Type::I64, frame, fo::vals);
  const Value adj = b.load(Type::I64, frame, fo::adj);
  const Value inputs = b.load(Type::I64, io, 0);
  for (size_t p = 0; p < plan.params.size(); ++p) {
    const Value src = b.load(Type::I64, inputs, (int32_t)(8 * p));
    fill(at(vals, 8 * plan.params[p].off), &src, plan.params[p].len);
  }
  for (int32_t f :
       {fo::tape_f64_top, fo::tape_f64_cursor, fo::tape_bit_top,
        fo::tape_bit_cursor, fo::tape_trip_top, fo::tape_trip_cursor})
    b.store(b.ci64(0), frame, f);
  b.store(b.cf64(0.0), frame, fo::lp);
  b.store(b.cf64(0.0), frame, fo::lp_adj);
  b.store(b.ci32(0), frame, fo::mode);
  call(fwd);
  // The forward's results.
  const Value results = b.load(Type::I64, io, 8);
  const mj::Block copy = b.block(), sweeps = b.block();
  b.br_cond(b.cmp(mj::Cond::Ne, results, b.ci64(0)), copy, {}, sweeps, {});
  b.set_block(copy);
  int64_t res_at = 0;
  for (const JacPlan::Io& r : plan.results) {
    const Value src = at(vals, 8 * r.off);
    fill(at(results, 8 * res_at), &src, r.len);
    res_at += r.len;
  }
  b.br(sweeps);
  b.set_block(sweeps);
  // Each parameter's row 0 and row stride in bytes (null: skipped).
  const Value cols = b.load(Type::I64, io, 16);
  const Value strides = b.load(Type::I64, io, 24);
  std::vector<std::pair<Value, Value>> sinks;
  for (size_t p = 0; p < plan.params.size(); ++p) {
    const Value dst = b.load(Type::I64, cols, (int32_t)(8 * p));
    const Value stride = b.load(Type::I64, strides, (int32_t)(8 * p));
    sinks.push_back({dst, b.shl(stride, b.ci64(3))});
  }
  int64_t row_base = 0;
  for (const JacPlan::Io& r : plan.results) {
    if (r.len == 0) continue;
    const mj::Block head = b.block({Type::I64});
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    const Value k = b.param(head, 0);
    // A sweep from zero in every cell that it can touch.
    for (const AdjRange& z : plan.zero)
      fill(at(adj, 8 * z.begin), nullptr, z.end - z.begin);
    for (const auto& tc :
         {std::make_pair(fo::tape_f64_top, fo::tape_f64_cursor),
          std::make_pair(fo::tape_bit_top, fo::tape_bit_cursor),
          std::make_pair(fo::tape_trip_top, fo::tape_trip_cursor)})
      b.store(b.load(Type::I64, frame, tc.first), frame, tc.second);
    if (r.cell >= 0)
      b.store(b.cf64(1.0), at(b.add(adj, b.shl(k, b.ci64(3))), 8 * r.cell), 0);
    call(bwd);
    const Value row = b.add(k, b.ci64(row_base));
    for (size_t p = 0; p < plan.params.size(); ++p) {
      const mj::Block write = b.block(), next = b.block();
      b.br_cond(b.cmp(mj::Cond::Ne, sinks[p].first, b.ci64(0)), write, {}, next,
                {});
      b.set_block(write);
      const Value dst = b.add(sinks[p].first, b.mul(row, sinks[p].second));
      const int64_t c = plan.params[p].cell;
      const Value src = c >= 0 ? at(adj, 8 * c) : Value{};
      fill(dst, c >= 0 ? &src : nullptr, plan.params[p].len);
      b.br(next);
      b.set_block(next);
    }
    const Value k1 = b.add(k, b.ci64(1));
    const mj::Block exit = b.block();
    b.br_cond(b.cmp(mj::Cond::Lt, k1, b.ci64(r.len)), head, {k1}, exit, {});
    b.set_block(exit);
    row_base += r.len;
  }
  b.ret(b.ci32(0));
  b.set_block(fail);
  b.ret(b.param(fail, 0));
  return native_compile(fn, target, out, err);
}
}  // namespace

Code::~Code() {
#ifndef STANLI_NO_STDIO
  for (const auto& c : block_counts)
    std::fprintf(
        stderr,
        "cppjit-blockcount: op=%u entries=%llu check_fails=%llu "
        "blocks=%llu replays=%llu\n",
        c->op, (unsigned long long)__atomic_load_n(&c->n[0], __ATOMIC_RELAXED),
        (unsigned long long)__atomic_load_n(&c->n[1], __ATOMIC_RELAXED),
        (unsigned long long)__atomic_load_n(&c->n[2], __ATOMIC_RELAXED),
        (unsigned long long)__atomic_load_n(&c->n[3], __ATOMIC_RELAXED));
#endif
}

namespace {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Serialize Code::installs mutation against fork() so a child can never
// snapshot another thread mid-push_back() reallocation.
pthread_mutex_t g_install_mu = PTHREAD_MUTEX_INITIALIZER;
std::once_flag g_install_atfork_once;
void install_atfork_prepare() { pthread_mutex_lock(&g_install_mu); }
void install_atfork_release() { pthread_mutex_unlock(&g_install_mu); }
struct InstallGuard {
  InstallGuard() noexcept {
    std::call_once(g_install_atfork_once, [] {
      pthread_atfork(install_atfork_prepare, install_atfork_release,
                     install_atfork_release);
    });
    pthread_mutex_lock(&g_install_mu);
  }
  ~InstallGuard() noexcept { pthread_mutex_unlock(&g_install_mu); }
};
#else
struct InstallGuard {
  static std::mutex& mu() {
    static auto* m = new std::mutex();
    return *m;
  }
  InstallGuard() noexcept { mu().lock(); }
  ~InstallGuard() noexcept { mu().unlock(); }
};
#endif
template <typename Fn>
void walk_region_ops(const Module& m, RegionId root, Fn&& fn) {
  std::vector<RegionId> stack{root};
  while (!stack.empty()) {
    const Region& g = m.region(stack.back());
    stack.pop_back();
    if (!fn(g)) return;
    for (OpId k : g.ops) {
      const Op& o = m.op(k);
      for (uint16_t q = 0; q < o.n_regions; ++q)
        stack.push_back(o.region_id(q));
    }
  }
}
}  // namespace

const ExecMem* Code::current() const noexcept {
  if (target.isa == mj::Isa::Wasm) return nullptr;  // JavaScript runs it
  const ExecMem* e = exec.load(std::memory_order_acquire);
  if (e && is_current(*e)) return e;
  // First run after a fork (or a refused install): install the code again.
  InstallGuard lock;
  e = exec.load(std::memory_order_relaxed);
  if (e && is_current(*e)) return e;
  try {
    auto fresh = std::make_unique<ExecMem>();
    std::string err;
    int first = -1;
    int last = -1;
    size_t count = 0;
    for (int k = 0; k < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++k) {
      if (!has[k]) continue;
      if (first < 0) first = k;
      last = k;
      ++count;
    }
    size_t udf_count = 0;
    for (size_t s = 0; s < udf_fn.size(); ++s)
      if (s < udf_has.size() && udf_has[s]) ++udf_count;
    if (count > 0 || udf_count > 0) {
      // Pack all present entries and compiled callable_udfs into a single W^X
      // slab (one OS mapping, mprotect / RtlAddFunctionTable, and icache
      // flush). Avoid copying Code buffers in the common no-UDF contiguous
      // case.
      if (udf_count == 0 && last - first + 1 == static_cast<int>(count)) {
        if (!fresh->slab.install(&fn[first], count, &err)) return nullptr;
      } else {
        std::vector<mj::Code> batch;
        batch.reserve(count + udf_count);
        for (int k = 0; k < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++k)
          if (has[k]) batch.push_back(fn[k]);
        for (size_t s = 0; s < udf_fn.size(); ++s)
          if (s < udf_has.size() && udf_has[s]) batch.push_back(udf_fn[s]);
        if (!fresh->slab.install(batch, &err)) return nullptr;
      }
      fresh->epoch = fresh->slab.get().epoch;
      size_t idx = 0;
      for (int k = 0; k < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++k) {
        if (!has[k]) continue;
        fresh->fn[k] = fresh->slab.entry(idx++);
#ifndef STANLI_NO_STDIO
        // Where the code of STANLI_CPP_JIT_DUMP_CODE runs (for perf samples).
        if (debug_env("STANLI_CPP_JIT_DUMP_CODE"))
          std::fprintf(stderr, "cpp_jit entry %d at %p, %zu bytes\n", k,
                       fresh->fn[k], fn[k].bytes.size());
#endif
      }
      fresh->udf_fn.assign(udf_fn.size(), nullptr);
      for (size_t s = 0; s < udf_fn.size(); ++s) {
        if (s >= udf_has.size() || !udf_has[s]) continue;
        fresh->udf_fn[s] = fresh->slab.entry(idx++);
#ifndef STANLI_NO_STDIO
        if (debug_env("STANLI_CPP_JIT_DUMP_CODE"))
          std::fprintf(stderr, "cpp_jit udf slot %zu at %p, %zu bytes\n", s,
                       fresh->udf_fn[s], udf_fn[s].bytes.size());
#endif
      }
    }
    // Without a Jacobian entry the runner computes Jacobians itself.
    mj::Code jc;
    if (jac && fresh->fn[0] && fresh->fn[1] &&
        build_jacobian(*jac, target, fresh->fn[0], fresh->fn[1], jc, &err))
      fresh->jac.install(jc, &err);
    installs.push_back(std::move(fresh));
    exec.store(installs.back().get(), std::memory_order_release);
    return installs.back().get();
  } catch (...) {
    return nullptr;
  }
}

Compiled compile(const Module& m,
                 const uint32_t want[STANLI_JIT_FUNCTION_ENTRY_COUNT],
                 const std::vector<AdjRange>* jacobian) {
  Compiled c;
  const auto t0 = std::chrono::steady_clock::now();
  if (!target_supported()) {
    c.error = "unsupported target";
    return c;
  }
  // Generated code addresses slots and adjoint cells with signed 32-bit
  // displacements from the frame's arrays. A frame whose byte offsets could
  // pass 2^31 (with room for a few vectors beyond a value's end) runs on the
  // interpreter instead.
  constexpr int64_t kMaxFrameElems = (INT32_MAX - 4096) / 8;
  bool too_big = m.n_vals > kMaxFrameElems;
  for (int e = 0; e < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++e)
    if (want[e] != kNone && want[e] < m.functions.size())
      too_big |= m.functions[want[e]].n_adj > kMaxFrameElems;
  if (too_big) {
    c.error = "frame too large for 32-bit displacements";
    return c;
  }
  try {
    auto code = std::make_shared<Code>();
    code->m = &m;
    const mj::Target target = pick_target();
    code->target = target;
    const bool has_state_stack =
        std::any_of(m.sites.begin(), m.sites.end(),
                    [](const KernelSite& s) { return s.state_stack; });
    auto has_call_udf = [&](uint32_t fi) {
      if (fi >= m.functions.size()) return false;
      bool found = false;
      walk_region_ops(m, m.functions[fi].body, [&](const Region& g) {
        for (OpId oi : g.ops)
          if (m.op(oi).kind == OpKind::CallUdf) {
            found = true;
            return false;
          }
        return true;
      });
      return found;
    };
    if (jacobian && !has_state_stack && want[0] != kNone && want[1] != kNone &&
        !has_dyn_types(m, want[0]) && !has_dyn_types(m, want[1]) &&
        !has_call_udf(want[0]) && !has_call_udf(want[1])) {
      auto plan = std::make_unique<JacPlan>();
      const Function& fwd = m.functions[want[0]];
      const Function& bwd = m.functions[want[1]];
      const auto io = [&](ValueId v) {
        JacPlan::Io x;
        x.off = m.val_offset[v.v];
        x.len = m.types[v.v].size();
        if (v.v < bwd.val_to_adj_cell.size() &&
            bwd.val_to_adj_cell[v.v] != kNone)
          x.cell = bwd.adj_cell_offset[bwd.val_to_adj_cell[v.v]];
        return x;
      };
      for (ValueId p : fwd.params) plan->params.push_back(io(p));
      for (ValueId r : fwd.results) plan->results.push_back(io(r));
      plan->zero = *jacobian;
      code->jac = std::move(plan);
    }
    // InterpRunner's prefill (stanlir_interp.cpp): the Const and Arg ops
    // whose slots the runner fills, and per value of two or more elements the
    // op whose pool or data kernels read in place.
    std::vector<uint8_t> skip = fill_once_ops(m);
    if (skip.empty()) skip.assign(m.num_ops(), 0);
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi) {
      if (skip[oi] != 2) continue;
      const Op op = m.op(OpId{oi});
      if (m.types[m.out(op, 0).v].is_dyn()) {
        skip[oi] = 0;
        continue;
      }
      const int64_t len = m.types[m.out(op, 0).v].size();
      if ((size_t)op.aux + (size_t)len > m.data_pool.size()) skip[oi] = 0;
    }
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi) {
      if (!skip[oi]) continue;
      const ValueId y = m.out(m.op(OpId{oi}), 0);
      if (m.types[y.v].is_dyn() || m.types[y.v].size() < 2) continue;
      if (code->source.empty()) code->source.assign(m.types.size(), -1);
      code->source[y.v] = (int32_t)oi;
    }
    c.stats.target =
        std::string(target.name()) + "/W" + std::to_string(target.f64_lanes());
    const bool dump = debug_env("STANLI_CPP_JIT_DUMP_IR") != nullptr;
    // The IR after veclift's optimizer, as the register allocator gets it.
    const bool dump_opt = debug_env("STANLI_CPP_JIT_DUMP_OPT") != nullptr;
    // Developer switches that turn veclift's loop passes off or enable IR
    // verification after each pass and register allocation.
    mj::CompileOptions copts;
    copts.passes.hoist = debug_env("STANLI_CPP_JIT_NO_HOIST") == nullptr;
    copts.verify_each = debug_env("STANLI_CPP_JIT_VERIFY") != nullptr;
    // Promotion keeps words in registers around loops. veclift promotes
    // the most accessed words of each register class, up to half of the
    // target's registers of that class, so it runs on x86-64 too.
    copts.passes.promote = debug_env("STANLI_CPP_JIT_NO_PROMOTE") == nullptr;
    // Bytes to align hot loop headers to (default: veclift's choice).
    if (const char* la = debug_env("STANLI_CPP_JIT_LOOP_ALIGN"))
      copts.loop_align = std::atoi(la);
    const bool print_times = debug_env("STANLI_CPP_JIT_TIMES") != nullptr;
    // A WebAssembly target compiles every entry into one module below.
    const bool wasm = target.isa == mj::Isa::Wasm;
    std::vector<mj::Function> wasm_fns;
    std::vector<int> wasm_entries;
    for (int e = 0; e < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++e) {
      if (want[e] == kNone) continue;
      const auto tb = std::chrono::steady_clock::now();
      Emitter em(m, want[e], *code, c.stats, skip, target);
      mj::Function fn;
      const bool built = em.build(fn);
      const double build_us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - tb)
                                  .count();
      if (!built) {
        c.error = "emit: " + em.error();
        return c;
      }
#ifndef STANLI_NO_STDIO
      if (dump) std::fprintf(stderr, "%s\n", mj::dump(fn).c_str());
      if (dump_opt) {
        mj::Function o = fn;
        mj::optimize(o, copts.passes);
        std::fprintf(stderr, "%s\n", mj::dump(o).c_str());
      }
#else
      (void)dump;
      (void)dump_opt;
#endif
      if (wasm) {
        wasm_fns.push_back(std::move(fn));
        wasm_entries.push_back(e);
        continue;
      }
      std::string err;
      mj::CompileTimes times;
      if (!native_compile(fn, target, code->fn[e], &err, copts, &times)) {
        c.error = "veclift: " + err;
        return c;
      }
      code->has[e] = true;
      c.stats.code_bytes += code->fn[e].bytes.size();
#ifndef STANLI_NO_STDIO
      if (print_times)
        std::fprintf(stderr,
                     "cpp_jit entry %d: %zu insts, %zu blocks; us: build %.0f "
                     "verify %.0f opt %.0f regalloc %.0f emit %.0f\n",
                     e, fn.insts.size(), fn.blocks.size(), build_us,
                     times.verify, times.opt, times.regalloc, times.emit);
      // The raw machine code, for llvm-objdump -D -b binary.
      if (const char* path = debug_env("STANLI_CPP_JIT_DUMP_CODE")) {
        const std::string name = std::string(path) + "." + std::to_string(e);
        if (FILE* f = std::fopen(name.c_str(), "wb")) {
          std::fwrite(code->fn[e].bytes.data(), 1, code->fn[e].bytes.size(), f);
          std::fclose(f);
        }
      }
#else
      (void)print_times;
      (void)build_us;
#endif
    }
    if (wasm) {
      std::vector<mj::WasmFunc> funcs;
      for (size_t i = 0; i < wasm_fns.size(); ++i)
        funcs.push_back(
            mj::WasmFunc{&wasm_fns[i], "e" + std::to_string(wasm_entries[i])});
      mj::WasmOptions wopts;
      wopts.passes = copts.passes;
      mj::WasmModule mod;
      std::string err;
      if (!wasm_compile(funcs, wopts, mod, &err)) {
        c.error = "veclift: " + err;
        return c;
      }
      for (size_t i = 0; i < wasm_entries.size(); ++i) {
        code->has[wasm_entries[i]] = true;
        code->wasm_frame[wasm_entries[i]] = mod.frame_bytes[i];
      }
      code->wasm = std::move(mod.bytes);
      c.stats.code_bytes = code->wasm.size();
      c.stats.wasm_locals = mod.locals;
      c.stats.wasm_dispatched = mod.dispatched;
    } else {
      // Discover and compile all reachable callable_udf forward/backward
      // functions using an all-zero skip mask (UdfActivation does not run
      // InterpRunner's fill_once_ops prefill). Per-callee failures leave
      // udf_has[slot] == 0 so only that callee falls back to the trampoline.
      const size_t n_fns = m.functions.size();
      std::vector<uint8_t> queued(n_fns, 0);
      std::vector<uint32_t> work;
      auto enqueue_callees = [&](uint32_t fi) {
        if (fi >= n_fns) return;
        walk_region_ops(m, m.functions[fi].body, [&](const Region& g) {
          for (OpId oi : g.ops) {
            const Op op = m.op(oi);
            if (op.kind != OpKind::CallUdf) continue;
            if (op.sub != static_cast<uint16_t>(CallUdfMode::Forward) &&
                op.sub != static_cast<uint16_t>(CallUdfMode::Backward))
              continue;
            if (op.aux >= n_fns || !m.functions[op.aux].callable_udf) continue;
            const uint32_t target_fn =
                op.sub == static_cast<uint16_t>(CallUdfMode::Backward)
                    ? m.functions[op.aux].udf_bwd_fn
                    : op.aux;
            if (target_fn < n_fns && !queued[target_fn]) {
              queued[target_fn] = 1;
              work.push_back(target_fn);
            }
          }
          return true;
        });
      };
      for (int e = 0; e < STANLI_JIT_FUNCTION_ENTRY_COUNT; ++e)
        if (want[e] != kNone) enqueue_callees(want[e]);
      if (!work.empty()) {
        const std::vector<uint8_t> udf_skip(m.num_ops(), 0);
        code->udf_slot.assign(n_fns, kNone);
        for (size_t wi = 0; wi < work.size(); ++wi) {
          const uint32_t ufn = work[wi];
          enqueue_callees(ufn);
          const uint32_t slot = static_cast<uint32_t>(code->udf_fn.size());
          code->udf_slot[ufn] = slot;
          code->udf_fn.emplace_back();
          code->udf_has.push_back(0);
          if (m.functions[ufn].n_adj > kMaxFrameElems) continue;
          const auto tb = std::chrono::steady_clock::now();
          Emitter em(m, ufn, *code, c.stats, udf_skip, target,
                     /*udf_budget=*/true);
          mj::Function fn;
          if (!em.build(fn)) continue;
          const double build_us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - tb)
                                      .count();
#ifndef STANLI_NO_STDIO
          if (dump) std::fprintf(stderr, "%s\n", mj::dump(fn).c_str());
          if (dump_opt) {
            mj::Function o = fn;
            mj::optimize(o, copts.passes);
            std::fprintf(stderr, "%s\n", mj::dump(o).c_str());
          }
#else
          (void)dump;
          (void)dump_opt;
#endif
          std::string err;
          mj::CompileTimes times;
          if (!native_compile(fn, target, code->udf_fn[slot], &err, copts,
                              &times)) {
            code->udf_fn[slot] = mj::Code{};
            continue;
          }
          code->udf_has[slot] = 1;
          c.stats.code_bytes += code->udf_fn[slot].bytes.size();
#ifndef STANLI_NO_STDIO
          if (print_times)
            std::fprintf(
                stderr,
                "cpp_jit udf %u: %zu insts, %zu blocks; us: build %.0f "
                "verify %.0f opt %.0f regalloc %.0f emit %.0f\n",
                ufn, fn.insts.size(), fn.blocks.size(), build_us, times.verify,
                times.opt, times.regalloc, times.emit);
#else
          (void)print_times;
          (void)build_us;
#endif
        }
      }
      if (!code->current()) {
        c.error = "no executable memory";
        return c;
      }
    }
    c.code = std::move(code);
  } catch (const std::exception& e) {
    c.error = std::string("exception: ") + e.what();
  }
  c.stats.compile_us = std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
  return c;
}

EntryFn entry_fn(const Code& code, const ExecMem& e, int entry) noexcept {
  if (entry < 0 || entry >= STANLI_JIT_FUNCTION_ENTRY_COUNT ||
      !code.has[entry] || !e.fn[entry])
    return nullptr;
  return reinterpret_cast<EntryFn>(e.fn[entry]);
}

JacobianFn jacobian_fn(const ExecMem& e) noexcept {
  return e.jac.valid() ? e.jac.entry_as<JacobianFn>() : nullptr;
}

EntryFn entry_fn(const Code& code, int entry) noexcept {
  const ExecMem* e = code.current();
  return e ? entry_fn(code, *e, entry) : nullptr;
}

int32_t run(const Code& code, int entry, IrFrame& frame) noexcept {
  if (code.needs_own_data && code.m &&
      frame.data !=
          (code.m->data_pool.empty() ? nullptr : code.m->data_pool.data()))
    return -1;  // other data bound: the interpreter copies the Arg ops
  const EntryFn fn = entry_fn(code, entry);
  if (!fn) return -1;
  const int32_t rc = mj::call_entry(fn, &frame, nullptr);
  if (rc != 0) frame.lp_comp = 0.0;  // as run_vm_function leaves it
  return rc;
}

// ===========================================================================
// Emitter: setup and the deferral analysis
// ===========================================================================

Emitter::Emitter(const Module& m, uint32_t fn_idx, Code& code, Stats& st,
                 const std::vector<uint8_t>& skip, const mj::Target& target,
                 bool udf_budget)
    : m_(m),
      fn_(m.functions[fn_idx]),
      fn_idx_(fn_idx),
      code_(code),
      st_(st),
      skip_(skip),
      target_(target),
      W_(target.f64_lanes()),
      udf_budget_(udf_budget) {
  // Developer switches (STANLI_DEBUG_SWITCHES builds only).
  no_block_ = debug_env("STANLI_CPP_JIT_NO_BLOCK") != nullptr;
  list_ops_ = debug_env("STANLI_CPP_JIT_LIST") != nullptr;
  why_ = debug_env("STANLI_CPP_JIT_WHY") != nullptr;
  count_fb_ = debug_env("STANLI_CPP_JIT_COUNT") != nullptr;
  force_slow_ = debug_env("STANLI_CPP_JIT_FORCE_SLOW") != nullptr;
  fn_consts_ = collect_fn_consts(m, fn_);
  // A scalar Const that fill_once_ops marks (skip 1) is the only writer of
  // its slot, and the runner fills that slot once, so every function may
  // read it as its pool element. A callback's backward then sees the
  // forward's constant indices.
  for (uint32_t oi = 0; oi < (uint32_t)skip_.size(); ++oi) {
    if (skip_[oi] != 1) continue;
    const Op op = m.op(OpId{oi});
    const ValueId y = m.out(op, 0);
    if (!m.types[y.v].is_dyn() && m.types[y.v].size() == 1)
      fn_consts_.vals.emplace(y.v, m.pool[op.aux]);
  }
  collect_table_reads();
  build_alias_ranges();
}

void Emitter::collect_table_reads() {
  // The [least, greatest] element of each fill-once Const whose elements
  // are all ints that fit an I32, by the Const's value.
  const size_t nv = m_.types.size();
  std::vector<uint8_t> is_table;
  std::vector<std::pair<int64_t, int64_t>> tables;
  bool any_table = false;
  for (uint32_t oi = 0; oi < (uint32_t)skip_.size(); ++oi) {
    if (skip_[oi] != 1) continue;
    const Op op = m_.op(OpId{oi});
    const ValueId y = m_.out(op, 0);
    if (m_.types[y.v].is_dyn()) continue;
    const int64_t n = m_.types[y.v].size();
    int64_t lo = INT32_MAX, hi = INT32_MIN;
    bool ok = n >= 1;
    for (int64_t k = 0; ok && k < n; ++k) {
      const double x = m_.pool[op.aux + k];
      ok = x == std::trunc(x) && x >= INT32_MIN && x <= INT32_MAX;
      if (ok) {
        lo = std::min(lo, (int64_t)x);
        hi = std::max(hi, (int64_t)x);
      }
    }
    if (ok) {
      if (!any_table) {
        is_table.assign(nv, 0);
        tables.resize(nv);
        any_table = true;
      }
      is_table[y.v] = 1;
      tables[y.v] = {lo, hi};
    }
  }
  if (!any_table) return;
  // Every writer of a value here must be such an Extract: any other op,
  // region argument, function parameter or result takes it out (bad).
  std::vector<uint8_t> is_found(nv, 0);
  std::vector<std::pair<int64_t, int64_t>> found(nv);
  std::vector<uint8_t> bad(nv, 0);
  for (const Region& r : m_.regions)
    for (ValueId a : r.args) bad[a.v] = 1;
  for (const Function& f : m_.functions) {
    for (ValueId p : f.params) bad[p.v] = 1;
    for (ValueId r : f.results) bad[r.v] = 1;
  }
  for (uint32_t oi = 0; oi < (uint32_t)m_.num_ops(); ++oi) {
    const Op op = m_.op(OpId{oi});
    if (op.kind == OpKind::Extract && op.n_in == 2 && op.n_out == 1) {
      const ValueId y = m_.out(op, 0);
      const uint32_t tv = m_.in(op, 0).v;
      if (is_table[tv] && !m_.types[y.v].is_dyn() &&
          m_.types[y.v].size() == 1) {
        if (!is_found[y.v]) {
          is_found[y.v] = 1;
          found[y.v] = tables[tv];
        } else {
          found[y.v].first = std::min(found[y.v].first, tables[tv].first);
          found[y.v].second = std::max(found[y.v].second, tables[tv].second);
        }
        continue;
      }
    }
    for (int k = 0; k < op.n_out; ++k) bad[m_.out(op, k).v] = 1;
  }
  // A value whose slot another value shares (slots are reused across
  // lifetimes) is left out too, as fill_once_ops leaves such Consts out:
  // only then does its slot hold one of its tables' elements at every read.
  std::vector<std::pair<int64_t, int64_t>> by_start;
  for (uint32_t v = 0; v < (uint32_t)nv; ++v)
    if (m_.types[v].storage_doubles() > 0)
      by_start.emplace_back(m_.val_offset[v], (int64_t)v);
  std::sort(by_start.begin(), by_start.end());
  int64_t reach = INT64_MIN;
  for (size_t i = 0; i < by_start.size(); ++i) {
    const uint32_t v = (uint32_t)by_start[i].second;
    const int64_t off = by_start[i].first,
                  end = off + m_.types[v].storage_doubles();
    if (off < reach || (i + 1 < by_start.size() && by_start[i + 1].first < end))
      bad[v] = 1;
    reach = std::max(reach, end);
  }
  for (uint32_t v = 0; v < (uint32_t)nv; ++v) {
    if (is_found[v] && !bad[v]) {
      if (has_table_read_.empty()) {
        has_table_read_.assign(nv, 0);
        table_reads_.resize(nv);
      }
      has_table_read_[v] = 1;
      table_reads_[v] = found[v];
    }
  }
}

namespace {
// Sorts [begin, end) runs and merges the ones that overlap or touch.
std::vector<std::pair<int64_t, int64_t>> merge_runs(
    std::vector<std::pair<int64_t, int64_t>> r) {
  std::sort(r.begin(), r.end());
  std::vector<std::pair<int64_t, int64_t>> out;
  for (const auto& x : r) {
    if (!out.empty() && x.first <= out.back().second)
      out.back().second = std::max(out.back().second, x.second);
    else
      out.push_back(x);
  }
  return out;
}

// Whether [lo, hi) lies inside one run (1), outside every run (0), or
// partly in both (-1).
int covered(const std::vector<std::pair<int64_t, int64_t>>& runs, int64_t lo,
            int64_t hi) {
  // The first run that ends after lo.
  auto it =
      std::upper_bound(runs.begin(), runs.end(), lo,
                       [](int64_t x, const std::pair<int64_t, int64_t>& r) {
                         return x < r.second;
                       });
  if (it == runs.end() || it->first >= hi) return 0;
  return it->first <= lo && hi <= it->second ? 1 : -1;
}
template <typename T>
void sort_unique(std::vector<T>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

bool const_bounds(const FnConsts& fc, const Module& m, const Op& op,
                  int64_t& lo, int64_t& hi) {
  const auto clo = fc.vals.find(m.in(op, 0).v);
  const auto chi = fc.vals.find(m.in(op, 1).v);
  if (clo == fc.vals.end() || chi == fc.vals.end() ||
      !(std::fabs(clo->second) < 1e15 && std::fabs(chi->second) < 1e15))
    return false;
  lo = (int64_t)clo->second;
  hi = (int64_t)chi->second;
  return true;
}

bool changed_at_edge(const Env::value_type& kv, const Env& at_head,
                     const std::vector<int64_t>& keys) {
  if (!kv.second.dirty ||
      std::binary_search(keys.begin(), keys.end(), kv.first))
    return false;
  const auto h = at_head.find(kv.first);
  return h == at_head.end() || !(h->second.v == kv.second.v);
}
}  // namespace
// See kAliasFrame (jit_veclift_emit.hpp) for why these classes are
// disjoint.
void Emitter::build_alias_ranges() {
  std::vector<std::pair<int64_t, int64_t>> r;
  for (size_t v = 0; v < m_.types.size() && v < m_.val_offset.size(); ++v) {
    const int64_t n = m_.types[v].storage_doubles();
    if (n >= 2) r.push_back({m_.val_offset[v], m_.val_offset[v] + n});
  }
  vals_multi_ = merge_runs(std::move(r));
  r.clear();
  const std::vector<int64_t> len = compute_adj_cell_lengths(m_, fn_);
  for (size_t c = 0; c < len.size() && c < fn_.adj_cell_offset.size(); ++c)
    if (len[c] >= 2)
      r.push_back({fn_.adj_cell_offset[c], fn_.adj_cell_offset[c] + len[c]});
  adj_multi_ = merge_runs(std::move(r));
}

mj::MemTag Emitter::vtag(int64_t lo, int64_t hi) const {
  mj::MemTag t;
  if (lo < 0 || hi <= lo) return t;
  const int c = covered(vals_multi_, lo, hi);
  t.alias = c == 1 ? kAliasValsArray : c == 0 ? kAliasValsScalar : 0;
  t.movable = hi <= m_.n_vals;
  return t;
}

mj::MemTag Emitter::atag(int64_t lo, int64_t hi) const {
  mj::MemTag t;
  if (lo < 0 || hi <= lo) return t;
  const int c = covered(adj_multi_, lo, hi);
  t.alias = c == 1 ? kAliasAdjArray : c == 0 ? kAliasAdjScalar : 0;
  t.movable = hi <= fn_.n_adj;
  return t;
}

// The regions of function `f` (body first), with each region's parent.
void Emitter::walk_regions(const Function& f, std::vector<uint32_t>& order,
                           std::vector<int64_t>& parent) const {
  std::vector<uint32_t> todo{f.body.v};
  std::vector<uint8_t> walked(m_.regions.size(), 0);
  while (!todo.empty()) {
    const uint32_t r = todo.back();
    todo.pop_back();
    if (r >= walked.size() || walked[r]) continue;
    walked[r] = 1;
    order.push_back(r);
    for (OpId oi : m_.region(RegionId{r}).ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_regions; ++k) {
        const uint32_t sub = op.region_id(k).v;
        if (sub < parent.size() && parent[sub] < 0) parent[sub] = r;
        todo.push_back(sub);
      }
    }
  }
}

// Per function: def[v] = the region that defines v (by an op or as a region
// argument; -2 when it is defined twice); reads = (value, region) of every
// distinct operand.
void Emitter::defs_and_reads(
    const Function& f, const std::vector<uint32_t>& order,
    std::vector<int64_t>& def,
    std::vector<std::pair<uint32_t, uint32_t>>& reads) const {
  const size_t nv = def.size();
  const auto define = [&](uint32_t v, uint32_t r) {
    if (v < nv) def[v] = def[v] == -1 ? (int64_t)r : -2;
  };
  for (uint32_t r : order) {
    if (r != f.body.v)
      for (ValueId a : m_.region(RegionId{r}).args) define(a.v, r);
    for (OpId oi : m_.region(RegionId{r}).ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_out; ++k) define(out(op, k).v, r);
      for (int k = 0; k < op.n_in; ++k) {
        const uint32_t v = in(op, k).v;
        if (v >= nv) continue;
        bool seen = false;
        for (int q = 0; q < k; ++q) seen |= in(op, q).v == v;
        if (!seen) reads.push_back({v, r});
      }
    }
  }
}

bool Emitter::within(const std::vector<int64_t>& parent, int64_t r,
                     int64_t outer) const {
  for (int guard = 0; r >= 0 && guard < 256; ++guard, r = parent[(size_t)r])
    if (r == outer) return true;
  return false;
}

// Per value of this function: whether its store may be skipped once its
// readers have all been emitted, and how many of the function's ops read
// it. Functions share value ids (the joint gradient repeats the log
// density's ops), so the analysis is per function; a value that some
// function reads without defining it (Code::defer_shared) or that is a
// parameter or result of any function is always stored. Readers in
// regions nested in the value's own region are fine: they are emitted
// while the value's register is still live. Yields count as readers that
// are never emitted, so a yielded value is always stored.
void Emitter::build_defer() {
  const size_t nv = m_.types.size();
  if (code_.defer_shared.empty()) {
    std::vector<uint8_t> shared(nv, 0);
    for (const Function& g : m_.functions) {
      for (ValueId v : g.results)
        if (v.v < nv) shared[v.v] = 1;
      for (ValueId v : g.params)
        if (v.v < nv) shared[v.v] = 1;
      std::vector<uint32_t> order;
      std::vector<int64_t> gparent(m_.regions.size(), -1), def(nv, -1);
      std::vector<std::pair<uint32_t, uint32_t>> reads;
      walk_regions(g, order, gparent);
      defs_and_reads(g, order, def, reads);
      for (const auto& vr : reads)
        if (def[vr.first] < 0 || !within(gparent, vr.second, def[vr.first]))
          shared[vr.first] = 1;
    }
    code_.defer_shared = std::move(shared);
  }
  std::vector<uint32_t> order;
  std::vector<int64_t> parent(m_.regions.size(), -1), def(nv, -1);
  std::vector<std::pair<uint32_t, uint32_t>> reads;
  walk_regions(fn_, order, parent);
  defs_and_reads(fn_, order, def, reads);
  defer_.readers.assign(nv, 0);
  for (const auto& vr : reads) ++defer_.readers[vr.first];
  defer_.ok.assign(nv, 0);
  for (size_t v = 0; v < nv; ++v)
    defer_.ok[v] = !code_.defer_shared[v] && def[v] >= 0 &&
                   defer_.readers[v] > 0 && !m_.types[v].is_dyn() &&
                   m_.types[v].size() == 1;
}

void Emitter::read_by(const Op& op) {
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId v = in(op, k);
    if (v.v >= remaining_.size()) continue;
    bool seen = false;
    for (int q = 0; q < k; ++q) seen |= in(op, q).v == v.v;
    if (!seen && remaining_[v.v] > 0) --remaining_[v.v];
  }
}

// ===========================================================================
// The function
// ===========================================================================

mj::Block Emitter::block(const std::vector<Type>& params, bool cold) {
  const mj::Block blk = b().block(params);
  if (cold) b().set_cold(blk);
  return blk;
}

bool Emitter::build(mj::Function& out) {
  mj::Builder builder(out, W_, kEntrySig);
  b_ = &builder;
  build_defer();
  plan_adj_read_aliases();
  remaining_ = defer_.readers;
  F_ = b().arg(0);
  V_ = load_ptr(F_, fo::vals, kFramePtrTag);
  A_ = load_ptr(F_, fo::adj, kFramePtrTag);
  // A failure returns 1 (fail_if, fail_now), and the caller zeroes
  // lp_comp, as run_vm_function does. What else the environment holds is
  // not stored: a failed call leaves vals as the interpreter would not, and
  // nothing reads them.
  // The function's own target compensation (kCompensated TargetAdds) starts
  // at zero and is added to lp when it returns; lp_comp then gets back its
  // caller's value.
  outer_comp_ = b().load(Type::F64, F_, fo::lp_comp, kFrameTag);
  putk(kKeyLpComp, cf(0.0));
  emit_fill_ctxs();
  OpId y;
  emit_region(fn_.body, &y, 0);
  if (!err_.empty()) return false;
  const Value lp = b().add(getk(kKeyLp), getk(kKeyLpComp));
  putk(kKeyLp, lp);
  putk(kKeyLpComp, outer_comp_);
  flush();
  b().ret(ci32(0));
  b_ = nullptr;
  return err_.empty();
}

// ===========================================================================
// The environment
// ===========================================================================

int32_t Emitter::key_disp(int64_t key) const {
  switch (key) {
    case kKeyLp:
      return fo::lp;
    case kKeyLpComp:
      return fo::lp_comp;
    case kKeyTapeTop:
      return fo::tape_f64_top;
    case kKeyTapeCur:
      return fo::tape_f64_cursor;
    case kKeyTapeBase:
      return fo::tape_f64;
    default:
      return (int32_t)(key * 8);
  }
}

Value Emitter::load_key(int64_t key) {
  if (key >= 0 && key * 8 > INT32_MAX) {
    fail("vals offset out of range");
    return cf(0.0);
  }
  if (key == kKeyTapeBase)
    return load_ptr(key_base(key), key_disp(key), key_tag(key));
  return b().load(key_type(key), key_base(key), key_disp(key), key_tag(key));
}

mj::MemTag Emitter::key_tag(int64_t key) const {
  return key >= 0 ? vtag(key, key + 1) : kFrameTag;
}

void Emitter::store_key(int64_t key, Value v) {
  if (key == kKeyTapeBase) return;  // never written by generated code
  if (key >= 0 && key * 8 > INT32_MAX) {
    fail("vals offset out of range");
    return;
  }
  b().store(v, key_base(key), key_disp(key), key_tag(key));
}

Value Emitter::get(ValueId v, int64_t k) {
  if (is_dyn(v)) {
    fail("kDyn value accessed as F64 register");
    return cf(0.0);
  }
  if (L(v) == 1) {
    const auto c = fn_consts_.vals.find(v.v);
    if (c != fn_consts_.vals.end()) return cf(c->second);
  }
  const int64_t slot = voff(v) + k;
  const auto it = env_.find(slot);
  if (it != env_.end()) return it->second.v;
  const Value x = load_key(slot);
  env_[slot] = Ent{x, Value{}, false, false, kNone};
  return x;
}

bool Emitter::get_exact_int(ValueId v, int64_t k, Value* i) {
  if (is_dyn(v)) return false;
  if (L(v) == 1) {
    for (const LoopIv& iv : loop_ivs_)
      if (iv.v == v.v && iv.known && iv.lo >= INT32_MIN && iv.hi <= INT32_MAX) {
        *i = b().narrow(iv.ctr);
        return true;
      }
    const auto c = fn_consts_.vals.find(v.v);
    if (c != fn_consts_.vals.end()) {
      const double x = c->second;
      if (x >= INT32_MIN && x <= INT32_MAX && x == std::trunc(x)) {
        *i = ci32((int32_t)x);
        return true;
      }
      return false;
    }
  }
  const auto it = env_.find(voff(v) + k);
  if (it != env_.end() && it->second.i.valid() && it->second.iexact) {
    *i = it->second.i;
    return true;
  }
  return false;
}

Value Emitter::geti(ValueId v, int64_t k) {
  Value i;
  if (get_exact_int(v, k, &i)) return i;
  const Value x = get(v, k);
  if (L(v) == 1 && fn_consts_.vals.count(v.v)) {
    // static_cast<int> of a constant that is not an exact int.
    return b().f64_to_i32(x);
  }
  auto& e = env_[voff(v) + k];
  if (e.i.valid()) return e.i;
  // to_int is static_cast<int>, which truncates. Stan's ints are always in
  // range; out of range, the host's conversion and veclift's may differ.
  e.i = b().f64_to_i32(x);
  e.iexact = false;
  return e.i;
}

void Emitter::put(ValueId v, int64_t k, Value x, Value iv, bool exact) {
  if (is_dyn(v)) {
    fail("kDyn value stored as F64 register");
    return;
  }
  const int64_t slot = voff(v) + k;
  env_[slot] = Ent{x, iv, iv.valid() && exact, true, L(v) == 1 ? v.v : kNone};
}

Value Emitter::getk(int64_t key) {
  const auto it = env_.find(key);
  if (it != env_.end()) return it->second.v;
  const Value x = load_key(key);
  env_[key] = Ent{x, Value{}, false, false, kNone};
  return x;
}

void Emitter::putk(int64_t key, Value x) {
  env_[key] = Ent{x, Value{}, false, true, kNone};
}

void Emitter::flush() {
  for (auto it = env_.begin(); it != env_.end();) {
    Ent& e = it->second;
    if (e.dirty) {
      if (!needed(e)) {
        it = env_.erase(it);
        continue;
      }
      store_key(it->first, e.v);
      e.dirty = false;
    }
    ++it;
  }
}

void Emitter::flush_range(int64_t lo, int64_t hi) {
  for (auto it = env_.lower_bound(lo); it != env_.end() && it->first < hi;
       ++it) {
    Ent& e = it->second;
    if (e.dirty && needed(e)) {
      store_key(it->first, e.v);
      e.dirty = false;
    }
  }
}

void Emitter::forget_range(int64_t lo, int64_t hi) {
  env_.erase(env_.lower_bound(lo), env_.lower_bound(hi));
}

void Emitter::forget_frame() { env_.erase(env_.begin(), env_.lower_bound(0)); }

void Emitter::spill_all() {
  flush();
  env_.clear();
}

// ===========================================================================
// Calls
// ===========================================================================

Value Emitter::call_helper(const void* fn, const Sig& sig,
                           const std::vector<Value>& args) {
  flush();
  forget_frame();  // the callee may read or change lp and the tape
  last_adj_ = LastAdj{};
  return b().call(fn, sig, args);
}

Value Emitter::call_pure(const void* fn, const Sig& sig,
                         const std::vector<Value>& args) {
  return b().call(fn, sig, args);
}

Value Emitter::call_nomem(const void* fn, const Sig& sig,
                          const std::vector<Value>& args) {
  return b().call(fn, sig, args, /*nomem=*/true);
}

void Emitter::check_rc(Value rc) { fail_if(rc); }

// A TrapIf: no failure block with an edge from every check.
void Emitter::fail_if(Value cond) { b().trap_if(cond, 1); }

void Emitter::fail_now() { b().ret(ci32(1)); }

void Emitter::store_cold_lp() {
  for (int64_t k : {kKeyLp, kKeyLpComp}) {
    const auto it = env_.find(k);
    if (it != env_.end() && it->second.dirty) store_key(k, it->second.v);
  }
}

void Emitter::emit_throw_logic(const char* msg) {
  store_cold_lp();
  const Value rc = b().call((const void*)&h_throw_logic,
                            mj::sig_of(&h_throw_logic), {F_, ptr(msg)});
  check_rc(rc);
}

void Emitter::emit_throw_invalid_arg(const char* msg) {
  store_cold_lp();
  const Value rc = b().call((const void*)&h_throw_invalid_arg,
                            mj::sig_of(&h_throw_invalid_arg), {F_, ptr(msg)});
  check_rc(rc);
}

void Emitter::emit_throw_tape_underflow(int32_t which) {
  store_cold_lp();
  b().call((const void*)&h_throw_tape_underflow,
           mj::sig_of(&h_throw_tape_underflow), {F_, ci32(which)});
  fail_now();
}

// ===========================================================================
// Control flow
// ===========================================================================

void Emitter::join(std::vector<Arm> arms) {
  // Keys that every arm has: the same value stays; differing values that
  // memory may not hold become parameters. A key that only some arms have
  // is stored in those arms (when memory needs it) and forgotten. The arms'
  // environments are sorted, so one merge walk visits each key once, in
  // ascending order.
  const size_t n = arms.size();
  Env merged;
  std::vector<int64_t> params;
  std::vector<Type> types;
  std::vector<std::vector<Value>> pargs(n);  // per arm, the params' values
  std::vector<uint32_t> pval;                // the params' StanLIR values
  std::vector<std::vector<std::pair<int64_t, Value>>> stores(n);
  std::vector<Env::const_iterator> it(n);
  for (size_t q = 0; q < n; ++q) it[q] = arms[q].env.begin();
  std::vector<const Ent*> es(n);
  while (true) {
    bool any = false;
    int64_t key = 0;
    for (size_t q = 0; q < n; ++q)
      if (it[q] != arms[q].env.end() && (!any || it[q]->first < key)) {
        key = it[q]->first;
        any = true;
      }
    if (!any) break;
    size_t have = 0;
    for (size_t q = 0; q < n; ++q) {
      es[q] = nullptr;
      if (it[q] != arms[q].env.end() && it[q]->first == key) {
        es[q] = &it[q]->second;
        ++it[q];
        ++have;
      }
    }
    if (have == n) {
      const Ent& e0 = *es[0];
      bool same = true, dirty = false, same_val = true, same_i = true;
      bool exact = e0.iexact;
      for (size_t q = 0; q < n; ++q) {
        const Ent& e = *es[q];
        same &= e.v == e0.v;
        dirty |= e.dirty;
        same_val &= e.val == e0.val;
        same_i &= e.i == e0.i;
        exact &= e.iexact;
      }
      if (same) {
        merged.append(key, Ent{e0.v, same_i ? e0.i : Value{}, same_i && exact,
                               dirty, same_val ? e0.val : kNone});
        continue;
      }
      if (dirty) {
        params.push_back(key);
        types.push_back(key_type(key));
        for (size_t q = 0; q < n; ++q) pargs[q].push_back(es[q]->v);
        pval.push_back(same_val ? e0.val : kNone);
      }
      continue;  // clean everywhere: memory has it
    }
    for (size_t q = 0; q < n; ++q)
      if (es[q] && es[q]->dirty && needed(*es[q]))
        stores[q].push_back({key, es[q]->v});
  }
  const mj::Block j = block(types);
  for (size_t q = 0; q < n; ++q) {
    b().set_block(arms[q].blk);
    for (const auto& kv : stores[q]) store_key(kv.first, kv.second);
    b().br(j, pargs[q]);
  }
  b().set_block(j);
  for (size_t p = 0; p < params.size(); ++p)
    merged[params[p]] =
        Ent{b().param(j, (int)p), Value{}, false, true, pval[p]};
  env_ = std::move(merged);
}

void Emitter::scan_region(RegionId r, RegionInfo& ri,
                          std::vector<uint8_t>& defined,
                          std::vector<uint32_t>& touched) {
  const Region& reg = m_.region(r);
  const auto mark_def = [&](uint32_t v) {
    if (!defined[v]) {
      defined[v] = 1;
      touched.push_back(v);
    }
  };
  const auto write_val = [&](ValueId v) {
    if (wrote_buf_[v.v]) return;
    wrote_buf_[v.v] = 1;
    wrote_touched_.push_back(v.v);
    for (int64_t k = 0; k < slot_len(v); ++k) ri.writes.push_back(voff(v) + k);
  };
  for (ValueId a : reg.args) {
    mark_def(a.v);
    write_val(a);
  }
  for (OpId oi : reg.ops) {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = in(op, k);
      if (defined[v.v] || read_buf_[v.v] || fn_consts_.vals.count(v.v))
        continue;
      read_buf_[v.v] = 1;
      read_touched_.push_back(v.v);
      for (int64_t j = 0; j < slot_len(v); ++j)
        ri.reads_outside.push_back(voff(v) + j);
    }
    for (int k = 0; k < op.n_out; ++k) {
      mark_def(out(op, k).v);
      write_val(out(op, k));
    }
    if (is_dyn_op(op.kind) || op_has_dyn(op)) ri.helper = true;
    switch (op.kind) {
      case OpKind::TargetAdd:
        ri.writes.push_back(kKeyLp);
        ri.writes.push_back(kKeyLpComp);
        break;
      case OpKind::TapePushF64:
        ri.writes.push_back(kKeyTapeTop);
        ri.writes.push_back(kKeyTapeBase);
        break;
      case OpKind::TapePopF64:
        ri.writes.push_back(kKeyTapeTop);
        break;
      case OpKind::TapeReadF64:
        ri.writes.push_back(kKeyTapeCur);
        break;
      case OpKind::Const:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::CheckIndex:
      case OpKind::AdjRead:
      case OpKind::AdjZero:
      case OpKind::AdjAccum:
      case OpKind::DotRun:
      case OpKind::Insert:
      case OpKind::Yield:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
        break;
      default:
        ri.helper = true;
        break;
    }
    for (int k = 0; k < op.n_regions; ++k)
      scan_region(op.region_id(k), ri, defined, touched);
  }
}

const Emitter::RegionInfo& Emitter::region_info(RegionId r) {
  if (rinfo_.empty()) {
    rinfo_.resize(m_.regions.size());
    has_rinfo_.assign(m_.regions.size(), 0);
  }
  if (has_rinfo_[r.v]) return rinfo_[r.v];
  if (defined_buf_.size() < m_.types.size()) {
    defined_buf_.assign(m_.types.size(), 0);
    wrote_buf_.assign(m_.types.size(), 0);
    read_buf_.assign(m_.types.size(), 0);
  }
  RegionInfo& ri = rinfo_[r.v];
  defined_touched_.clear();
  wrote_touched_.clear();
  read_touched_.clear();
  scan_region(r, ri, defined_buf_, defined_touched_);
  for (uint32_t v : defined_touched_) defined_buf_[v] = 0;
  for (uint32_t v : wrote_touched_) wrote_buf_[v] = 0;
  for (uint32_t v : read_touched_) read_buf_[v] = 0;
  defined_touched_.clear();
  wrote_touched_.clear();
  read_touched_.clear();
  if (ri.helper) {
    // A helper may change lp and the tape (a fallback op, a kernel).
    for (int64_t k = kKeyMin; k < 0; ++k) ri.writes.push_back(k);
  }
  sort_unique(ri.writes);
  sort_unique(ri.reads_outside);
  has_rinfo_[r.v] = 1;
  return ri;
}

// The keys that a loop over regions `body` carries in header parameters:
// `must` (its loop-carried slots), and each key of the environment that
// the loop writes and that the body reads from outside, or that is a frame
// field. Other environment keys that the loop writes are stored (when
// memory needs them) and forgotten here.
std::vector<int64_t> Emitter::loop_keys(const std::vector<RegionId>& body,
                                        const std::vector<int64_t>& must) {
  std::vector<int64_t> writes, reads;
  bool helper = false;
  for (RegionId r : body) {
    const RegionInfo& ri = region_info(r);
    writes.insert(writes.end(), ri.writes.begin(), ri.writes.end());
    reads.insert(reads.end(), ri.reads_outside.begin(), ri.reads_outside.end());
    helper |= ri.helper;
  }
  sort_unique(writes);
  sort_unique(reads);
  // A body that calls helpers would store the dirty values on every trip.
  if (helper) flush();
  std::vector<int64_t> in_keys = must;
  sort_unique(in_keys);
  std::vector<int64_t> keys = in_keys;
  for (auto it = env_.begin(); it != env_.end();) {
    const int64_t key = it->first;
    if (!std::binary_search(writes.begin(), writes.end(), key) ||
        std::binary_search(in_keys.begin(), in_keys.end(), key)) {
      ++it;
      continue;
    }
    if (key < 0 || std::binary_search(reads.begin(), reads.end(), key)) {
      keys.push_back(key);
      ++it;
      continue;
    }
    if (it->second.dirty && needed(it->second)) store_key(key, it->second.v);
    it = env_.erase(it);
  }
  // lp: a body that adds to the target keeps it in a register.
  if (std::binary_search(writes.begin(), writes.end(), kKeyLp) && !helper &&
      !std::binary_search(in_keys.begin(), in_keys.end(), kKeyLp)) {
    keys.push_back(kKeyLp);
    keys.push_back(kKeyLpComp);
  }
  sort_unique(keys);
  return keys;
}

std::vector<int64_t> Emitter::int_keys(const ValueId* vs, size_t n) const {
  std::vector<int64_t> keys;
  for (size_t k = 0; k < n; ++k)
    if (!is_dyn(vs[k]) && L(vs[k]) == 1 && m_.type(vs[k]).elem == Elem::I32)
      keys.push_back(voff(vs[k]));
  sort_unique(keys);
  return keys;
}

Value Emitter::key_int(int64_t key) {
  const auto it = env_.find(key);
  if (it != env_.end() && it->second.i.valid() && it->second.iexact)
    return it->second.i;
  return b().f64_to_i32(it != env_.end() ? it->second.v : load_key(key));
}

mj::Block Emitter::loop_head(const std::vector<int64_t>& keys,
                             const std::vector<Type>& extra_t,
                             const std::vector<Value>& extra_v,
                             const std::vector<int64_t>& ints) {
  std::vector<Type> types = extra_t;
  std::vector<Value> args = extra_v;
  for (int64_t key : keys) {
    types.push_back(key_type(key));
    args.push_back(key < 0 ? getk(key)
                           : (env_.count(key) ? env_[key].v : getk(key)));
  }
  for (int64_t key : ints) {
    types.push_back(Type::I32);
    args.push_back(key_int(key));
  }
  const mj::Block head = block(types);
  b().br(head, args);
  b().set_block(head);
  for (size_t q = 0; q < keys.size(); ++q)
    env_[keys[q]] = Ent{b().param(head, (int)(extra_t.size() + q)), Value{},
                        false, true, kNone};
  // The i32 param is f64_to_i32 of the double, but not exact: an I32 value
  // need not hold an int (CheckIndex passes 1.5 through), and the body has
  // not been lowered yet to show that every back edge carries one.
  for (size_t q = 0; q < ints.size(); ++q) {
    Ent& e = env_[ints[q]];
    e.i = b().param(head, (int)(extra_t.size() + keys.size() + q));
    e.iexact = false;
  }
  return head;
}

std::vector<Value> Emitter::back_args(const std::vector<int64_t>& keys,
                                      const std::vector<int64_t>& ints) {
  std::vector<Value> args;
  for (int64_t key : keys) {
    const auto it = env_.find(key);
    args.push_back(it != env_.end() ? it->second.v : load_key(key));
  }
  for (int64_t key : ints) args.push_back(key_int(key));
  return args;
}

bool Emitter::arm_fails(RegionId r) const {
  for (OpId oi : m_.region(r).ops) {
    const OpKind k = m_.op(oi).kind;
    if (k == OpKind::Reject || k == OpKind::FatalError) return true;
    if (k == OpKind::Yield) return false;
  }
  return false;
}

bool Emitter::arm_empty(RegionId r) const {
  for (OpId oi : m_.region(r).ops) {
    const Op o = m_.op(oi);
    if (o.kind != OpKind::Yield || o.n_in != 0) return false;
  }
  return true;
}

bool Emitter::cold_if_shape(const Op& op) const {
  if (op.kind != OpKind::If || op.n_out != 0 || (op.law & kIfPushBit) ||
      L(in(op, 0)) != 1)
    return false;
  const RegionId r0 = op.region_id(0), r1 = op.region_id(1);
  return (arm_fails(r0) && arm_empty(r1)) || (arm_fails(r1) && arm_empty(r0));
}

Value Emitter::truth(ValueId v) {
  Value i;
  if (get_exact_int(v, 0, &i)) return i;
  return b().cmp(mj::Cond::Ne, get(v), cf(0.0));  // NaN is true
}

Value Emitter::truth01(ValueId v) {
  Value i;
  if (!get_exact_int(v, 0, &i))
    return b().cmp(mj::Cond::Ne, get(v), cf(0.0));  // NaN is true
  // A scalar compare, or And/Or of such, is already 0 or 1.
  const mj::Function& f = b().fn();
  auto flag = [&](auto&& self, uint32_t id, int d) -> bool {
    const mj::Inst& in = f.insts[id];
    if (in.op == mj::Op::Cmp) return true;
    return d > 0 && (in.op == mj::Op::And || in.op == mj::Op::Or) &&
           self(self, in.a, d - 1) && self(self, in.b, d - 1);
  };
  return flag(flag, i.id, 3) ? i : b().cmp(mj::Cond::Ne, i, ci32(0));
}

bool Emitter::emit_dyn_assign(const ValueId* src, const ValueId* dst, size_t n,
                              bool parallel) {
  if (n == 1 && is_dyn(src[0]) && is_dyn(dst[0])) {
    auto root_of = [&](ValueId v) {
      uint32_t r = v.v;
      while (r < m_.storage_of.size() && m_.storage_of[r] != r)
        r = m_.storage_of[r];
      return r;
    };
    const uint32_t rs = root_of(src[0]), rd = root_of(dst[0]);
    if (rs == rd) {
      const uint32_t dh = rd + 1;
      const Value sslot = b().add(V_, ci(voff(src[0]) * 8));
      const Value dptr = b().load(Type::I64, sslot, 0, {});
      const Value home = b().load(Type::I32, sslot, 28, {});
      const Value ok = b().band(b().cmp(mj::Cond::Ne, dptr, ci(0)),
                                b().cmp(mj::Cond::Eq, home, ci32((int32_t)dh)));
      const mj::Block slow = block({}, true), fast = block(), done = block();
      b().br_cond(ok, fast, {}, slow, {});
      b().set_block(slow);
      const Env saved = env_;
      flush_range(voff(src[0]), voff(src[0]) + slot_len(src[0]));
      flush_range(voff(dst[0]), voff(dst[0]) + slot_len(dst[0]));
      auto slot = std::make_unique<DynAssignSlot>();
      slot->fn_idx = fn_idx_;
      slot->parallel = parallel ? 1 : 0;
      slot->src.assign(src, src + n);
      slot->dst.assign(dst, dst + n);
      const Value rc =
          b().call((const void*)&h_dyn_assign, mj::sig_of(&h_dyn_assign),
                   {F_, ptr(slot.get())});
      code_.dyn_assigns.push_back(std::move(slot));
      check_rc(rc);
      b().br(done, {});
      b().set_block(fast);
      env_ = saved;
      if (voff(src[0]) != voff(dst[0])) {
        const Value dslot = b().add(V_, ci(voff(dst[0]) * 8));
        for (int32_t q = 0; q < 8; ++q)
          b().store(b().load(Type::I64, sslot, q * 8, {}), dslot, q * 8, {});
      }
      b().br(done, {});
      b().set_block(done);
      env_ = saved;
      forget_range(voff(dst[0]), voff(dst[0]) + slot_len(dst[0]));
      return true;
    }
  }
  for (size_t k = 0; k < n; ++k) {
    flush_range(voff(src[k]), voff(src[k]) + slot_len(src[k]));
    flush_range(voff(dst[k]), voff(dst[k]) + slot_len(dst[k]));
  }
  auto slot = std::make_unique<DynAssignSlot>();
  slot->fn_idx = fn_idx_;
  slot->parallel = parallel ? 1 : 0;
  slot->src.assign(src, src + n);
  slot->dst.assign(dst, dst + n);
  const Value rc = b().call((const void*)&h_dyn_assign,
                            mj::sig_of(&h_dyn_assign), {F_, ptr(slot.get())});
  code_.dyn_assigns.push_back(std::move(slot));
  check_rc(rc);
  for (size_t k = 0; k < n; ++k)
    forget_range(voff(dst[k]), voff(dst[k]) + slot_len(dst[k]));
  return true;
}

void Emitter::copy_values(const ValueId* src, const ValueId* dst, size_t n) {
  for (size_t k = 0; k < n; ++k) {
    if (is_dyn(src[k]) || is_dyn(dst[k])) {
      emit_dyn_assign(src, dst, n, false);
      return;
    }
  }
  for (size_t k = 0; k < n; ++k) {
    const int64_t len = L(dst[k]);
    if (voff(src[k]) == voff(dst[k])) continue;
    if (len <= kMaxUnroll) {
      for (int64_t j = 0; j < len; ++j) {
        const auto it = env_.find(voff(src[k]) + j);
        Value iv;
        bool exact = false;
        if (it != env_.end()) {
          iv = it->second.i;
          exact = it->second.iexact;
        }
        put(dst[k], j, get(src[k], j), iv, exact);
      }
    } else {
      flush_range(voff(src[k]), voff(src[k]) + len);
      forget_value(dst[k]);
      const Value d = b().add(V_, ci(voff(dst[k]) * 8));
      const Value s = b().add(V_, ci(voff(src[k]) * 8));
      call_pure((const void*)&h_copy, mj::sig_of(&h_copy), {d, s, ci(len)});
    }
  }
}

bool Emitter::sequential_ok(const ValueId* src, const ValueId* dst,
                            size_t n) const {
  auto slen = [&](ValueId v) { return m_.type(v).storage_doubles(); };
  for (size_t i = 0; i < n; ++i) {
    if (voff(src[i]) == voff(dst[i]) && slen(src[i]) == slen(dst[i])) continue;
    const int64_t d0 = voff(dst[i]), d1 = d0 + slen(dst[i]);
    for (size_t j = i + 1; j < n; ++j) {
      const int64_t s0 = voff(src[j]), s1 = s0 + slen(src[j]);
      if (d0 < s1 && s0 < d1) return false;
    }
  }
  return true;
}

// Copies src to dst as one parallel assignment, such as a loop that yields
// its carried values in another order. Short values go through registers;
// longer overlapping values go through h_copy_parallel.
void Emitter::copy_values_parallel(const ValueId* src, const ValueId* dst,
                                   size_t n) {
  bool any_dyn = false;
  for (size_t k = 0; k < n; ++k)
    if (is_dyn(src[k]) || is_dyn(dst[k])) any_dyn = true;
  if (any_dyn) {
    auto root_of = [&](ValueId v) {
      uint32_t r = v.v;
      while (r < m_.storage_of.size() && m_.storage_of[r] != r)
        r = m_.storage_of[r];
      return r;
    };
    bool fast_ok = n > 0 && sequential_ok(src, dst, n);
    for (size_t k = 0; fast_ok && k < n; ++k) {
      if (is_dyn(src[k]) || is_dyn(dst[k])) {
        if (!is_dyn(src[k]) || !is_dyn(dst[k]) ||
            m_.type(src[k]).rank != m_.type(dst[k]).rank ||
            root_of(src[k]) != root_of(dst[k]))
          fast_ok = false;
      } else if (voff(src[k]) != voff(dst[k])) {
        fast_ok = false;
      }
    }
    if (!fast_ok) {
      emit_dyn_assign(src, dst, n, true);
      return;
    }
    Value ok = ci32(1);
    for (size_t k = 0; k < n; ++k) {
      if (!is_dyn(dst[k])) continue;
      const Value slot = b().add(V_, ci(voff(src[k]) * 8));
      const Value rank = b().load(Type::I32, slot, 24, {});
      const Value home = b().load(Type::I32, slot, 28, {});
      const uint32_t dst_home = root_of(dst[k]) + 1;
      ok = b().band(
          ok, b().band(b().cmp(mj::Cond::Eq, rank,
                               ci32((int32_t)m_.type(dst[k]).rank)),
                       b().cmp(mj::Cond::Eq, home, ci32((int32_t)dst_home))));
    }
    const mj::Block slow = block({}, true), fast = block(), done = block();
    b().br_cond(ok, fast, {}, slow, {});
    b().set_block(slow);
    const Env saved = env_;
    emit_dyn_assign(src, dst, n, true);
    b().br(done, {});
    b().set_block(fast);
    env_ = saved;
    for (size_t k = 0; k < n; ++k) {
      if (!is_dyn(dst[k]) || voff(src[k]) == voff(dst[k])) continue;
      const Value sslot = b().add(V_, ci(voff(src[k]) * 8));
      const Value dslot = b().add(V_, ci(voff(dst[k]) * 8));
      for (int32_t q = 0; q < 8; ++q)
        b().store(b().load(Type::I64, sslot, q * 8, {}), dslot, q * 8, {});
    }
    b().br(done, {});
    b().set_block(done);
    env_ = saved;
    for (size_t k = 0; k < n; ++k)
      if (is_dyn(dst[k])) forget_value(dst[k]);
    return;
  }
  if (sequential_ok(src, dst, n)) {
    copy_values(src, dst, n);
    return;
  }
  bool fits_regs = true;
  for (size_t k = 0; k < n; ++k)
    if (L(dst[k]) > kMaxUnroll) {
      fits_regs = false;
      break;
    }
  if (fits_regs) {
    struct Lane {
      Value v, i;
      bool exact = false;
    };
    std::vector<std::vector<Lane>> got(n);
    for (size_t k = 0; k < n; ++k) {
      const int64_t len = L(dst[k]);
      got[k].resize((size_t)len);
      for (int64_t j = 0; j < len; ++j) {
        Lane& g = got[k][(size_t)j];
        const auto it = env_.find(voff(src[k]) + j);
        if (it != env_.end()) {
          g.i = it->second.i;
          g.exact = it->second.iexact;
        }
        g.v = get(src[k], j);
      }
    }
    for (size_t k = 0; k < n; ++k)
      for (int64_t j = 0; j < L(dst[k]); ++j) {
        const Lane& g = got[k][(size_t)j];
        put(dst[k], j, g.v, g.i, g.exact);
      }
    return;
  }
  auto slot = std::make_unique<CopyParallelSlot>();
  slot->pairs.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    const int64_t len = L(dst[k]);
    if (len <= 0) continue;
    flush_range(voff(src[k]), voff(src[k]) + len);
    flush_range(voff(dst[k]), voff(dst[k]) + len);
    slot->pairs.push_back(CopyPair{voff(dst[k]), voff(src[k]), len});
  }
  if (slot->pairs.empty()) return;
  const Value rc =
      b().call((const void*)&h_copy_parallel, mj::sig_of(&h_copy_parallel),
               {F_, ptr(slot.get())});
  code_.copy_parallels.push_back(std::move(slot));
  check_rc(rc);
  for (size_t k = 0; k < n; ++k) forget_value(dst[k]);
}

// An If whose one arm fails and whose other arm is empty: a test and a
// branch to a cold block, which stores what memory needs, runs the arm
// (which raises the error) and fails.
bool Emitter::lower_cold_if(const Op& op, int depth) {
  if (!cold_if_shape(op)) return false;
  const RegionId r0 = op.region_id(0), r1 = op.region_id(1);
  const bool then_fails = arm_fails(r0) && arm_empty(r1);
  Value c = truth(in(op, 0));
  if (!then_fails) c = b().cmp(mj::Cond::Eq, c, ci32(0));
  const mj::Block cold = block({}, true), cont = block();
  b().br_cond(c, cold, {}, cont, {});
  const Env saved = env_;
  const TapeNeed saved_c = tape_credit_;
  tape_credit_ = {};
  b().set_block(cold);
  OpId y;
  emit_region(then_fails ? r0 : r1, &y, depth);
  if (!err_.empty()) return true;
  fail_now();
  b().set_block(cont);
  env_ = saved;
  tape_credit_ = saved_c;
  return true;
}

bool Emitter::lower_if(const Op& op, int depth) {
  if (lower_cold_if(op, depth)) return true;
  if (L(in(op, 0)) != 1) return false;
  const Value c = truth(in(op, 0));
  const mj::Block t = block(), f = block();
  b().br_cond(c, t, {}, f, {});
  const Env before = env_;
  const TapeNeed before_c = tape_credit_;
  TapeNeed arm_c[2];
  std::vector<Arm> arms;
  for (int q = 0; q < 2; ++q) {
    b().set_block(q == 0 ? t : f);
    env_ = before;
    tape_credit_ = before_c;
    OpId y;
    emit_region(op.region_id(q), &y, depth);
    if (!err_.empty()) return true;
    arm_c[q] = tape_credit_;
    if (op.n_out > 0) {
      if (!y.valid()) return fail("if without yield"), true;
      copy_values_parallel(&m_.operands[m_.op(y).first_in],
                           &m_.operands[op.first_out], op.n_out);
    }
    arms.push_back(Arm{b().current(), env_});
  }
  join(std::move(arms));
  tape_credit_ = {std::min(arm_c[0].f64, arm_c[1].f64),
                  std::min(arm_c[0].bit, arm_c[1].bit),
                  std::min(arm_c[0].trip, arm_c[1].trip)};
  if (op.law & kIfPushBit) push_tape_bit(in(op, 0));
  return true;
}

// TapeArena::push_bit and push_trip. The tops, caps and array pointers are
// frame fields that helpers change (kFrameTag, not readonly); the bit and
// trip arrays are not in a class (kAliasFrame).
void Emitter::push_bit_or_trip(int32_t top_at, int32_t cap_at,
                               FunctionRef<void(Value)> fast,
                               FunctionRef<Value()> slow) {
  int64_t& credit =
      (top_at == fo::tape_bit_top) ? tape_credit_.bit : tape_credit_.trip;
  if (!force_slow_ && credit >= 1) {
    --credit;
    const Value top = b().load(Type::I64, F_, top_at, kFrameTag);
    fast(top);
    b().store(b().add(top, ci(1)), F_, top_at, kFrameTag);
    return;
  }
  const Value top = b().load(Type::I64, F_, top_at, kFrameTag);
  const Value cap = b().load(Type::I64, F_, cap_at, kFrameTag);
  Value full = b().cmp(mj::Cond::Ge, top, cap);
  if (force_slow_) {
    // A flag read at run time, so that the optimizer keeps the fast arm.
    static const int32_t kTrue = 1;
    const Value f = b().load(Type::I32, ptr(&kTrue), 0);
    full = b().bor(full, b().cmp(mj::Cond::Ne, f, ci32(0)));
  }
  const mj::Block grow = block({}, true), room = block();
  b().br_cond(full, grow, {}, room, {});
  Env before = env_;
  b().set_block(room);
  fast(top);
  b().store(b().add(top, ci(1)), F_, top_at, kFrameTag);
  std::vector<Arm> arms;
  arms.reserve(2);
  arms.push_back(Arm{b().current(), std::move(env_)});
  b().set_block(grow);
  env_ = std::move(before);
  check_rc(slow());
  // The helper call forgot the frame keys. Reading back those that the
  // fast arm holds lets the join pass them as parameters, so that the fast
  // arm need not store them.
  for (const auto& kv : arms[0].env) {
    if (kv.first >= 0) break;
    getk(kv.first);
  }
  arms.push_back(Arm{b().current(), std::move(env_)});
  join(std::move(arms));
}

void Emitter::push_tape_bit(ValueId v) {
  push_bit_or_trip(
      fo::tape_bit_top, fo::tape_bit_cap,
      [&](Value top) {
        // Bit top & 63 of word top >> 6 becomes v != 0.0 (NaN sets it).
        // Storage is reused across gradients, so a 0 must clear the bit.
        const Value words = load_ptr(F_, fo::tape_bits, kFrameTag);
        const Value at = b().lshr(top, ci(6));
        const Value sh = b().band(top, ci(63));
        const Value w = b().load_idx(Type::I64, words, at, 3);
        const Value keep = b().bxor(b().shl(ci(1), sh), ci(-1));
        const Value bit = b().shl(b().zext(truth01(v)), sh);
        b().store_idx(b().bor(b().band(w, keep), bit), words, at, 3);
      },
      [&] {
        return call_helper((const void*)&h_push_bit, mj::sig_of(&h_push_bit),
                           {F_, get(v)});
      });
}

void Emitter::push_tape_trip(Value trip) {
  push_bit_or_trip(
      fo::tape_trip_top, fo::tape_trip_cap,
      [&](Value top) {
        const Value trips = load_ptr(F_, fo::tape_trips, kFrameTag);
        b().store_idx(trip, trips, top, 3);
      },
      [&] {
        return call_helper((const void*)&h_push_trip, mj::sig_of(&h_push_trip),
                           {F_, trip});
      });
}

// The VM's While (VmCompiler::compile_while): before.args = inputs; loop { run
// before; exit with outputs = its yield[1..] when yield[0] == 0; after.args =
// yield[1..]; run after; before.args = its yield }, then the trip count onto
// the tape when the loop pushes it.
bool Emitter::lower_while(const Op& op, int depth) {
  if (op.n_regions != 2) return false;
  const bool push = (op.law & kLoopPushTrip) != 0;
  const Region& before = m_.region(op.region_id(0));
  const Region& after = m_.region(op.region_id(1));
  const size_t nb = before.args.size(), na = after.args.size();
  if ((size_t)op.n_in != nb) return false;
  const ValueId* init = &m_.operands[op.first_in];
  const ValueId* outs = &m_.operands[op.first_out];
  OpId yb{}, ya{};
  for (OpId oi : before.ops)
    if (m_.op(oi).kind == OpKind::Yield) yb = oi;
  for (OpId oi : after.ops)
    if (m_.op(oi).kind == OpKind::Yield) ya = oi;
  if (!yb.valid() || !ya.valid()) return false;
  const Op yob = m_.op(yb), yoa = m_.op(ya);
  if (yob.n_in < 1 || L(in(yob, 0)) != 1 ||
      (size_t)yob.n_in - 1 < std::max(na, (size_t)op.n_out) ||
      (size_t)yoa.n_in < nb)
    return false;
  const ValueId* yb_vals = &m_.operands[yob.first_in + 1];
  const ValueId* ya_vals = &m_.operands[yoa.first_in];
  if (nb > 0) copy_values_parallel(init, before.args.data(), nb);
  std::vector<int64_t> must;
  for (size_t k = 0; k < nb; ++k)
    if (!is_dyn(before.args[k]) && L(before.args[k]) == 1)
      must.push_back(voff(before.args[k]));
  const std::vector<int64_t> keys =
      loop_keys({op.region_id(0), op.region_id(1)}, must);
  const std::vector<int64_t> ints = int_keys(before.args.data(), nb);
  const mj::Block head = loop_head(keys, {Type::I64}, {ci(0)}, ints);
  const Value n = b().param(head, 0);
  const Env at_head = env_;
  tape_credit_ = {};
  OpId y;
  emit_region(op.region_id(0), &y, depth + 1);
  tape_credit_ = {};
  if (!err_.empty()) return true;
  if (y.v != yb.v) return fail("while without a condition"), true;
  const Value c = truth(in(yob, 0));
  const mj::Block body = block(), exit = block();
  const Env at_cond = env_;
  b().br_cond(c, body, {}, exit, {});
  b().set_block(body);
  if (udf_budget_) emit_udf_poll(n);
  tape_credit_ = {};
  if (na > 0) copy_values_parallel(yb_vals, after.args.data(), na);
  emit_region(op.region_id(1), &y, depth + 1);
  tape_credit_ = {};
  if (!err_.empty()) return true;
  if (y.v != ya.v) return fail("while without a yield"), true;
  if (nb > 0) copy_values_parallel(ya_vals, before.args.data(), nb);
  // What either region defines and memory needs is stored on the back edge:
  // the next trip starts from the head, which holds only what it held on
  // entry. (A push in the condition region leaves the tape top here.)
  for (auto& kv : env_)
    if (changed_at_edge(kv, at_head, keys) && needed(kv.second))
      store_key(kv.first, kv.second.v);
  std::vector<Value> args{b().add(n, ci(1))};
  const std::vector<Value> ba = back_args(keys, ints);
  args.insert(args.end(), ba.begin(), ba.end());
  b().br(head, args);
  b().set_block(exit);
  env_ = at_cond;
  tape_credit_ = {};
  if (op.n_out > 0) copy_values_parallel(yb_vals, outs, op.n_out);
  if (push) push_tape_trip(n);
  return true;
}

// The trips of plain For loop `op` whose counters run from `from` while
// they are below `end` (i64; the counter is the loop variable's value),
// with the loop-carried values as block parameters. The environment then
// holds what the loop's exit holds.
void Emitter::plain_loop(const Op& op, int depth, Value from, Value end) {
  const Region& body = m_.region(op.region_id(0));
  const size_t n_carried = body.args.size() - 1;
  const ValueId* carried = body.args.data() + 1;
  std::vector<int64_t> must;
  for (size_t k = 0; k < n_carried; ++k)
    if (!is_dyn(carried[k]) && L(carried[k]) == 1)
      must.push_back(voff(carried[k]));
  // The loop variable is set at the top of each trip; its old value is dead.
  const int64_t s = voff(body.args[0]);
  if (auto it = env_.find(s); it != env_.end()) {
    if (it->second.dirty && needed(it->second)) store_key(s, it->second.v);
    env_.erase(it);
  }
  std::vector<int64_t> keys = loop_keys({op.region_id(0)}, must);
  keys.erase(std::remove(keys.begin(), keys.end(), s), keys.end());
  const std::vector<int64_t> ints = int_keys(carried, n_carried);
  const mj::Block head = loop_head(keys, {Type::I64}, {from}, ints);
  const Value ctr = b().param(head, 0);
  const mj::Block bb = block(), exit = block();
  const Env at_head = env_;
  b().br_cond(b().cmp(mj::Cond::Lt, ctr, end), bb, {}, exit, {});
  b().set_block(bb);
  if (udf_budget_) emit_udf_poll(ctr);
  LoopIv iv{body.args[0].v, ctr, false, 0, 0};
  if (const_bounds(fn_consts_, m_, op, iv.lo, iv.hi))
    iv.known = iv.hi >= iv.lo;  // counter runs in [lo, lo + max(0, hi-lo+1))
  const Value d = b().i64_to_f64(ctr);
  const bool fits = iv.known && iv.lo >= INT32_MIN && iv.hi <= INT32_MAX;
  put(body.args[0], 0, d, fits ? b().narrow(ctr) : Value{}, fits);
  loop_ivs_.push_back(iv);
  tape_credit_ = {};
  OpId y;
  emit_region(op.region_id(0), &y, depth + 1);
  tape_credit_ = {};
  loop_ivs_.pop_back();
  if (!err_.empty()) return;
  if (n_carried > 0) {
    if (!y.valid()) return (void)fail("for without yield");
    copy_values_parallel(&m_.operands[m_.op(y).first_in], carried, n_carried);
  }
  for (auto& kv : env_)
    if (changed_at_edge(kv, at_head, keys) && needed(kv.second))
      store_key(kv.first, kv.second.v);
  std::vector<Value> args{b().add(ctr, ci(1))};
  const std::vector<Value> ba = back_args(keys, ints);
  args.insert(args.end(), ba.begin(), ba.end());
  b().br(head, args);
  b().set_block(exit);
  env_ = at_head;
}

void Emitter::unrolled_trips(const Op& op, int depth, int64_t first,
                             int64_t n) {
  const RegionId r = op.region_id(0);
  const Region& body = m_.region(r);
  const size_t n_carried = body.args.size() - 1;
  const ValueId* carried = body.args.data() + 1;
  // Each copy reads what the body reads, but remaining_ counts the readers
  // of one copy. So every copy starts from the counts before the first,
  // and a value from outside the body keeps one more reader until the last
  // copy: an earlier copy must not drop it before the next one reads it.
  // The last copy leaves the counts that one plain loop body leaves.
  std::vector<uint32_t> outer;
  {
    std::vector<uint8_t> def(m_.types.size(), 0);
    std::vector<uint32_t> reads;
    walk_region_ops(m_, r, [&](const Region& g) {
      for (ValueId a : g.args) def[a.v] = 1;
      for (OpId k : g.ops) {
        const Op& o = m_.op(k);
        for (int q = 0; q < o.n_out; ++q) def[out(o, q).v] = 1;
        for (int q = 0; q < o.n_in; ++q) reads.push_back(in(o, q).v);
      }
      return true;
    });
    for (uint32_t v : reads)
      if (!def[v] && v < remaining_.size()) outer.push_back(v);
    sort_unique(outer);
  }
  // As loop_keys: a body that calls helpers (a fallback op, a kernel)
  // would store the dirty values at each call, and every copy has its own.
  if (region_info(r).helper) flush();
  const std::vector<uint32_t> rem0 = remaining_;
  for (int64_t k = 0; k < n && err_.empty(); ++k) {
    if (k > 0) remaining_ = rem0;
    if (k + 1 < n)
      for (uint32_t v : outer) ++remaining_[v];
    const int64_t i = first + k;
    const bool fits = i >= INT32_MIN && i <= INT32_MAX;
    put(body.args[0], 0, cf((double)i), fits ? ci32((int32_t)i) : Value{},
        fits);
    loop_ivs_.push_back(LoopIv{body.args[0].v, ci(i), true, i, i});
    OpId y;
    emit_region(r, &y, depth + 1);
    loop_ivs_.pop_back();
    if (!err_.empty()) return;
    if (k + 1 < n) {
      // What this copy defined and nothing reads any more is dead: drop
      // it, before the next copy's restored counts make it look needed.
      // The values from outside still hold their extra reader here.
      for (auto it = env_.begin(); it != env_.end();)
        it = needed(it->second) ? std::next(it) : env_.erase(it);
    }
    if (n_carried > 0) {
      if (!y.valid()) return (void)fail("for without yield");
      copy_values_parallel(&m_.operands[m_.op(y).first_in], carried, n_carried);
    }
  }
}

bool Emitter::unroll_fits(const Op& op, int64_t n) const {
  int64_t ops = 0;
  walk_region_ops(m_, op.region_id(0), [&](const Region& g) {
    ops += (int64_t)g.ops.size();
    return ops * n < kUnrollOps;
  });
  return ops * n < kUnrollOps;
}

bool Emitter::lower_unrolled_for(const Op& op, int depth) {
  int64_t lo = 0, hi = 0;
  if (op.n_regions != 1 || (op.law & kForReverse) ||
      !const_bounds(fn_consts_, m_, op, lo, hi) ||
      region_touches_dyn(op.region_id(0)))
    return false;
  // As the VM's ForFwdInit: the counter runs from (int64)lo for max(0, hi - lo
  // + 1) trips.
  const int64_t n = std::max<int64_t>(0, hi - lo + 1);
  if (n >= kMinBlockTrips || !unroll_fits(op, n)) return false;
  const Region& body = m_.region(op.region_id(0));
  const size_t n_carried = body.args.size() - 1;
  const ValueId* carried = body.args.data() + 1;
  const ValueId* init = &m_.operands[op.first_in + 2u];
  if (n_carried > 0) copy_values_parallel(init, carried, n_carried);
  std::vector<int64_t> keep;
  for (const auto& kv : env_) keep.push_back(kv.first);
  tape_credit_ = {};
  if (n > 0) reserve_region_tape(op.region_id(0), n);
  unrolled_trips(op, depth, lo, n);
  tape_credit_ = {};
  if (!err_.empty()) return true;
  const ValueId* outs = &m_.operands[op.first_out];
  if (n_carried > 0) copy_values_parallel(carried, outs, n_carried);
  // As at a plain loop's exit, the environment forgets what the copies
  // loaded or defined (stored first when memory needs it), so that a later
  // loop does not keep those values in registers. A key that it held
  // before keeps its latest value, and so do the frame fields (lp, the
  // tape) and the loop's results.
  for (size_t k = 0; k < n_carried; ++k)
    for (int64_t q = 0; q < L(outs[k]); ++q) keep.push_back(voff(outs[k]) + q);
  std::sort(keep.begin(), keep.end());
  for (auto it = env_.begin(); it != env_.end();) {
    if (it->first < 0 ||
        std::binary_search(keep.begin(), keep.end(), it->first)) {
      ++it;
      continue;
    }
    if (it->second.dirty && needed(it->second))
      store_key(it->first, it->second.v);
    it = env_.erase(it);
  }
  if (op.law & kLoopPushTrip) push_tape_trip(ci(n));
  ++st_.unrolled_loops;
  return true;
}

void Emitter::emit_udf_poll(Value iter) {
  const mj::Block slow = block({}, true), cont = block();
  b().br_cond(b().cmp(mj::Cond::Eq, b().band(iter, ci(63)), ci(0)), slow, {},
              cont, {});
  b().set_block(slow);
  const Value rc =
      b().call((const void*)&h_udf_poll, mj::sig_of(&h_udf_poll), {F_});
  check_rc(rc);
  b().br(cont, {});
  b().set_block(cont);
}

bool Emitter::lower_for(OpId oi, const Op& op, int depth) {
  if (op.n_regions != 1) return false;
  const Region& body = m_.region(op.region_id(0));
  if (op.law & kForReverse) {
    if (L(in(op, 0)) != 1) return false;
    const Value trip = b().f64_to_i64(get(in(op, 0)));
    const std::vector<int64_t> keys = loop_keys({op.region_id(0)}, {});
    const mj::Block head = loop_head(keys, {Type::I64}, {trip});
    const Value t = b().param(head, 0);
    const mj::Block bb = block(), exit = block();
    const Env at_head = env_;
    b().br_cond(b().cmp(mj::Cond::Gt, t, ci(0)), bb, {}, exit, {});
    b().set_block(bb);
    if (udf_budget_) emit_udf_poll(t);
    const Value t1 = b().sub(t, ci(1));
    OpId y;
    tape_credit_ = {};
    emit_region(op.region_id(0), &y, depth + 1);
    tape_credit_ = {};
    if (!err_.empty()) return true;
    for (auto& kv : env_)
      if (changed_at_edge(kv, at_head, keys) && needed(kv.second))
        store_key(kv.first, kv.second.v);
    std::vector<Value> args{t1};
    const std::vector<Value> ba = back_args(keys);
    args.insert(args.end(), ba.begin(), ba.end());
    b().br(head, args);
    b().set_block(exit);
    env_ = at_head;
    return true;
  }
  if (L(in(op, 0)) != 1 || L(in(op, 1)) != 1) return false;
  // Fewer trips than kMinBlockTrips: every engine runs the plain loop,
  // whose copies give its bits.
  if (lower_unrolled_for(op, depth)) return true;
  const bool plain_shape =
      !(op.law & kLoopPushTrip) && op.n_out == 0 && op.n_regions == 1;
  const bool block_ok =
      plain_shape && (op.law & kForBlock) &&
      (!region_touches_dyn(op.region_id(0)) || for_only_1d_dyn_loads(m_, op)) &&
      find_or_plan_block_loop(m_, fn_, oi, op, block_plans_).eligible;
  if (block_ok && !no_block_) {
    if (udf_budget_) emit_udf_poll(ci(0));
    if (lower_block_for(oi, op, depth)) return true;
  }
  if (block_ok && (op.law & kForChunkReduce)) {
    // Preserve 64-lane chunk-reduce semantics: fall back to the interpreter
    // rather than lowering sequentially when block lowering is disabled or
    // declined.
    err_ = "kForChunkReduce requires block lowering";
    return true;
  }
  // lo, hi -> trip = max(0, hi - lo + 1), as the VM's ForFwdInit computes them.
  const Value lo = b().f64_to_i64(get(in(op, 0)));
  const Value hi = b().f64_to_i64(get(in(op, 1)));
  const Value t0 = b().add(b().sub(hi, lo), ci(1));
  const Value trip = b().select(b().cmp(mj::Cond::Gt, t0, ci(0)), t0, ci(0));
  const Value end = b().add(lo, trip);
  const size_t n_carried = body.args.size() - 1;
  const ValueId* carried = body.args.data() + 1;
  const ValueId* init = &m_.operands[op.first_in + 2u];
  if (n_carried > 0) copy_values_parallel(init, carried, n_carried);
  plain_loop(op, depth, lo, end);
  if (!err_.empty()) return true;
  if (n_carried > 0)
    copy_values_parallel(carried, &m_.operands[op.first_out], n_carried);
  if (op.law & kLoopPushTrip) push_tape_trip(trip);
  return true;
}

// ===========================================================================
// The walker
// ===========================================================================

bool Emitter::region_touches_dyn(RegionId r) const {
  bool found = false;
  walk_region_ops(m_, r, [&](const Region& g) {
    for (ValueId a : g.args)
      if (is_dyn(a)) {
        found = true;
        return false;
      }
    for (OpId oi : g.ops) {
      const Op o = m_.op(oi);
      if (is_dyn_op(o.kind) || op_has_dyn(o)) {
        found = true;
        return false;
      }
    }
    return true;
  });
  return found;
}

void Emitter::plan_adj_read_aliases() {
  if (force_slow_) return;
  const size_t nv = m_.types.size();
  std::vector<uint32_t> uses(nv, 0), defs(nv, 0);
  walk_region_ops(m_, fn_.body, [&](const Region& g) {
    for (OpId oi : g.ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_in; ++k) ++uses[in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) ++defs[out(op, k).v];
    }
    return true;
  });
  for (ValueId rv : fn_.results) ++uses[rv.v];
  for (const Region& rg : m_.regions)
    for (ValueId a : rg.args) ++defs[a.v];
  for (ValueId p : fn_.params) ++defs[p.v];

  auto scan_regions = [&](auto&& self, RegionId r) -> void {
    const auto& ops = m_.region(r).ops;
    for (size_t i = 0; i < ops.size(); ++i) {
      const OpId oi = ops[i];
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      if (op.kind != OpKind::AdjRead || op.n_in != 1 || op.n_out != 1) continue;
      const ValueId v = in(op, 0), y = out(op, 0);
      if (!has_cell(v) || is_dyn(v) || is_dyn(y) || L(y) < 16 || L(v) < L(y) ||
          defs[y.v] != 1)
        continue;
      const int64_t vc0 = coff(v);
      struct Span {
        int64_t lo, hi;
      };
      std::vector<Span> dst_spans;
      size_t run = 0;
      bool alias_ok = true;
      for (size_t j = i + 1; j < ops.size(); ++j) {
        const Op q = m_.op(ops[j]);
        if (q.kind != OpKind::AdjAccum || (q.flags & kCompensated) != 0 ||
            q.n_in != 2)
          break;
        const AdjMode mode = (AdjMode)q.sub;
        if (mode != AdjMode::Slice && mode != AdjMode::Whole &&
            mode != AdjMode::Assign)
          break;
        const ValueId d = in(q, 0), s = in(q, 1);
        if (s.v != y.v || !has_cell(d) || is_dyn(d)) break;
        const int64_t ld = L(d);
        if (ld <= 16) break;  // keep small ops in lower_adj_accum
        const int64_t off = mode == AdjMode::Slice ? (int64_t)q.aux : 0;
        if (mode == AdjMode::Slice) {
          if (L(y) < off + ld) break;
        } else {
          if (L(y) != ld) break;
        }
        const int64_t dc0 = coff(d), sc0 = vc0 + off;
        const Span ds{dc0, dc0 + ld}, ss{sc0, sc0 + ld};
        if (ds.lo < ss.hi && ss.lo < ds.hi) {
          alias_ok = false;
          break;
        }
        // Reject if any earlier destination in this run overlaps this read.
        for (const Span& prev_d : dst_spans) {
          if (prev_d.lo < ss.hi && ss.lo < prev_d.hi) {
            alias_ok = false;
            break;
          }
        }
        if (!alias_ok) break;
        dst_spans.push_back(ds);
        ++run;
      }
      if (alias_ok && run > 0 && uses[y.v] == run) {
        if (oi.v >= skip_adj_read_.size()) skip_adj_read_.resize(oi.v + 1, 0);
        skip_adj_read_[oi.v] = 1;
        if (y.v >= adj_read_src_.size()) adj_read_src_.resize(y.v + 1);
        adj_read_src_[y.v] = v;
      }
    }
  };
  scan_regions(scan_regions, fn_.body);
}

void Emitter::scan_tape_need(RegionId r, TapeNeed& out) const {
  constexpr int64_t kMaxReserve = 1LL << 26;
  auto add = [&](int64_t& sum, int& n, int64_t v) {
    if (v > 0 && sum <= kMaxReserve - v)
      sum += v, ++n;
    else if (v > 0)
      out.complete = false;
  };
  for (OpId oi : m_.region(r).ops) {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::Yield) return;
    if (op.kind == OpKind::TapePushF64) {
      if (op_has_dyn(op)) {
        out.complete = false;
        return;
      }
      int64_t sum = 0;
      for (int k = 0; k < op.n_in; ++k) sum += L(in(op, k));
      add(out.f64, out.n_f64, sum);
    } else if (op.kind == OpKind::DynStore && (op.law & kDynStoreSaveOld)) {
      out.complete = false;
      return;
    } else if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) {
      if (!(op.law & kInsertRun) && op.n_in == 3 &&
          m_.type(in(op, 1)).rank >= 1) {
        out.complete = false;
        return;
      }
      const int64_t n = (op.law & kInsertRun) ? L(in(op, op.n_in - 1)) : 1;
      add(out.f64, out.n_f64, n);
    } else if (op.kind == OpKind::CallKernel &&
               (op.sub == (uint16_t)KernelCall::Forward ||
                op.sub == (uint16_t)KernelCall::ForwardSaveScratch)) {
      if (op_has_dyn(op)) {
        out.complete = false;
        return;
      }
      if (op.aux < m_.sites.size() && m_.sites[op.aux].scratch_len > 0)
        add(out.f64, out.n_f64,
            m_.sites[op.aux].scratch_len + kScratchAlignment);
    } else if (op.kind == OpKind::If) {
      if (!cold_if_shape(op)) {
        TapeNeed a, c;
        scan_tape_need(op.region_id(0), a);
        scan_tape_need(op.region_id(1), c);
        if (!a.complete || !c.complete) out.complete = false;
        out.f64 = std::min(kMaxReserve, out.f64 + std::max(a.f64, c.f64));
        out.bit = std::min(kMaxReserve, out.bit + std::max(a.bit, c.bit));
        out.trip = std::min(kMaxReserve, out.trip + std::max(a.trip, c.trip));
        out.n_f64 += a.n_f64 + c.n_f64;
        out.n_bit += a.n_bit + c.n_bit;
        out.n_trip += a.n_trip + c.n_trip;
        if (op.law & kIfPushBit) add(out.bit, out.n_bit, 1);
      }
    } else if (op.kind == OpKind::For || op.kind == OpKind::While) {
      out.complete = false;
      return;
    }
  }
}

void Emitter::reserve_tape(int32_t which, int64_t total) {
  static constexpr int32_t kTop[3] = {fo::tape_f64_top, fo::tape_bit_top,
                                      fo::tape_trip_top};
  static constexpr int32_t kCap[3] = {fo::tape_f64_cap, fo::tape_bit_cap,
                                      fo::tape_trip_cap};
  const Value top = which == 0
                        ? getk(kKeyTapeTop)
                        : b().load(Type::I64, F_, kTop[which], kFrameTag);
  const Value cap = b().load(Type::I64, F_, kCap[which], kFrameTag);
  const Value need = b().add(top, ci(total));
  const mj::Block grow = block({}, true), cont = block();
  b().br_cond(b().cmp(mj::Cond::Ugt, need, cap), grow, {}, cont, {});
  std::vector<Arm> arms;
  arms.push_back(Arm{cont, env_});
  b().set_block(grow);
  const Value rc =
      call_helper((const void*)&h_tape_grow, mj::sig_of(&h_tape_grow),
                  {F_, ci32(which), need});
  check_rc(rc);
  for (const auto& kv : arms[0].env) {
    if (kv.first >= 0) break;
    getk(kv.first);
  }
  arms.push_back(Arm{b().current(), env_});
  join(std::move(arms));
}

void Emitter::reserve_region_tape(RegionId r, int64_t mult) {
  if (force_slow_ || mult <= 0) return;
  constexpr int64_t kMaxReserve = 1LL << 26;
  TapeNeed need;
  scan_tape_need(r, need);
  if (mult > 1 && !need.complete) return;
  auto apply = [&](int32_t which, int64_t amt, int sites, int64_t& credit) {
    const int64_t tot = amt > 0 && amt <= kMaxReserve / mult ? amt * mult : 0;
    const int min_sites = mult > 1 ? 1 : 2;
    if (tot > 0 && tot <= kMaxReserve && sites >= min_sites && credit < tot) {
      reserve_tape(which, tot);
      credit = tot;
    }
  };
  apply(0, need.f64, need.n_f64, tape_credit_.f64);
  apply(1, need.bit, need.n_bit, tape_credit_.bit);
  apply(2, need.trip, need.n_trip, tape_credit_.trip);
}

void Emitter::emit_region(RegionId r, OpId* yield, int depth) {
  *yield = OpId{};
  reserve_region_tape(r);
  for (OpId oi : m_.region(r).ops) {
    if (!err_.empty()) return;
    const Op op = m_.op(oi);
    if (op.kind == OpKind::Yield) {
      *yield = oi;
      return;
    }
    // Every join and every slow path copies or merges the environment, so
    // an environment that grows with the function makes compile time
    // quadratic (a 125k-op function took 35 s). Past the cap, store what
    // memory lacks and start over; later reads load from memory.
    if (env_.size() > kEnvCap) {
      spill_all();
      ++st_.env_spills;
    }
    emit_op(oi, op, depth);
  }
}

void Emitter::emit_op(OpId oi, const Op& op, int depth) {
  struct DepthScope {
    int& d;
    int old;
    ~DepthScope() { d = old; }
  } depth_scope{depth_, depth_};
  depth_ = depth;
  if (oi.v < skip_adj_read_.size() && skip_adj_read_[oi.v]) return;
  if ((op.kind == OpKind::Const && skip_[oi.v] == 1) ||
      (op.kind == OpKind::Arg && skip_[oi.v] == 2)) {
    if (op.kind == OpKind::Arg) code_.needs_own_data = true;
    return;  // InterpRunner filled it
  }
#ifndef STANLI_NO_STDIO  // no stderr to print to
  if (list_ops_) {
    std::string ins, outs;
    for (int k = 0; k < op.n_in; ++k)
      ins += std::to_string(in(op, k).v) + ":" +
             std::to_string(slot_len(in(op, k))) + " ";
    for (int k = 0; k < op.n_out; ++k)
      outs += std::to_string(out(op, k).v) + ":" +
              std::to_string(slot_len(out(op, k))) + " ";
    std::fprintf(
        stderr,
        "cppjit-op: %u d%d %s.%u law=%u fl=%u aux=%u in=[%s] out=[%s]\n", oi.v,
        depth, kind_name(op.kind), op.sub, op.law, op.flags, op.aux,
        ins.c_str(), outs.c_str());
  }
#endif
  ++op_seq_;
  bool native = lower(oi, op, depth);
  if (!native && err_.empty()) native = lower_vec(oi, op, depth);
  if (!err_.empty()) return;
  if (!native) {
    fail(std::string("unlowered op ") + kind_name(op.kind) + "." +
         std::to_string(op.sub));
    return;
  }
  read_by(op);
#ifndef STANLI_NO_STDIO
  if (list_ops_)
    std::fprintf(stderr, "cppjit-native: %u #%llu\n", oi.v,
                 (unsigned long long)st_.ops_native);
#endif
  ++st_.ops_native;
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
