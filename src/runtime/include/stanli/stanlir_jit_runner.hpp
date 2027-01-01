// Native code for a StanLIR module through the JIT (jit_veclift.hpp, over
// libs/veclift), with the interpreter as the fallback.
//
// JitRunner::compile compiles the requested functions of a post-AD module
// and installs the code in executable memory. The result always exists:
// when the policy, the build, the process or the module rules native code
// out, it records why and JitRunner::run calls interpret() instead.
// Generated code returns the interpreter's status (0, or 1 with
// IrFrame::exception set), so a caller treats both paths alike.
//
// Builds without the JIT (STANLI_ENABLE_JIT=OFF, which defines no
// STANLI_HAS_JIT) compile the same interface, and every module falls back
// to the interpreter with the reason "not_built".
//
// Thread safety. An installed module is immutable: any number of threads
// may run one JitRunner at once, each with its own IrFrame. After fork() the
// child's first run installs the code again (a mapping from before the fork
// is never run); if that fails, the run uses the interpreter.
//
// Before running generated code, a frame needs JitRunner::bind_sites: the
// runtime stores each site's idata and udata in IrFrame::ctxs once. The
// interpreter overwrites the same fields per call, so a frame prepared this
// way serves both.
#ifndef STANLI_STANLIR_JIT_RUNNER_HPP
#define STANLI_STANLIR_JIT_RUNNER_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace stanli {
namespace ir {

enum class JitMode : uint8_t {
  Auto,   // compile modules that pass the work threshold
  Off,    // always interpret
  Force,  // compile every module, whatever its size
};

// Where StanLirRunner compiles a program that has reached its run count
// under JitMode::Auto. Background: a worker thread compiles it while the
// runners keep interpreting, and each runner takes the code at the start of
// a later evaluation. Inline: the thread that reached the count compiles it
// before that run, so the run count alone decides which runs are native.
// Both give the same bits (jit_veclift.hpp). JitMode::Force,
// solver callbacks and builds without background compiles
// (WebAssembly, no JIT) always compile inline.
enum class JitCompile : uint8_t { Background, Inline };

// The JitCompile of programs whose first runner is built after the call.
// Benchmarks that time compiled code set Inline; STANLI_JIT_SYNC=1 does the
// same for a whole process.
void set_jit_compile_default(JitCompile compile) noexcept;
JitCompile jit_compile_default() noexcept;

// Whether and when to compile. The decision depends only on the module, so
// two runs of one model take the same path.
struct JitPolicy {
  JitMode mode = JitMode::Auto;
  // A module without loops runs each op once per evaluation, so it needs
  // enough ops to repay the compile.
  uint64_t min_ops = STANLI_JIT_DEFAULT_MIN_OPS;
  // A module with a For or While runs its body once per trip, a number that
  // only the data knows, so any loop is worth compiling once the module
  // has run min_runs times (compile times: kJitEagerWork).
  uint64_t loop_min_ops = 1;
  uint64_t max_ir_bytes = STANLI_JIT_MAX_IR_BYTES;
  // Under JitMode::Auto, a caller that runs a short module repeatedly (the
  // loop engine, StanLirRunner) compiles it at its min_runs-th forward and
  // interprets the ones before; a long one compiles on its first forward
  // (jit_compile_after). So a short model evaluated a handful of times (a
  // test, a one-off log density) never pays for a compile, while a sampler
  // compiles during its first iterations. Both paths give the same bits,
  // so the count changes only speed (measurements: kJitEagerWork).
  uint32_t min_runs = 16;
  // One diagnostic line per compile, and a summary at exit.
  bool stats = false;
  // Count the runs of each path (JitRunner::jit_runs, interp_runs). Always
  // on with `stats`.
  bool count_runs = false;
  JitCompile compile = JitCompile::Background;

  // Applies the environment, in every build: STANLI_DISABLE_JIT turns the
  // JIT off, STANLI_JIT_FORCE compiles every module, STANLI_JIT_SYNC
  // compiles inline and STANLI_JIT_STATS prints statistics. Each is on when
  // set to 1, true, yes or on. They
  // change speed, not results (but see "Known differences" in
  // jit_veclift.hpp), so they are not developer switches. Call it
  // when preparing a model or binding an executor, never per evaluation.
  void apply_env();
};

// The functions to compile, by STANLI_JIT_ENTRY_* slot. A slot holds any
// function: the JIT ignores the role, so a third function (a primal
// forward without a tape, say) can use the write_array slot.
struct JitEntries {
  uint32_t fwd = kNone;
  uint32_t bwd = kNone;
  uint32_t write_array = kNone;
  uint32_t plain = kNone;
  // Also STANLI_JIT_ENTRY_JACOBIAN for the pair (fwd, bwd), which must be
  // multi-sweep (InterpRunner::callback_jacobian).
  bool jacobian = false;
};

// The static work of one run of a module's functions, read from the ops
// alone (never from data), so two runs of one model decide alike.
struct WorkEstimate {
  // Ops executed per run: an op in the body of a For whose bounds are
  // constants counts once per trip. Saturates instead of overflowing.
  uint64_t ops = 0;
  // A While, or a For whose trip count only the data knows.
  bool dynamic_loop = false;
  // The operand and result elements of the kernel calls per run, counted
  // as `ops` counts ops.
  double kernel_elements = 0.0;
};
// The largest estimate over `fns` (kNone entries are skipped). Pass the
// forward functions: a reverse sweep's loops take their trip counts from
// the tape, so they always look dynamic.
WorkEstimate estimate_work(const Module& m, const uint32_t* fns, size_t n_fns);

// A program with this much work (estimate_work's ops), or with a loop of
// unknown length, starts its compile on its first run; a lighter one waits
// for JitPolicy::min_runs runs. That is the main program of a model or
// island in a native build; solver callbacks, region maps, the values
// group and the browser differ (compile_after_runs in stanlir_runner.cpp).
// Measured on an M-series Mac (paired rounds, whole processes, the compile
// in the background as a sampler runs it):
// - veclift compiles 150 to 800 ops (its own count) in 0.2 to 4.5 ms and
//   1400 to 31000 in 13 to 93 ms. At exit a POSIX process joins the compile
//   in flight (stanlir_runner.cpp), so a process that evaluates a model once
//   pays for a compile that it starts.
// - Against 500, waiting 16 runs below 5000 (205 of 404 corpus models
//   instead of 82; 20 models from 500 to 5000 ops, 5 rounds) made a
//   process with one gradient 12% faster (up to 25%), the first 10
//   gradients 4% faster, and 50 to 1000 gradients the same (0.98 to
//   1.00). Short NUTS runs (250 iterations, 1 and 4 chains) gave identical
//   draws and the same time.
// - 20000 also made a one-gradient process 22% faster on 12 models from
//   5000 to 20000 ops (up to 51%) with no loss at 10 to 1000 gradients,
//   but 4 NUTS chains of rats_model took 6% longer (5 ms of 86), and
//   tests that size their programs from this constant (test_jit_unload,
//   the fork case of test_stanlir_background_jit) then fail. 200000 cost
//   up to 12% at 50 gradients on models above 20000 ops whose
//   interpreted gradient is slow (hmm_example, cm_exgaussian).
// - Compiling at run 1 instead of run 16 (16 of the 82 of 404 corpus
//   models under 500 ops, 6 rounds) made a one-gradient process
//   6% slower and the first 10 gradients 3% slower, and 50 to 1000
//   gradients no faster. Short NUTS runs (1 and 4 chains) moved by less
//   than the spread, with identical draws.
// - Compiling inline instead of in the background made the first gradient
//   24% slower over 30 models (up to 3x).
// The browser keeps 500: it has no compile thread (it emits the module on
// the evaluating thread, and only WebAssembly's own compile of a large
// module can run asynchronously), and these timings were not taken there.
#if defined(__EMSCRIPTEN__)
inline constexpr uint64_t kJitEagerWork = 500;
#else
inline constexpr uint64_t kJitEagerWork = 5000;
#endif

// The run at which JitMode::Auto compiles a program that a caller runs
// repeatedly: 1 when `w` is heavy (kJitEagerWork, or a dynamic loop),
// otherwise policy.min_runs, so that a small block that runs once (a test,
// transformed data) never pays for a compile while a small log density
// that a sampler runs thousands of times still compiles. JitMode::Force
// and JitMode::Off give 1 (Off then records why it interprets).
uint32_t jit_compile_after(const WorkEstimate& w, const JitPolicy& policy);

// True when the runtime was built with a JIT: the native one
// (STANLI_HAS_JIT) or the WebAssembly backend.
bool jit_compiled_in() noexcept;
// True when it was, and this process can map executable memory (natively)
// or compile a WebAssembly module (in the browser).
bool jit_available() noexcept;
// A value that differs between this process and any process forked from
// it (the JIT's fork epoch). Constant in a build without a native JIT.
uint64_t jit_process_token() noexcept;
// Registers the STANLI_JIT_STATS summary that prints at exit, if it is not
// registered yet.
void jit_register_stats_summary();

class JitRunner {
 public:
  // Never throws for a reason that the interpreter can absorb; `label`
  // names the module in diagnostics.
  static std::shared_ptr<const JitRunner> compile(const Module& m,
                                                  const JitEntries& entries,
                                                  const JitPolicy& policy,
                                                  const std::string& label);
  ~JitRunner();
  JitRunner(const JitRunner&) = delete;
  JitRunner& operator=(const JitRunner&) = delete;

  // Whether native code was installed.
  bool compiled() const noexcept;
  // Whether run() runs function `fn` as native code: the code was installed,
  // has an entry for `fn` and has not failed. Always false on wasm, which
  // compiles in the background of the browser.
  bool runs_native(uint32_t fn) const noexcept;
  // Whether callable_udf forward/backward function `fn` compiled to native
  // code for CallUdf dispatch (false on fallback or wasm).
  bool runs_native_udf(uint32_t fn) const noexcept;
  // Why not: "disabled", "not_built", "exec_unavailable", "below_threshold",
  // "too_large", "unsupported: ..." or "error: ..."; empty when compiled.
  const std::string& fallback() const noexcept;
  uint64_t ops() const noexcept;
  uint64_t code_bytes() const noexcept;
  double compile_ms() const noexcept;
  // Runs by path, when the policy counts them.
  int64_t jit_runs() const noexcept;
  int64_t interp_runs() const noexcept;

  // Function `fn` of `m`, the module that was compiled: 0, or 1 with
  // frame.exception set. Native code when there is an entry for `fn`, the
  // interpreter otherwise. Sets frame.module to `m` when it is null. Never
  // throws. frame.vals must hold the values that InterpRunner fills once
  // when it binds `m` (the Consts and data Args of fill_once_ops): native
  // code reads those slots and does not write them.
  int32_t run(const Module& m, uint32_t fn, IrFrame& frame) const noexcept;

  // Stores each site's idata and udata in its context in frame.ctxs, and in
  // the context of each CallKernel and Rng op, which follow the sites'
  // contexts in op order (kernel_call_ops).
  static void bind_sites(const Module& m, IrFrame& frame) noexcept;

  // The native entries of an AD pair (JitDirect). Empty when either
  // function lacks a native entry, when the code is not installed in this
  // process, or when the policy counts runs (direct calls are not counted).
  // If `plain` is given and present in the same installation, d.plain is set.
  JitDirect direct(uint32_t fwd, uint32_t bwd,
                   uint32_t plain = kNone) const noexcept;
  // Whether `d`'s code may run in this process and fork epoch. After a
  // fork, run() installs the code again and direct() gives the new entries.
  static bool current(const JitDirect& d) noexcept;

 private:
  JitRunner();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ir
}  // namespace stanli

#endif
