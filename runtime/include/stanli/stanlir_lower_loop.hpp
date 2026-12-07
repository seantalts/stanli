// The OP_LOOP engine: a StructuredLoop lowered to StanLIR, differentiated by
// build_reverse_ad and run through a LoopRunner.
//
// Lowering turns the loop's slots into SSA values. A slot that a loop or
// branch writes and that is live afterwards becomes a loop-carried value or
// a branch result; Break and Continue become carried I1 flags (a For with a
// Break runs as a While, so that it stops at once). Kernel calls stay
// CallKernel leaves, except for scalar arithmetic, comparisons and selects
// whose StanLIR op computes the same bits and the same adjoints.
//
// The per-trip data-only table pass. A kernel call whose inputs depend only
// on data (fills, data-only imports, and iterators of loops with data-only
// bounds) under data-only control is computed ahead: a probe run of the
// data-only slice records, in execution order, every value that work at run
// time reads from it (a kernel input, a branch condition, a loop bound, a
// value that joins a parameter-dependent one at a branch or loop head). The
// lowered program then reads those values from a table at a cursor instead
// of recomputing them, and the reverse sweep reads them again instead of
// saving them on the tape. A recorded value that is the same at every visit
// is hoisted out of the table into the frame data. A loop with many idle
// trips (trips with no run-time work, such as a search over data that
// usually finds nothing) is compacted: the table holds its busy trips'
// count and iterators, and the program runs only those trips. If the probe
// throws, or the table would exceed LoopLowerOptions::table_cap_bytes, the
// loop runs without tables.
#ifndef STANLI_STANLIR_LOWER_LOOP_HPP
#define STANLI_STANLIR_LOWER_LOOP_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/structured_loop.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {

struct LoopLowerOptions {
  // Lower scalar arithmetic, comparisons and selects to native ops.
  bool native_scalars = true;
  // Run the per-trip data-only table pass.
  bool data_tables = true;
  // Largest table the pass keeps; a larger one turns the pass off.
  int64_t table_cap_bytes = int64_t{64} << 20;
  // Developer output through the diagnostic sink: one line per lowered
  // program, and (dump) the plan and the lowered functions.
  bool diagnostics = false;
  bool dump = false;
  // Native code for the lowered programs, used by the default runner
  // (JitLoopRunner). The engine applies the environment on top
  // (JitPolicy::apply_env).
  JitPolicy jit;
};

enum class LoopTableMode : uint8_t {
  Off,     // every data-only call runs at run time
  Tables,  // data-only calls were computed ahead
};

struct LoopTableStats {
  LoopTableMode mode = LoopTableMode::Off;
  // Why the pass is off: "disabled", "no_data_only_work", "probe_failed",
  // "table_cap", or null when it is on.
  const char* fallback = "disabled";
  int64_t data_only_calls = 0;  // kernel calls computed ahead
  int64_t read_sites = 0;       // program points that read recorded values
  int64_t hoisted_sites = 0;    // of those, the same value at every visit
  int64_t table_doubles = 0;    // per-visit values kept in the table
  int64_t hoisted_doubles = 0;  // hoisted values, kept once
  int64_t visits = 0;           // recorded reads in the probe run
  int64_t compacted_loops = 0;  // loops that run only their busy trips
  int64_t skipped_trips = 0;    // idle trips that those loops skip
};

// The evaluations that a lowered program serves. A gradient program also
// runs no-reverse evaluations; the other two have no reverse-mode functions.
enum class LoopProgramKind : uint8_t {
  Gradient,   // forward and reverse sweeps
  NoReverse,  // EvalState::no_reverse: forward only, gradient arithmetic
  Values,     // EvalState::values_only: log_prob<double>
};

// A StructuredLoop lowered for one kind of evaluation. Every value of the
// frame lives in Module::val_offset; imports that are not parameters and
// hoisted values live in `data`.
struct LoopProgram {
  Module m;
  LoopProgramKind kind = LoopProgramKind::Gradient;
  uint32_t primal_fn = kNone;  // the forward without a tape
  AdResult ad;                 // Fwd and Bwd; kNone unless kind is Gradient
  // Per import: its parameter offset (an active import), else its offset in
  // `data`.
  struct ImportBinding {
    bool param = false;
    int64_t offset = 0;
    int64_t len = 0;
  };
  std::vector<ImportBinding> imports;
  int64_t n_params = 0;
  std::vector<double> data;   // the frame data template
  std::vector<double> table;  // per-visit values, read at a cursor
  // Result layout: the outputs, then the plain target sum, then the
  // compensated target state.
  int64_t output_len = 0;
  bool has_target = false;
  bool compensated = false;
  LoopTableStats tables;
  int64_t kernel_calls = 0;  // CallKernel ops emitted for body calls
  int64_t native_ops = 0;    // body calls lowered to native ops
};

// Lowers `plan` (prepared) for evaluations of `kind`. `imports[k]` holds
// import k's values; the table pass reads only the data-only ones. Throws
// std::logic_error on an unsupported plan.
std::unique_ptr<LoopProgram> build_loop_program(
    const StructuredLoop& plan, const std::vector<const double*>& imports,
    LoopProgramKind kind, const LoopLowerOptions& options = {});

// Runs a function of a lowered program on a frame. The engine owns the
// frame and does every read and write of it through Module::val_offset and
// the adjoint cells, so an implementation only executes the function.
class LoopRunner {
 public:
  virtual ~LoopRunner() = default;
  // Called once per lowered program, at its compile_after_runs()-th
  // forward (counted over every executor copy that shares the program). A
  // non-null result runs that program's functions in place of run() from
  // then on; executor copies of the engine share it with the program.
  virtual std::shared_ptr<const JitRunner> compile(const LoopProgram&) {
    return nullptr;
  }
  virtual uint32_t compile_after_runs(const LoopProgram&) const noexcept {
    return 1;
  }
  // 0, or 1 with frame.exception set. Never throws.
  virtual int32_t run(const Module& m, uint32_t fn,
                      IrFrame& frame) noexcept = 0;
  virtual const char* name() const noexcept = 0;
};

class InterpLoopRunner final : public LoopRunner {
 public:
  int32_t run(const Module& m, uint32_t fn, IrFrame& frame) noexcept override {
    return interpret(m, fn, frame);
  }
  const char* name() const noexcept override { return "interp"; }
};

// The default runner: each program compiled to native code under `policy`
// (Fwd, Bwd and the tape-free primal as one module), the interpreter for
// any program or function that it cannot compile.
class JitLoopRunner final : public LoopRunner {
 public:
  explicit JitLoopRunner(JitPolicy policy = {}) : policy_(policy) {}
  std::shared_ptr<const JitRunner> compile(const LoopProgram& prog) override;
  // Under JitMode::Auto, the first forward for a program with a loop of
  // unknown length or at least kJitEagerWork ops per run, and
  // JitPolicy::min_runs for a smaller one (jit_compile_after). The first
  // forward otherwise, where Force compiles and Off records why it does not.
  uint32_t compile_after_runs(const LoopProgram& prog) const noexcept override;
  int32_t run(const Module& m, uint32_t fn, IrFrame& frame) noexcept override {
    return interpret(m, fn, frame);
  }
  const char* name() const noexcept override { return "jit"; }
  const JitPolicy& policy() const { return policy_; }

 private:
  JitPolicy policy_;
};

// The OP_LOOP kernel state. The first forward of each kind lowers the plan;
// a change in the data-only imports lowers it again. A no-reverse forward
// runs the gradient program if there is one. Not thread safe: each executor
// has its own. Without an explicit runner the engine uses a JitLoopRunner
// with options.jit and the environment.
class LoopEngine final : public KernelState {
 public:
  explicit LoopEngine(const StructuredLoop& plan, LoopLowerOptions options = {},
                      std::unique_ptr<LoopRunner> runner = nullptr);
  ~LoopEngine() override;
  // A copy of an executor shares the lowered programs of the same plan.
  bool clone_from(const KernelState& other) override;
  LoopEngine(const LoopEngine&) = delete;
  LoopEngine& operator=(const LoopEngine&) = delete;

  // OP_LOOP's forward and backward: ctx.in are the graph inputs that the
  // imports read, ctx.out the outputs and then the target.
  void forward(KernelCtx& ctx);
  void backward(KernelCtx& ctx);

  const StructuredLoop& plan() const { return plan_; }
  // The program of a kind, or null before its first forward.
  const LoopProgram* program(LoopProgramKind kind) const;
  // Doubles on the f64 tape after the last forward that recorded one.
  int64_t last_tape_doubles() const { return last_tape_; }
  // Programs lowered so far, counting rebuilds.
  int64_t programs_built() const { return built_; }
  // The compiled form of a kind's program, or null before the runner has
  // compiled it (see LoopRunner::compile_after_runs) or when it compiles
  // nothing.
  const JitRunner* jit(LoopProgramKind kind) const;
  const LoopRunner& runner() const { return *runner_; }

 private:
  struct Bound;
  struct JitSlot;
  Bound& bind(KernelCtx& ctx, LoopProgramKind kind);

  const StructuredLoop& plan_;
  LoopLowerOptions options_;
  std::unique_ptr<LoopRunner> runner_;
  std::unique_ptr<Bound> bound_[3];  // by LoopProgramKind
  std::vector<double> data_only_;    // the data-only imports the programs saw
  Bound* ready_ = nullptr;           // the Fwd of this program awaits a Bwd
  int64_t last_tape_ = 0;
  int64_t built_ = 0;
};

KernelState* make_stanlir_loop_state(const stanli::Op& op, const Slot* slots);
void stanlir_loop_forward(KernelCtx& ctx);
void stanlir_loop_backward(KernelCtx& ctx);

}  // namespace ir
}  // namespace stanli

#endif
