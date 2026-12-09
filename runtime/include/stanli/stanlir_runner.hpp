// The seam between StanLIR's callers and its executors.
//
// A StanLirProgram is immutable after it is built: the post-AD Module, the
// functions to run, and how the caller's flat inputs and outputs map onto
// the functions' parameters and results. Chains, nested solver callbacks and
// reduce_sum workers share one program through a shared_ptr.
//
// A StanLirRunner is one activation: its own IrFrame, TapeArena, kernel
// contexts and KernelStates. A kernel that runs a nested StanLIR function
// (an ODE right-hand side inside a solver, say) owns a runner of its own, so
// the inner activation never touches the outer frame, and an exception in
// the inner one unwinds through its own runner only.
//
// The engine: a registered native backend when one accepts the program,
// otherwise the interpreter, which switches to the program's Cranelift code
// (JitRunner, rust/stanli_jit). The program compiles once it has run a
// number of times that its static work decides (estimate_work,
// jit_compile_after): once for a solver callback, a loop of unknown length
// or a long program, and JitPolicy::min_runs times for a short one
// (stanlir_runner.cpp, compile_after_runs). The compile runs on a worker
// thread while the runners keep interpreting, and each runner takes the
// code at the start of its next evaluation, so the switch point depends
// on timing; both paths give the same bits (test_jit_bits). JitCompile
// says where the compile runs. STANLI_DISABLE_JIT=1, STANLI_JIT_FORCE=1,
// STANLI_JIT_SYNC=1 and STANLI_JIT_STATS=1 apply (JitPolicy::apply_env); a
// build without the crate, or a process that refuses executable memory,
// interprets.
#ifndef STANLI_STANLIR_RUNNER_HPP
#define STANLI_STANLIR_RUNNER_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

enum class ProgramKind : uint8_t {
  Island,     // a region of a model block: live-ins -> live-outs (+ target)
  Callback,   // a solver callback: (t, y[, y'], theta..., x_r...) -> f
  RegionMap,  // a mapped loop body: live-ins -> live-outs (+ target)
  Function,   // a standalone function, or a whole model's log_prob or
              // write_array (lower_mir_model)
};

// One flat input of the program, in parameter order.
struct LiveIn {
  std::string name;
  int64_t len = 0;
  // Whether the caller's value may carry a derivative; inactive inputs get
  // no adjoint (Function::param_active).
  bool active = true;
  // Whether CmdStan holds the value as a var (kStaticVar): this selects
  // overloads and laws and never changes.
  bool static_var = true;
};

// One flat output, in result order.
struct LiveOut {
  std::string name;
  int64_t len = 0;
  bool is_int = false;
};

// A callback's calling convention (the packing of rhs_arg.hpp's RhsArg):
// inputs are t, y, then y' for a DAE, then the active real arguments
// (theta) and the data real arguments (x_r), each packed in source order.
struct CallbackLayout {
  int64_t n_y = 0;
  int64_t n_yp = 0;
  int64_t n_theta = 0;
  int64_t n_xr = 0;
  bool dae = false;
};

struct StanLirProgram {
  std::shared_ptr<const Module> module;
  // The Fwd/Bwd pair of the function that takes a gradient. Absent
  // (kNone) for a forward-only program, such as a generated-quantities
  // island.
  AdResult ad;
  // The plain function before AD: log_prob<double>, and the callback value
  // when no derivative is needed.
  uint32_t plain_fn = kNone;
  // A forward-only function of generated quantities.
  uint32_t wa_fn = kNone;
  ProgramKind kind = ProgramKind::Island;
  std::vector<LiveIn> ins;
  std::vector<LiveOut> outs;
  // The function adds to the target (islands and region maps); the delta
  // is returned beside the outputs.
  bool has_target = false;
  // print, reject or fatal_error: the program runs even when no output is
  // read.
  bool has_effect = false;
  // The Bwd may run many times after one Fwd (callbacks).
  bool multi_sweep = false;
  CallbackLayout callback;
  // The program's JIT state (a JitSlot of stanlir_runner.cpp: the run
  // count and the compiled code), shared by every runner of the program.
  // The program is otherwise immutable; this is written once, under a
  // lock, when the first runner is built.
  mutable std::shared_ptr<const void> native_code;

  int64_t n_inputs() const;
  int64_t n_outputs() const;
};

enum class Engine : uint8_t { Interp, Native };

// What a runner does; the interpreter and the JIT each provide one.
class RunnerBackend {
 public:
  virtual ~RunnerBackend() = default;
  virtual Engine engine() const = 0;
  // Fwd with the tape. Writes the outputs, returns the target delta.
  virtual double forward(const double* in, double* out) = 0;
  // One reverse sweep after forward: out_adj seeds the outputs (null:
  // zero), lp_adj the target. Writes d/d(in) into in_adj (overwrites).
  virtual void reverse(const double* out_adj, double lp_adj,
                       double* in_adj) = 0;
  // The same sweep, continuing from the caller's adjoints: in_adj holds
  // each input's adjoint so far on entry and its total on return, and the
  // sweep adds into it in the program's own order (as a var's adjoint
  // accumulates in CmdStan) rather than adding one rounded subtotal at the
  // end. The default adds the subtotal; the interpreter continues exactly.
  virtual void reverse_continue(const double* out_adj, double lp_adj,
                                double* in_adj) {
    std::vector<double> fresh(static_cast<size_t>(n_inputs()));
    reverse(out_adj, lp_adj, fresh.data());
    for (size_t k = 0; k < fresh.size(); ++k) in_adj[k] += fresh[k];
  }
  virtual int64_t n_inputs() const = 0;
  // The plain function on values only (log_prob<double>).
  virtual double forward_values(const double* in, double* out) = 0;
  // The forward-only generated-quantities function.
  virtual void write_array(const double* in, double* out, WaRng* rng) = 0;
  virtual void set_print_sink(std::string* sink) = 0;
  // The outputs of the last forward, again (a gradient leaves them unread).
  virtual void read_outputs(double* out) const = 0;
  // A callback's outputs and Jacobian rows d out / d in, as `io` says
  // (InterpRunner::callback_jacobian). Returns false when the backend
  // leaves that to forward and reverse.
  virtual bool jacobian(const JacobianIo& io) {
    (void)io;
    return false;
  }
  // The team that the program's reduce_sum kernels run their children on.
  virtual void set_reduce_context(ReduceExecutionContext* context) {
    (void)context;
  }
  // set_reduce_context, forward and reverse(nullptr, 1, grad) in one call,
  // with the same results.
  virtual double gradient(ReduceExecutionContext* context, const double* in,
                          double* out, double* grad) {
    set_reduce_context(context);
    const double lp = forward(in, out);
    reverse(nullptr, 1.0, grad);
    return lp;
  }
};

// A JIT backend registers a factory. It returns null to decline a program,
// and the runner then interprets it. The factory must decide from the
// program alone.
using NativeBackendFactory = std::unique_ptr<RunnerBackend> (*)(
    const std::shared_ptr<const StanLirProgram>&);
void set_native_backend_factory(NativeBackendFactory factory);
NativeBackendFactory native_backend_factory();

class StanLirRunner {
 public:
  explicit StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                         bool allow_native = true);
  StanLirRunner(const StanLirRunner&) = delete;
  StanLirRunner& operator=(const StanLirRunner&) = delete;
  StanLirRunner(StanLirRunner&&) = default;
  StanLirRunner& operator=(StanLirRunner&&) = default;

  // Native once this runner runs generated code.
  Engine engine() const { return backend_->engine(); }
  const StanLirProgram& program() const { return *program_; }
  void set_print_sink(std::string* sink) { backend_->set_print_sink(sink); }
  void set_reduce_context(ReduceExecutionContext* context) {
    backend_->set_reduce_context(context);
  }

  // Islands and region maps.
  double forward(const double* in, double* out) {
    return backend_->forward(in, out);
  }
  // A forward and a reverse sweep seeded with lp_adj = 1, as
  // set_reduce_context(context), forward(in, out), reverse(nullptr, 1, grad).
  double gradient(ReduceExecutionContext* context, const double* in,
                  double* out, double* grad) {
    return backend_->gradient(context, in, out, grad);
  }
  void reverse(const double* out_adj, double lp_adj, double* in_adj) {
    backend_->reverse(out_adj, lp_adj, in_adj);
  }
  void read_outputs(double* out) const { backend_->read_outputs(out); }
  void reverse_continue(const double* out_adj, double lp_adj, double* in_adj) {
    backend_->reverse_continue(out_adj, lp_adj, in_adj);
  }
  double forward_values(const double* in, double* out) {
    return backend_->forward_values(in, out);
  }
  void write_array(const double* in, double* out, WaRng* rng = nullptr) {
    backend_->write_array(in, out, rng);
  }

  // Callbacks: one forward, then any number of vector-Jacobian products.
  void callback_forward(const double* in, double* out) {
    backend_->forward(in, out);
  }
  void callback_backward(const double* seeds, double* grad) {
    backend_->reverse(seeds, 0.0, grad);
  }
  // The outputs and the Jacobian rows d out / d in from one forward and one
  // reverse sweep per output, as `io` says (InterpRunner::
  // callback_jacobian); its parameters are the program's inputs.
  void callback_jacobian(const JacobianIo& io) {
    if (!backend_->jacobian(io)) jacobian_by_sweeps(io);
  }

 private:
  // callback_jacobian for a backend without its own.
  void jacobian_by_sweeps(const JacobianIo& io);

  std::shared_ptr<const StanLirProgram> program_;
  std::unique_ptr<RunnerBackend> backend_;
};

// The interpreter backend, for tests and for callers that must not use
// native code.
std::unique_ptr<RunnerBackend> make_interp_backend(
    std::shared_ptr<const StanLirProgram> program);

// Whether this build and process compile in the background
// (JitCompile::Background): a JIT build on a platform other than Windows
// and WebAssembly, in a process that can map executable memory.
bool background_jit_supported() noexcept;
// Waits until the worker of this process runs no compile and has none
// queued (or, while held, none that it may start).
void wait_for_background_jit();
// The cores this process may run on (its affinity mask on Linux, the
// hardware threads elsewhere). A program compiles in the background only
// while it has fewer runners than this, so that the worker has a core.
int jit_cores_available() noexcept;
// While held, the worker starts no queued compile; for tests that need a
// compile to stay queued.
void hold_background_jit(bool hold);

}  // namespace ir
}  // namespace stanli

#endif
