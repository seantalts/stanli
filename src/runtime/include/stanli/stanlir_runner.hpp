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
// The engine: the interpreter, which switches to the program's native code
// (JitRunner, jit_veclift.hpp). The program compiles once it has run a
// number of times that its static work decides (estimate_work,
// jit_compile_after): once for a solver callback, a loop of unknown length
// or a long program, and JitPolicy::min_runs times for a short one
// (stanlir_runner.cpp, compile_after_runs). The compile runs on a worker
// thread while the runners keep interpreting, and each runner takes the
// code at the start of its next evaluation, so the switch point depends
// on timing; both paths give the same bits (test_jit_bits). JitCompile
// says where the compile runs. STANLI_DISABLE_JIT=1, STANLI_JIT_FORCE=1,
// STANLI_JIT_SYNC=1 and STANLI_JIT_STATS=1 apply (JitPolicy::apply_env); a
// build without the JIT, or a process that refuses executable memory,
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
  Model,      // a whole model's log_prob or write_array (lower_mir_model)
  Callback,   // a solver callback: (t, y[, y'], theta..., x_r...) -> f
  RegionMap,  // a mapped loop body: live-ins -> live-outs (+ target)
  Function,   // a standalone function (e.g., reduce_sum chunk)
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
struct CallbackArgLayout {
  bool is_dyn = false;
  uint8_t rank = 0;          // 0 for scalar, 1..4 for container
  bool matrix_leaf = false;  // matches TypeFlags::kMatrixLeaf
  bool is_int = false;       // Elem::I32 vs Elem::F64
  bool active = false;       // participates in reverse AD
  int64_t static_len = 0;    // valid iff !is_dyn
};

struct CallbackLayout {
  int64_t n_y = 0;
  int64_t n_yp = 0;
  int64_t n_theta = 0;
  int64_t n_xr = 0;
  bool dae = false;
  // Dynamic callback arguments excluded from static x_r packing.
  std::vector<CallbackArgLayout> dyn_args;
};

struct StanLirProgram {
  std::shared_ptr<const Module> module;
  // The Fwd/Bwd pair of the function that takes a gradient. Absent
  // (kNone) for a forward-only program, such as write_array.
  AdResult ad;
  // The plain function before AD: log_prob<double>, and the callback value
  // when no derivative is needed.
  uint32_t plain_fn = kNone;
  // A forward-only function of generated quantities.
  uint32_t wa_fn = kNone;
  ProgramKind kind = ProgramKind::Model;
  std::vector<LiveIn> ins;
  std::vector<LiveOut> outs;
  // The function adds to the target (region maps); the delta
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

struct JitSlot;

class StanLirRunner {
 public:
  explicit StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                         bool allow_native = true);
  ~StanLirRunner();
  StanLirRunner(const StanLirRunner&) = delete;
  StanLirRunner& operator=(const StanLirRunner&) = delete;
  StanLirRunner(StanLirRunner&&) = delete;
  StanLirRunner& operator=(StanLirRunner&&) = delete;

  // Native once this runner runs generated code.
  Engine engine() const;
  // Native once this runner's gradient runs generated code. engine() is
  // already Native when only the values function (forward_values) does.
  Engine gradient_engine() const;
  const StanLirProgram& program() const;
  void set_print_sink(std::string* sink);
  // The team that the program's reduce_sum kernels run their children on.
  void set_reduce_context(ReduceExecutionContext* context);

  // Islands and region maps.
  // Fwd with the tape. Writes the outputs, returns the target delta.
  double forward(const double* in, double* out);
  // A forward and a reverse sweep seeded with lp_adj = 1, as
  // set_reduce_context(context), forward(in, out), reverse(nullptr, 1, grad).
  double gradient(ReduceExecutionContext* context, const double* in,
                  double* out, double* grad);
  // Serial chunk gradient fast path (requires joint FwdBwd and matching
  // parameter count): reloads all inputs when `reload_all` is true or only
  // the first two scalar inputs (lo, hi) otherwise, and accumulates each
  // parameter cell's adjoint directly into `dst_ptrs[i]` (+=) when non-null.
  bool gradient_chunk_add(ReduceExecutionContext* context, const double* in,
                          bool reload_all, bool skip_prefix,
                          double* const* dst_ptrs, size_t n_dsts,
                          double* lp_out, bool* prefix_clean_out);
  std::vector<int64_t> param_lengths() const;
  // Direct function-pointer fast path for steady-state native gradient
  // evaluation once the main JIT group is attached. Empty when unavailable.
  FastGradFn fast_grad() const noexcept;
  // Direct function-pointer fast path for steady-state native solver callback
  // evaluation, hoisted once per solve. Triggers JIT compilation on first use.
  FastCallbackFn fast_callback();
  // Rethrows the stored exception after a FastGradFn or FastCallbackFn call
  // returned 1.
  [[noreturn]] void rethrow_failure();
  // One reverse sweep after forward: out_adj seeds the outputs (null:
  // zero), lp_adj the target. Writes d/d(in) into in_adj (overwrites).
  void reverse(const double* out_adj, double lp_adj, double* in_adj);
  // The outputs of the last forward, again (a gradient leaves them unread).
  void read_outputs(double* out) const;
  // The same sweep, continuing from the caller's adjoints: in_adj holds
  // each input's adjoint so far on entry and its total on return, and the
  // sweep adds into it in the program's own order (as a var's adjoint
  // accumulates in CmdStan).
  void reverse_continue(const double* out_adj, double lp_adj, double* in_adj);
  // The plain function on values only (log_prob<double>).
  double forward_values(const double* in, double* out, WaRng* rng = nullptr);
  // The forward-only generated-quantities function.
  void write_array(const double* in, double* out, WaRng* rng = nullptr);

  // Callbacks: one forward, then any number of vector-Jacobian products.
  void callback_forward(const double* in, double* out) { forward(in, out); }
  void callback_backward(const double* seeds, double* grad) {
    reverse(seeds, 0.0, grad);
  }
  // The outputs and the Jacobian rows d out / d in from one forward and one
  // reverse sweep per output, as `io` says (InterpRunner::
  // callback_jacobian); its parameters are the program's inputs.
  void callback_jacobian(const JacobianIo& io);
  InterpRunner& interp() noexcept { return interp_; }

 private:
  void on_run(uint8_t g = 0) {
    if (slot_ && !attached_[g]) attach(g);
  }
  [[gnu::noinline]] void attach(uint8_t g);
  void release_slot() noexcept;

  std::shared_ptr<const StanLirProgram> program_;
  InterpRunner interp_;
  std::shared_ptr<JitSlot> slot_;
  uint8_t values_group_ = 0;
  bool attached_[2] = {false, false};
};

// Whether this build and process compile in the background
// (JitCompile::Background): a JIT build on a platform other than
// WebAssembly, in a process that can map executable memory.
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
