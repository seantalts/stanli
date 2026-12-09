// StanLirRunner and the interpreter backend (stanlir_runner.hpp).
#include <stanli/stanlir_runner.hpp>

#include <stanli/stanlir_jit_runner.hpp>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace stanli {
namespace ir {

int64_t StanLirProgram::n_inputs() const {
  int64_t n = 0;
  for (const LiveIn& in : ins) n += in.len;
  return n;
}

int64_t StanLirProgram::n_outputs() const {
  int64_t n = 0;
  for (const LiveOut& out : outs) n += out.len;
  return n;
}

namespace {

std::atomic<NativeBackendFactory> g_native_factory{nullptr};

// The run of a program at which StanLirRunner compiles it under
// JitMode::Auto (every program compiles on its first run under
// JitMode::Force). The count comes from the program's static work
// (estimate_work, jit_compile_after): a program with a While, a loop of
// unknown length or at least kJitEagerWork ops per run compiles on its
// first run, and a smaller one at policy.min_runs, so that a block that
// runs once (transformed data, a one-off log density) never pays for a
// compile. A solver calls its callback hundreds of times in the first
// gradient, so a callback compiles on its first run, and a region map,
// which runs a whole loop per call, waits at most 4 runs. The count never
// depends on timing or data, and both paths give the same bits.
uint32_t compile_after_runs(const StanLirProgram& p, const JitPolicy& policy) {
  if (policy.mode != JitMode::Auto) return 1;
  // The reverse sweep mirrors the forward's loops (its trip counts come off
  // the tape), so the forward functions measure the work.
  const uint32_t fns[] = {p.ad.fwd_fn, p.wa_fn, p.plain_fn};
  const uint32_t after =
      jit_compile_after(estimate_work(*p.module, fns, 3), policy);
  switch (p.kind) {
    case ProgramKind::Callback:
      return 1;
    case ProgramKind::RegionMap:
      return std::min<uint32_t>(after, 4);
    case ProgramKind::Island:
    case ProgramKind::Function:
      break;
  }
  return after;
}

const char* kind_name(ProgramKind kind) {
  switch (kind) {
    case ProgramKind::Island:
      return "island";
    case ProgramKind::Callback:
      return "callback";
    case ProgramKind::RegionMap:
      return "region_map";
    case ProgramKind::Function:
      break;
  }
  return "function";
}

// A program's compiled code, made once at the program's
// compile_after_runs()-th run and shared by every runner of the program
// (chains, solver copies, reduce_sum workers), possibly on other threads.
// It lives in StanLirProgram::native_code.
struct JitSlot {
  JitPolicy policy;
  uint32_t after = 1;
  std::mutex mu;
  std::atomic<int64_t> runs{0};
  std::atomic<bool> done{false};
  std::shared_ptr<const JitRunner> jit;  // set under mu before done

  // Counts a run and compiles at the threshold. A thread that finds
  // another one compiling keeps interpreting.
  std::shared_ptr<const JitRunner> on_run(const StanLirProgram& p) {
    if (done.load(std::memory_order_acquire)) return jit;
    if (runs.fetch_add(1, std::memory_order_relaxed) + 1 < (int64_t)after)
      return nullptr;
    std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
    if (!lock.owns_lock()) return nullptr;
    if (!done.load(std::memory_order_relaxed)) {
      JitEntries e;
      e.fwd = p.ad.fwd_fn;
      e.bwd = p.ad.bwd_fn;
      e.write_array = p.wa_fn;
      // The crate ignores a function's role, so the plain function takes
      // the remaining slot.
      e.jvp = p.plain_fn;
      // A solver takes a callback's Jacobian through one entry.
      e.jacobian = p.kind == ProgramKind::Callback && p.multi_sweep &&
                   p.ad.fwd_fn != kNone && p.ad.bwd_fn != kNone;
      try {
        jit = JitRunner::compile(*p.module, e, policy,
                                 std::string("stanlir ") + kind_name(p.kind));
      } catch (...) {
        jit = nullptr;  // out of memory: keep interpreting
      }
      if (jit && !jit->compiled()) jit = nullptr;
      done.store(true, std::memory_order_release);
    }
    return jit;
  }
};

// The program's slot, made with the policy of the environment when its
// first runner is built; null when the JIT is off.
std::shared_ptr<JitSlot> jit_slot(const StanLirProgram& program) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!program.native_code) {
    auto slot = std::make_shared<JitSlot>();
    slot->policy.apply_env();
    if (slot->policy.mode == JitMode::Off || !jit_compiled_in()) {
      // Remember the decision: an empty slot that never compiles.
      slot->done.store(true, std::memory_order_relaxed);
      if (slot->policy.mode == JitMode::Off && slot->policy.stats)
        (void)JitRunner::compile(
            *program.module, JitEntries{}, slot->policy,
            std::string("stanlir ") + kind_name(program.kind));
    }
    // Every module compiles whatever its size: the run count decides.
    slot->policy.min_ops = 1;
    slot->policy.loop_min_ops = 1;
    slot->after = compile_after_runs(program, slot->policy);
    program.native_code = std::static_pointer_cast<const void>(slot);
  }
  return std::const_pointer_cast<JitSlot>(
      std::static_pointer_cast<const JitSlot>(program.native_code));
}

class InterpBackend final : public RunnerBackend {
 public:
  InterpBackend(std::shared_ptr<const StanLirProgram> program, bool jit)
      : program_(std::move(program)),
        interp_(*program_->module, program_->ad, program_->plain_fn,
                program_->wa_fn),
        slot_(jit ? jit_slot(*program_) : nullptr) {}

  Engine engine() const override {
    return interp_.jit() ? Engine::Native : Engine::Interp;
  }

  double forward(const double* in, double* out) override {
    if (program_->ad.fwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    on_run();
    const double lp = interp_.forward(in);
    if (out) interp_.read_results(program_->ad.fwd_fn, out);
    return lp;
  }

  void reverse(const double* out_adj, double lp_adj, double* in_adj) override {
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.reverse(out_adj, lp_adj, in_adj);
  }

  double gradient(ReduceExecutionContext* context, const double* in,
                  double* out, double* grad) override {
    if (program_->ad.fwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.set_reduce_context(context);
    if (slot_) on_run();
    const double lp = interp_.forward(in);
    if (out) interp_.read_results(program_->ad.fwd_fn, out);
    interp_.reverse(nullptr, 1.0, grad);
    return lp;
  }

  void reverse_continue(const double* out_adj, double lp_adj,
                        double* in_adj) override {
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.reverse_continue(out_adj, lp_adj, in_adj);
  }

  int64_t n_inputs() const override { return program_->n_inputs(); }

  double forward_values(const double* in, double* out) override {
    const uint32_t fn =
        program_->plain_fn != kNone ? program_->plain_fn : program_->ad.fwd_fn;
    if (fn == kNone)
      throw std::logic_error("StanLIR: the program has no value function");
    on_run();
    const double lp = interp_.forward_double(in);
    if (out) interp_.read_results(fn, out);
    return lp;
  }

  void write_array(const double* in, double* out, WaRng* rng) override {
    on_run();
    interp_.write_array(in, out, rng);
  }

  void set_print_sink(std::string* sink) override {
    interp_.set_print_sink(sink);
  }

  void set_reduce_context(ReduceExecutionContext* context) override {
    interp_.set_reduce_context(context);
  }

  bool jacobian(const double* const* inputs,
                const JacobianSink& sink) override {
    if (program_->ad.fwd_fn == kNone || program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    on_run();
    interp_.callback_jacobian(inputs, sink);
    return true;
  }

 private:
  // Counts a run of the program, and attaches its compiled code once there
  // is some. Reverse sweeps follow a forward, so only forwards count.
  void on_run() {
    if (!slot_) return;
    if (std::shared_ptr<const JitRunner> code = slot_->on_run(*program_))
      interp_.set_jit(std::move(code));
    if (slot_->done.load(std::memory_order_acquire)) slot_.reset();
  }

  std::shared_ptr<const StanLirProgram> program_;
  InterpRunner interp_;
  std::shared_ptr<JitSlot> slot_;
};

}  // namespace

void set_native_backend_factory(NativeBackendFactory factory) {
  g_native_factory.store(factory);
}

NativeBackendFactory native_backend_factory() {
  return g_native_factory.load();
}

std::unique_ptr<RunnerBackend> make_interp_backend(
    std::shared_ptr<const StanLirProgram> program) {
  return std::make_unique<InterpBackend>(std::move(program), false);
}

StanLirRunner::StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                             bool allow_native)
    : program_(std::move(program)) {
  if (!program_ || !program_->module)
    throw std::logic_error("StanLIR: a runner needs a program");
  if (allow_native)
    if (const NativeBackendFactory factory = native_backend_factory())
      backend_ = factory(program_);
  // The default: the interpreter, which runs the program's Cranelift code
  // once the program has compiled (JitRunner).
  if (!backend_)
    backend_ = std::make_unique<InterpBackend>(program_, allow_native);
}

void StanLirRunner::callback_jacobian(const double* const* inputs,
                                      const JacobianSink& sink) {
  if (backend_->jacobian(inputs, sink)) return;
  const int64_t n_in = program_->n_inputs();
  const int64_t n_out = program_->n_outputs();
  std::vector<double> in, out((size_t)n_out), seed((size_t)n_out, 0.0),
      grad((size_t)n_in);
  for (size_t p = 0; p < program_->ins.size(); ++p)
    in.insert(in.end(), inputs[p], inputs[p] + program_->ins[p].len);
  callback_forward(in.data(), out.data());
  if (sink.results) std::copy(out.begin(), out.end(), sink.results);
  for (int64_t r = 0; r < n_out; ++r) {
    seed[(size_t)r] = 1.0;
    callback_backward(seed.data(), grad.data());
    seed[(size_t)r] = 0.0;
    const double* g = grad.data();
    for (size_t p = 0; p < program_->ins.size(); ++p) {
      const int64_t len = program_->ins[p].len;
      if (double* dst = sink.cols[p])
        std::copy(g, g + len, dst + r * sink.row_stride[p]);
      g += len;
    }
  }
}

}  // namespace ir
}  // namespace stanli
