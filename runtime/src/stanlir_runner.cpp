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

// Whether forward_values runs a function of its own (the plain function
// before AD) beside a gradient, which neither the gradient, a forward nor
// write_array runs. A solver calls a callback's values and its Jacobian
// alike, hundreds of times per solve, so a callback keeps one group.
bool separate_values(const StanLirProgram& p) {
  const uint32_t f = p.plain_fn;
  return f != kNone && p.ad.fwd_fn != kNone && f != p.ad.fwd_fn &&
         f != p.ad.bwd_fn && f != p.wa_fn && p.kind != ProgramKind::Callback;
}

// The functions that a program compiles together. A gradient, a forward, a
// callback Jacobian and write_array run the main group; forward_values
// runs the values group when the program has a separate plain function,
// and the main group otherwise. Each group compiles at the
// compile_after_runs()-th run of the program. The values group waits
// longer, for JitPolicy::min_runs runs of the program or one runner's
// second run, whichever comes first: a sampler runs log_prob<double> once
// per chain while it initializes, a caller of log_density runs it again
// and again on one runner, and a standalone function call makes a runner
// for each call.
enum JitGroup { kMainGroup = 0, kValuesGroup = 1 };

// A group's compiled code, made once at the group's
// compile_after_runs()-th run and shared by every runner of the program
// (chains, solver copies, reduce_sum workers), possibly on other threads.
// It lives in StanLirProgram::native_code.
struct JitPart {
  std::mutex mu;
  std::atomic<int64_t> runs{0};
  std::atomic<bool> done{false};
  std::shared_ptr<const JitRunner> jit;  // set under mu before done
};

struct JitSlot {
  JitPolicy policy;
  uint32_t after[2] = {1, 1};
  // The run of the values group at which a runner that has run it before
  // may compile it (see JitGroup).
  uint32_t values_early = 1;
  JitPart part[2];

  // Counts a run of group g and compiles the group at the threshold. A
  // thread that finds another one compiling keeps interpreting.
  std::shared_ptr<const JitRunner> on_run(const StanLirProgram& p, JitGroup g,
                                          bool again = false) {
    JitPart& q = part[g];
    if (q.done.load(std::memory_order_acquire)) return q.jit;
    const int64_t n = q.runs.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n < (int64_t)after[g] && !(again && n >= (int64_t)values_early))
      return nullptr;
    std::unique_lock<std::mutex> lock(q.mu, std::try_to_lock);
    if (!lock.owns_lock()) return nullptr;
    if (!q.done.load(std::memory_order_relaxed)) {
      JitEntries e;
      std::string label = std::string("stanlir ") + kind_name(p.kind);
      if (g == kMainGroup) {
        e.fwd = p.ad.fwd_fn;
        e.bwd = p.ad.bwd_fn;
        e.write_array = p.wa_fn;
        // The crate ignores a function's role, so the plain function takes
        // the remaining slot when no other group runs it.
        if (!separate_values(p)) e.jvp = p.plain_fn;
        // A solver takes a callback's Jacobian through one entry.
        e.jacobian = p.kind == ProgramKind::Callback && p.multi_sweep &&
                     p.ad.fwd_fn != kNone && p.ad.bwd_fn != kNone;
      } else {
        e.fwd = p.plain_fn;
        label += " values";
      }
      try {
        q.jit = JitRunner::compile(*p.module, e, policy, label);
      } catch (...) {
        q.jit = nullptr;  // out of memory: keep interpreting
      }
      if (q.jit && !q.jit->compiled()) q.jit = nullptr;
      q.done.store(true, std::memory_order_release);
    }
    return q.jit;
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
      for (JitPart& q : slot->part)
        q.done.store(true, std::memory_order_relaxed);
      if (slot->policy.mode == JitMode::Off && slot->policy.stats)
        (void)JitRunner::compile(
            *program.module, JitEntries{}, slot->policy,
            std::string("stanlir ") + kind_name(program.kind));
    }
    // Every module compiles whatever its size: the run count decides.
    slot->policy.min_ops = 1;
    slot->policy.loop_min_ops = 1;
    slot->after[kMainGroup] = compile_after_runs(program, slot->policy);
    slot->values_early = slot->after[kMainGroup];
    slot->after[kValuesGroup] =
        slot->policy.mode == JitMode::Auto
            ? std::max(slot->after[kMainGroup], slot->policy.min_runs)
            : slot->after[kMainGroup];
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
        slot_(jit ? jit_slot(*program_) : nullptr),
        values_group_(separate_values(*program_) ? kValuesGroup : kMainGroup) {
    // Without a separate values group, the main group's code serves both.
    attached_[kValuesGroup] = values_group_ == kMainGroup;
  }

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
    on_run(values_group_);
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

  void read_outputs(double* out) const override {
    interp_.read_results(program_->ad.fwd_fn, out);
  }

  void set_reduce_context(ReduceExecutionContext* context) override {
    interp_.set_reduce_context(context);
  }

  bool jacobian(const JacobianIo& io) override {
    if (program_->ad.fwd_fn == kNone || program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    on_run();
    interp_.callback_jacobian(io);
    return true;
  }

 private:
  // Counts a run of group g, and attaches the group's compiled code once
  // there is some. Reverse sweeps follow a forward, so only forwards count.
  void on_run(JitGroup g = kMainGroup) {
    if (!slot_ || attached_[g]) return;
    const bool again = g == kValuesGroup && ++values_runs_ >= 2;
    if (std::shared_ptr<const JitRunner> code =
            slot_->on_run(*program_, g, again)) {
      if (g == kMainGroup)
        interp_.set_jit(std::move(code));
      else
        interp_.set_values_jit(std::move(code));
    }
    if (slot_->part[g].done.load(std::memory_order_acquire))
      attached_[g] = true;
    if (attached_[kMainGroup] && attached_[kValuesGroup]) slot_.reset();
  }

  std::shared_ptr<const StanLirProgram> program_;
  InterpRunner interp_;
  std::shared_ptr<JitSlot> slot_;
  JitGroup values_group_;
  bool attached_[2] = {false, false};
  // This runner's runs of the values group (see JitGroup).
  uint32_t values_runs_ = 0;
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

void StanLirRunner::jacobian_by_sweeps(const JacobianIo& io) {
  const int64_t n_in = program_->n_inputs();
  const int64_t n_out = program_->n_outputs();
  std::vector<double> in, out((size_t)n_out), seed((size_t)n_out, 0.0),
      grad((size_t)n_in);
  for (size_t p = 0; p < program_->ins.size(); ++p)
    in.insert(in.end(), io.inputs[p], io.inputs[p] + program_->ins[p].len);
  callback_forward(in.data(), out.data());
  if (io.results) std::copy(out.begin(), out.end(), io.results);
  for (int64_t r = 0; r < n_out; ++r) {
    seed[(size_t)r] = 1.0;
    callback_backward(seed.data(), grad.data());
    seed[(size_t)r] = 0.0;
    const double* g = grad.data();
    for (size_t p = 0; p < program_->ins.size(); ++p) {
      const int64_t len = program_->ins[p].len;
      if (double* dst = io.cols[p])
        std::copy(g, g + len, dst + r * io.row_stride[p]);
      g += len;
    }
  }
}

}  // namespace ir
}  // namespace stanli
