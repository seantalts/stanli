// StanLirRunner and the interpreter backend (stanlir_runner.hpp).
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_lower_graph.hpp>

#include <atomic>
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

class InterpBackend final : public RunnerBackend {
 public:
  explicit InterpBackend(std::shared_ptr<const StanLirProgram> program)
      : program_(std::move(program)),
        interp_(*program_->module, program_->ad, program_->plain_fn,
                program_->wa_fn) {}

  Engine engine() const override { return Engine::Interp; }

  double forward(const double* in, double* out) override {
    if (program_->ad.fwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no gradient function");
    const double lp = interp_.forward(in);
    if (out) interp_.read_results(program_->ad.fwd_fn, out);
    return lp;
  }

  void reverse(const double* out_adj, double lp_adj, double* in_adj) override {
    if (program_->ad.bwd_fn == kNone)
      throw std::logic_error("StanLIR: the program has no reverse function");
    interp_.reverse(out_adj, lp_adj, in_adj);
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
    const double lp = interp_.forward_double(in);
    if (out) interp_.read_results(fn, out);
    return lp;
  }

  void write_array(const double* in, double* out, WaRng* rng) override {
    interp_.write_array(in, out, rng);
  }

  void set_print_sink(std::string* sink) override {
    interp_.set_print_sink(sink);
  }

 private:
  std::shared_ptr<const StanLirProgram> program_;
  InterpRunner interp_;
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
  if (program && program->kind == ProgramKind::Graph)
    return make_graph_backend(std::move(program));
  return std::make_unique<InterpBackend>(std::move(program));
}

StanLirRunner::StanLirRunner(std::shared_ptr<const StanLirProgram> program,
                             bool allow_native)
    : program_(std::move(program)) {
  if (!program_ || !program_->module)
    throw std::logic_error("StanLIR: a runner needs a program");
  if (allow_native)
    if (const NativeBackendFactory factory = native_backend_factory())
      backend_ = factory(program_);
  if (!backend_) backend_ = make_interp_backend(program_);
}

void StanLirRunner::callback_jacobian(const double* in, double* out,
                                      double* jac) {
  const int64_t n_in = program_->n_inputs();
  const int64_t n_out = program_->n_outputs();
  callback_forward(in, out);
  std::vector<double> seed((size_t)n_out, 0.0);
  for (int64_t r = 0; r < n_out; ++r) {
    seed[(size_t)r] = 1.0;
    callback_backward(seed.data(), jac + r * n_in);
    seed[(size_t)r] = 0.0;
  }
}

}  // namespace ir
}  // namespace stanli
