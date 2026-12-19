// A compiled model's StanLIR program and the runner that evaluates it.
//
// compile_model lowers MIR to one whole-model StanLIR program for log_prob
// and one for write_array (stanli/stanlir_lower_mir.hpp). ModelProgram
// carries such a program with the lengths of the buffers that an executor
// keeps for it: slot 0 holds the unconstrained parameters, and slot k + 1
// the program's output k (a constrained parameter of log_prob, or a column
// of write_array). Executor runs it with one ir::StanLirRunner; the C API,
// BridgeStan, the samplers and the tools use it under this name.
#ifndef STANLI_STANLIR_MODEL_RUNNER_HPP
#define STANLI_STANLIR_MODEL_RUNNER_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/structured_check.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

namespace ir {
struct StanLirProgram;
class StanLirRunner;
}  // namespace ir
struct WhitenSpec;

// Payload for generated runtime bound and dimension checks.
struct BoundCheckSpec {
  std::string name;
  bool bound_is_scalar = false;
  bool shapes_match = false;
  CheckGeometry geometry;
};

// OP_CONSTRAIN_UNIT_VECTOR variant: CmdStan runs the double overload, which
// checks that the norm is positive and finite. The var overload does not.
inline constexpr uint8_t kUnitVectorChecksNorm = 1;

struct ModelProgram {
  std::shared_ptr<const ir::StanLirProgram> program;
  // Slot k's length: slot 0 the unconstrained parameters, slot k + 1 the
  // program's output k.
  std::vector<int64_t> slot_lens;
  // write_array: runs forward only, and its executor refuses a gradient.
  bool forward_only = false;
  // The parallel_blas model option (CompileOptions::parallel_blas): the
  // accelerated BLAS calls of this program may use Accelerate's own threads
  // while the chains leave cores free (stanli/dense_blas.hpp).
  bool parallel_blas = false;
  // The change of variables of whiten_program: slot 0 then holds z, and the
  // executor gives the program q = q_hat + P^T L^{-T} z and adds the
  // constant log|det dq/dz| to the log density (stanli/whiten.hpp).
  std::shared_ptr<const WhitenSpec> whiten;
  // log_prob: whether the model has Jacobian terms (ir::LowerResult::
  // jacobian_terms), and whether this program leaves them out
  // (CompileOptions::include_jacobian). A model without them has one
  // program for both settings.
  bool jacobian_terms = false;
  bool jacobian_omitted = false;
  // Whether this program gives the density for CmdStan's jacobian flag.
  bool has_jacobian_setting(bool jacobian) const {
    return !jacobian_terms || jacobian != jacobian_omitted;
  }

  int add_slot(int64_t len) {
    slot_lens.push_back(len);
    return static_cast<int>(slot_lens.size()) - 1;
  }
};

class Executor {
 public:
  explicit Executor(ModelProgram p);
  // Copies share the program; parameters, outputs and the runner's state
  // are their own.
  Executor(const Executor& src);
  Executor& operator=(const Executor&) = delete;
  ~Executor();

  int64_t n_params() const { return n_params_; }
  // Doubles of the gradient buffer (none for a forward-only program).
  int64_t adjoint_storage_size() const { return (int64_t)grad_.size(); }
  // Doubles of parameters and outputs.
  int64_t mutable_value_size() const {
    return (int64_t)(in_.size() + out_.size());
  }
  // Bytes a copy of this executor allocates for its buffers.
  int64_t storage_bytes() const;
  const ModelProgram& model() const { return *model_; }
  const ir::StanLirProgram& program() const { return *model_->program; }
  // The unconstrained parameters, slot 0.
  double* params_data() { return in_.data(); }
  double* param_ptr(int slot) { return value_ptr(slot); }
  double* value_ptr(int slot);
  const double* value_ptr(int slot) const;
  void set_values(int slot, const double* data, size_t size);

  // log_prob through the gradient path, which keeps what reverse() needs.
  double forward();
  // The value of CmdStan's log_prob<double> instantiation.
  double forward_value_only();
  // A forward run whose result is not a scalar, chiefly write_array. The
  // overload supplies per-evaluation resources such as the generated
  // quantities' RNG stream.
  void run_forward_only();
  void run_forward_only(EvalState state);
  // forward() and a reverse sweep seeded with 1; grad_out receives d lp / d
  // params. Returns lp.
  double gradient(double* grad_out);
  // Direct function-pointer fast path for steady-state native gradient
  // evaluation. Empty when unavailable (interpreter, no-JIT/WASM builds,
  // parallel_blas, whitened model, profiling, or stateful kernel stacks).
  struct FastGrad {
    using Fn = int32_t (*)(void* ctx, const double* q, double* lp_out,
                           double* grad_out) noexcept;
    Fn fn = nullptr;
    Fn fn_neg = nullptr;
    void* ctx = nullptr;
    explicit operator bool() const noexcept { return fn != nullptr; }
  };
  const FastGrad& fast_grad() const noexcept { return fast_grad_; }
  void record_fast_grad() const noexcept {
    ++n_grad_evals_;
    reverse_ready_ = false;
    outs_pending_ = true;
  }
  double handle_fast_grad_error(int32_t rc, const double* q,
                                double* grad_out) const;
  // Consume a successful forward() with the incoming scalar adjoint.
  void reverse(double* grad_out, double seed);
  // Non-owning per-chain execution resource; copies start without one.
  void set_reduce_context(ReduceExecutionContext* context) {
    if (reduce_context_ != context) {
      reduce_context_ = context;
      fast_grad_ = FastGrad{};
    }
  }
  int64_t n_grad_evals() const { return n_grad_evals_; }
  // Whether the last run ran generated code (StanLirRunner::engine).
  bool runs_native() const;

 private:
  void bind_();
  double gradient_slow_(double* grad_out);
  void refresh_fast_grad_() const noexcept;
  double* slot_data_(int slot) const;
  const double* params_();
  void unwhiten_(double* grad);
  double whiten_log_jacobian_() const;

  std::shared_ptr<const ModelProgram> model_;
  std::unique_ptr<ir::StanLirRunner> runner_;
  std::vector<double> in_, out_, grad_;
  // A gradient leaves its outputs in the runner; out_ gets them when a slot
  // is first read.
  mutable bool outs_pending_ = false;
  // With a whitened model: q for the program, and scratch for the reverse
  // map.
  std::vector<double> q_, w_;
  // Where slot k + 1 starts in out_.
  std::vector<int64_t> at_;
  double lp_ = 0.0;
  ReduceExecutionContext* reduce_context_ = nullptr;
  mutable bool reverse_ready_ = false;
  mutable int64_t n_grad_evals_ = 0;
  int64_t n_params_ = 0;
  mutable FastGrad fast_grad_;
};

// Whether `chains` chains should take turns with one forward-only executor
// instead of each copying it. Copies run in parallel but each costs
// storage_bytes(); chains share once the copies would take 1 GiB.
// STANLI_SHARE_WRITE_ARRAY=1 or =0 overrides the choice.
bool share_across_chains(const Executor& ex, int chains);

}  // namespace stanli

#endif
