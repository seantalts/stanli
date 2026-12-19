#include <stanli/stanlir_model_runner.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/whiten.hpp>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {

namespace {
// The parallel_blas option's scope. A model without the option runs with
// the thread's default (no Accelerate threads), which no executor call
// changes, so it skips the thread-local writes.
class BlasScopeIf {
 public:
  explicit BlasScopeIf(bool parallel_blas) {
    if (parallel_blas) scope_.emplace(true);
  }

 private:
  std::optional<ParallelBlasScope> scope_;
};
}  // namespace

void ensure_kernels_registered();  // kernel_registry.cpp

Executor::Executor(ModelProgram p)
    : model_(std::make_shared<const ModelProgram>(std::move(p))) {
  bind_();
}

Executor::Executor(const Executor& src) : model_(src.model_) {
  bind_();
  in_ = src.in_;
}

Executor::~Executor() = default;

void Executor::bind_() {
  ensure_kernels_registered();
  const ModelProgram& p = *model_;
  if (!p.program) throw std::invalid_argument("a model without a program");
  runner_ = std::make_unique<ir::StanLirRunner>(p.program);
  n_params_ = p.slot_lens.empty() ? 0 : p.slot_lens[0];
  if (p.program->n_inputs() != n_params_)
    throw std::invalid_argument(
        "a whole-model program reads other inputs than the parameters");
  in_.assign((size_t)n_params_, 0.0);
  // A forward-only program (write_array) has no gradient to hold.
  grad_.assign(p.forward_only ? 0 : (size_t)n_params_, 0.0);
  at_.clear();
  int64_t at = 0;
  for (size_t k = 1; k < p.slot_lens.size(); ++k) {
    at_.push_back(at);
    at += p.slot_lens[k];
  }
  if (at != p.program->n_outputs())
    throw std::invalid_argument(
        "a whole-model program's outputs do not match its slots: " +
        std::to_string(p.program->n_outputs()) + " values, slots hold " +
        std::to_string(at));
  out_.assign((size_t)at, 0.0);
  if (p.whiten) {
    q_.assign((size_t)n_params_, 0.0);
    w_.assign((size_t)(n_params_ + p.whiten->k), 0.0);
  }
}

// The program's parameters: z itself, or q of a whitened model.
const double* Executor::params_() {
  const WhitenSpec* s = model_->whiten.get();
  if (!s) return in_.data();
  s->to_q(in_.data(), q_.data());
  return q_.data();
}

// d/dz from d/dq, in place: the reverse of the map in params_.
void Executor::unwhiten_(double* grad) {
  const WhitenSpec* s = model_->whiten.get();
  if (!s) return;
  double* w = w_.data();
  for (int64_t i = 0; i < s->n; ++i) w[i] = grad[s->perm[(size_t)i]];
  s->solve_lower(w);
  if (s->has_c()) s->solve_c(w, w + s->n);
  std::copy_n(w, s->n, grad);
}

// The whitening's constant log|det dq/dz|, which every log density value of
// a whitened model includes (WhitenSpec::log_det_jac).
double Executor::whiten_log_jacobian_() const {
  const WhitenSpec* s = model_->whiten.get();
  return s ? s->log_det_jac : 0.0;
}

double* Executor::slot_data_(int slot) const {
  auto* self = const_cast<Executor*>(this);
  if (slot == 0) return self->in_.data();
  if (slot < 1 || (size_t)slot > at_.size())
    throw std::out_of_range("no such slot of a whole-model program");
  if (outs_pending_) {
    runner_->read_outputs(self->out_.data());
    outs_pending_ = false;
  }
  return self->out_.data() + at_[(size_t)slot - 1];
}

const double* Executor::value_ptr(int slot) const { return slot_data_(slot); }
double* Executor::value_ptr(int slot) { return slot_data_(slot); }

void Executor::set_values(int slot, const double* data, size_t size) {
  const std::vector<int64_t>& lens = model_->slot_lens;
  if (slot < 0 || static_cast<size_t>(slot) >= lens.size() ||
      size > static_cast<uint64_t>(lens[(size_t)slot]))
    throw std::out_of_range("executor fill exceeds slot");
  if (size) std::copy_n(data, size, slot_data_(slot));
}

int64_t Executor::storage_bytes() const {
  return (int64_t)(sizeof(double) * (in_.size() + out_.size() + grad_.size() +
                                     q_.size() + w_.size()));
}

bool share_across_chains(const Executor& ex, int chains) {
  if (const char* forced = debug_env("STANLI_SHARE_WRITE_ARRAY"))
    return chains > 1 && forced[0] == '1';
  constexpr int64_t kCopyBudget = int64_t{1} << 30;
  return chains > 1 && ex.model().forward_only &&
         (chains - 1) * ex.storage_bytes() >= kCopyBudget;
}

void Executor::run_forward_only() {
  run_forward_only(EvalState{nullptr, reduce_context_});
}

void Executor::run_forward_only(EvalState state) {
  reverse_ready_ = false;
  if (state.reduce != reduce_context_) fast_grad_ = FastGrad{};
  const BlasScopeIf parallel_blas(model_->parallel_blas);
  runner_->set_reduce_context(state.reduce);
  outs_pending_ = false;
  if (model_->program->wa_fn != ir::kNone)
    runner_->write_array(params_(), out_.data(), state.wa_rng);
  else
    lp_ = runner_->forward_values(params_(), out_.data());
}

double Executor::forward_value_only() {
  EvalState state{nullptr, reduce_context_};
  state.values_only = true;
  run_forward_only(state);
  lp_ += whiten_log_jacobian_();
  return lp_;
}

double Executor::forward() {
  if (model_->forward_only)
    throw std::logic_error("a forward-only program has no log density");
  reverse_ready_ = false;
  const BlasScopeIf parallel_blas(model_->parallel_blas);
  runner_->set_reduce_context(reduce_context_);
  outs_pending_ = false;
  lp_ = runner_->forward(params_(), out_.data()) + whiten_log_jacobian_();
  reverse_ready_ = true;
  return lp_;
}

bool Executor::runs_native() const {
  return runner_->engine() == ir::Engine::Native;
}

void Executor::refresh_fast_grad_() const noexcept {
  if (model_->forward_only || model_->parallel_blas || model_->whiten) {
    fast_grad_ = FastGrad{};
    return;
  }
  const ir::FastGradFn fg = runner_->fast_grad();
  fast_grad_ = FastGrad{fg.fn, fg.fn_neg, fg.ctx};
}

double Executor::handle_fast_grad_error(int32_t rc, const double* q,
                                        double* grad_out) const {
  if (rc == 1) {
    reverse_ready_ = false;
    outs_pending_ = false;
    ++n_grad_evals_;
    runner_->rethrow_failure();
  }
  auto* self = const_cast<Executor*>(this);
  self->fast_grad_ = FastGrad{};
  if (q != self->in_.data() && n_params_ > 0) {
    std::copy_n(q, static_cast<size_t>(n_params_), self->in_.data());
  }
  return self->gradient_slow_(grad_out);
}

double Executor::gradient(double* grad_out) {
  if (fast_grad_) [[likely]] {
    double* grad = grad_out ? grad_out : grad_.data();
    double lp = 0.0;
    const int32_t rc = fast_grad_.fn(fast_grad_.ctx, in_.data(), &lp, grad);
    if (rc == 0) [[likely]] {
      ++n_grad_evals_;
      reverse_ready_ = false;
      outs_pending_ = true;
      return lp;
    }
    return handle_fast_grad_error(rc, in_.data(), grad);
  }
  return gradient_slow_(grad_out);
}

double Executor::gradient_slow_(double* grad_out) {
  if (model_->forward_only)
    throw std::logic_error("a forward-only program has no gradient");
  ++n_grad_evals_;
  // forward() and reverse(grad_out, 1) in one call: a failed forward
  // leaves the reverse gate closed, and the sweep consumes it.
  reverse_ready_ = false;
  const BlasScopeIf parallel_blas(model_->parallel_blas);
  double* grad = grad_out ? grad_out : grad_.data();
  // The outputs stay in the runner until a slot is read; a failed gradient
  // leaves out_ as it was.
  outs_pending_ = false;
  const double lp =
      runner_->gradient(reduce_context_, params_(), nullptr, grad);
  outs_pending_ = true;
  unwhiten_(grad);
  refresh_fast_grad_();
  return lp + whiten_log_jacobian_();
}

void Executor::reverse(double* grad_out, double seed) {
  if (model_->forward_only)
    throw std::logic_error("a forward-only program has no gradient");
  if (!reverse_ready_)
    throw std::logic_error("reverse requires a fresh forward");
  reverse_ready_ = false;
  const BlasScopeIf parallel_blas(model_->parallel_blas);
  double* grad = grad_out ? grad_out : grad_.data();
  runner_->reverse(nullptr, seed, grad);
  unwhiten_(grad);
}

}  // namespace stanli
