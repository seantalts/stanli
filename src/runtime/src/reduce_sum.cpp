#include <stanli/reduce_sum.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_runner.hpp>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace stanli {
namespace {
std::atomic<uint64_t> g_next_context_id{1};
}  // namespace

// A chain's reduction team is a ParForTeam; the context keeps its public
// name for the C, Python and R interfaces.
struct ReduceExecutionContext::Impl {
  Impl(int n, bool lazy)
      : threads(n),
        parfor_only(lazy),
        id(g_next_context_id.fetch_add(1, std::memory_order_relaxed)) {
    if (n < 1)
      throw std::invalid_argument(
          "parallel team thread count must be positive");
    if (!lazy) team = std::make_unique<ir::ParForTeam>(n);
  }
  int threads;
  bool parfor_only;
  uint64_t id;
  std::unique_ptr<ir::ParForTeam> team;
};

ReduceExecutionContext::ReduceExecutionContext(int threads)
    : impl_(std::make_unique<Impl>(threads, false)) {}
ReduceExecutionContext::ReduceExecutionContext(int threads, ParForOnly)
    : impl_(std::make_unique<Impl>(threads, true)) {}
ReduceExecutionContext::~ReduceExecutionContext() = default;
int ReduceExecutionContext::threads() const { return impl_->threads; }
bool ReduceExecutionContext::parfor_only() const { return impl_->parfor_only; }
uint64_t ReduceExecutionContext::id() const { return impl_->id; }
bool ReduceExecutionContext::team_started() const {
  return impl_->team != nullptr;
}
void ReduceExecutionContext::run(size_t count, void* state,
                                 void (*work)(void*, size_t)) {
  if (impl_->parfor_only) {
    ir::parfor(nullptr, count, state, work);
    return;
  }
  team().run(count, state, work);
}
ir::ParForTeam& ReduceExecutionContext::team() {
  if (!impl_->team)
    impl_->team = std::make_unique<ir::ParForTeam>(impl_->threads);
  return *impl_->team;
}

ir::ParForTeam* chunk_team(const KernelCtx& ctx) {
  ReduceExecutionContext* const context =
      ctx.eval_state != nullptr ? ctx.eval_state->reduce : nullptr;
  return context != nullptr && !context->parfor_only() ? &context->team()
                                                       : nullptr;
}

namespace {
struct ReductionState : KernelState {
  // A child: its runner, flat input and windows. `gradient` holds
  // d(partial sum)/d(input).
  struct Child {
    std::unique_ptr<ir::StanLirRunner> runner;
    std::vector<double> input;
    std::vector<ChildWindow> windows;
    std::vector<ReduceSumSpec::DynWindow> dyn_windows;
    std::vector<std::vector<double>> dyn_inputs;
    std::vector<double> gradient;
    std::vector<std::vector<double>> dyn_grads;
    double value = 0;
  };
  std::vector<Child> children;
  std::vector<double> values;
  ChunkPartials partials;
  KernelCtx* context = nullptr;
  bool values_only = false, ready = false;

  explicit ReductionState(const ReduceSumSpec& spec, const KernelShape& shape) {
    if (spec.children.empty())
      throw std::logic_error("empty retained reduction");
    for (size_t c = 0; c < spec.children.size(); ++c) {
      const auto& program = spec.children[c];
      if (!program.program)
        throw std::logic_error("reduction child has no StanLIR program");
      children.push_back(program_child(program, shape));
    }
    partials.reset(shape.n_in);
    for (const auto& child : children)
      for (const auto& w : child.windows)
        if (w.active && w.len) partials.touch(w.input, w.offset, w.len);
    partials.allocate(shape.in_len);
  }
  // A child's runner, and its windows checked against the operands.
  static Child program_child(const ReduceSumSpec::Child& program,
                             const KernelShape& shape) {
    Child child;
    const ir::StanLirProgram& p = *program.program;
    if (p.n_outputs() != 1 || p.has_target)
      throw std::logic_error("reduction child must return a scalar");
    child.runner = std::make_unique<ir::StanLirRunner>(program.program);
    child.input.assign(size_t(p.n_inputs()), 0.0);
    child.gradient.assign(child.input.size(), 0.0);
    for (const auto& w : program.windows) {
      if (w.rows || !w.fits(w.slice(0, 0), shape.n_in, shape.in_len,
                            int64_t(child.input.size()), 0))
        throw std::logic_error("invalid reduction window");
      child.windows.push_back(w);
    }
    child.dyn_windows = program.dyn_windows;
    child.dyn_inputs.resize(program.dyn_windows.size());
    child.dyn_grads.resize(program.dyn_windows.size());
    return child;
  }
  static void forward_job(void* state, size_t i) {
    auto& self = *static_cast<ReductionState*>(state);
    auto& child = self.children[i];
    for (const auto& w : child.windows)
      std::copy_n(self.context->in[w.input].data + w.offset, w.len,
                  child.input.data() + w.at);
    for (size_t d = 0; d < child.dyn_windows.size(); ++d) {
      const auto& dw = child.dyn_windows[d];
      if (dw.input < 0 || dw.input >= self.context->n_in)
        throw std::logic_error("invalid dynamic reduction window input");
      const auto& src = self.context->in[dw.input];
      if (dw.offset < 0 || dw.len < 0 || dw.offset > src.len ||
          dw.len > src.len - dw.offset)
        throw std::out_of_range("dynamic reduction window out of bounds");
      child.dyn_inputs[d].resize(static_cast<size_t>(dw.len));
      if (dw.dyn_slot < 0 ||
          static_cast<size_t>(dw.dyn_slot) > child.input.size() ||
          static_cast<size_t>(dw.len) >
              child.input.size() - static_cast<size_t>(dw.dyn_slot))
        throw std::out_of_range("dynamic reduction window slot out of bounds");
      if (dw.len > 0) {
        std::copy_n(src.data + dw.offset, dw.len, child.dyn_inputs[d].data());
        std::copy_n(child.dyn_inputs[d].data(), dw.len,
                    child.input.data() + dw.dyn_slot);
      }
      child.dyn_grads[d].assign(static_cast<size_t>(dw.len), 0.0);
    }
    if (self.values_only) {
      child.runner->forward_values(child.input.data(), &child.value);
      return;
    }
    // Stan Math's reduce_sum takes each slice's gradient with unit seed
    // while it evaluates the slice, and the outer reverse scales the summed
    // partials by the result's adjoint. Do the same: the chunk's reverse
    // runs while its values are still in cache.
    child.runner->forward(child.input.data(), &child.value);
    const double one = 1.0;
    child.runner->reverse(&one, 0.0, child.gradient.data());
    for (size_t d = 0; d < child.dyn_windows.size(); ++d) {
      const auto& dw = child.dyn_windows[d];
      if (!dw.active || dw.len <= 0) continue;
      if (static_cast<size_t>(dw.dyn_slot) > child.gradient.size() ||
          static_cast<size_t>(dw.len) >
              child.gradient.size() - static_cast<size_t>(dw.dyn_slot))
        throw std::out_of_range(
            "dynamic reduction gradient slot out of bounds");
      std::copy_n(child.gradient.data() + dw.dyn_slot, dw.len,
                  child.dyn_grads[d].data());
    }
  }
  // Adds the children's gradients for elements [begin, end) of operand k,
  // in chunk order.
  static void add_gradients(void* state, size_t k, int64_t begin, int64_t end,
                            double* sum) {
    const auto& self = *static_cast<const ReductionState*>(state);
    for (const auto& child : self.children)
      for (const auto& w : child.windows) {
        if (!w.active || size_t(w.input) != k) continue;
        const int64_t lo = std::max(begin, w.offset);
        const int64_t hi = std::min(end, w.offset + w.len);
        const double* g = child.gradient.data() + w.at;
        for (int64_t j = lo; j < hi; ++j) sum[j] += g[j - w.offset];
      }
  }
  // The children run as a fixed-partition ParFor: on the chain's team when
  // it has one, else on this thread in chunk order. Either way each child
  // keeps its own value and gradient, and the lowest failing chunk's
  // exception reaches the caller.
  void run(void (*job)(void*, size_t)) {
    ir::parfor(chunk_team(*context), children.size(), this, job);
  }
  // Every element's partial is the sum of the children's gradients in chunk
  // order, whichever threads add it.
  void merge_partials() {
    ir::ParForTeam* team = chunk_team(*context);
    partials.merge(team, team != nullptr ? team->threads() : 1, this,
                   add_gradients);
  }
};
void forward(KernelCtx& c) {
  auto& state = *static_cast<ReductionState*>(c.state);
  state.ready = false;
  state.context = &c;
  state.values_only = values_only(c);
  state.run(ReductionState::forward_job);
  // Children write their partial sums in chunk order; add them in one fixed
  // pairwise order, whichever threads ran them.
  state.values.resize(state.children.size());
  for (size_t i = 0; i < state.children.size(); ++i)
    state.values[i] = state.children[i].value;
  c.out.data[0] = ir::parfor_sum(state.values.data(), state.values.size());
  if (state.values_only) return;
  state.merge_partials();
  state.ready = true;
}
void backward(KernelCtx& c) {
  auto& state = *static_cast<ReductionState*>(c.state);
  if (!state.ready)
    throw std::logic_error("reduction reverse requires forward");
  state.ready = false;
  state.partials.apply(c, c.out_adj);
  // Accumulate per-child dynamic adjoints in deterministic chunk order.
  for (const auto& child : state.children) {
    for (size_t d = 0; d < child.dyn_windows.size(); ++d) {
      const auto& dw = child.dyn_windows[d];
      if (!dw.active || dw.len <= 0 || dw.input < 0 || dw.input >= c.n_in)
        continue;
      double* dst = c.in_adj[dw.input].data;
      if (!dst) continue;
      if (dw.offset < 0 || dw.offset > c.in_adj[dw.input].len ||
          dw.len > c.in_adj[dw.input].len - dw.offset)
        throw std::out_of_range("dynamic reduction adjoint out of bounds");
      const double* g = child.dyn_grads[d].data();
      for (int64_t j = 0; j < dw.len; ++j)
        dst[dw.offset + j] += c.out_adj * g[j];
    }
  }
}
KernelState* make_state(const KernelShape& shape) {
  if (!shape.udata) throw std::logic_error("missing reduction program");
  return new ReductionState(*static_cast<const ReduceSumSpec*>(shape.udata),
                            shape);
}
}  // namespace
void register_reduce_sum_kernel() {
  register_kernel(OP_REDUCE_SUM, {forward, backward, nullptr, make_state});
}
}  // namespace stanli
