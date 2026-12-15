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

namespace {
struct ReductionState : KernelState {
  // Operand `input`'s values [offset, offset + len) go to `value`; the
  // child's gradient for them starts at `gradient` (-1: inactive).
  struct Binding {
    double* value;
    int input;
    int64_t offset, len, gradient;
  };
  // A child: its runner and flat input. Bindings point into `input`, and
  // `gradient` holds d(partial sum)/d(input).
  struct Child {
    std::unique_ptr<ir::StanLirRunner> runner;
    std::vector<double> input;
    std::vector<Binding> bindings;
    std::vector<double> gradient;
    double value = 0;
  };
  std::vector<Child> children;
  std::vector<double> values;
  // Per operand: the summed unit-seed gradients of the children, and the
  // range [first, second) of elements that some child differentiates.
  std::vector<std::vector<double>> partials;
  std::vector<std::pair<int64_t, int64_t>> touched;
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
    partials.resize(size_t(shape.n_in));
    touched.assign(size_t(shape.n_in), {0, 0});
    for (int k = 0; k < shape.n_in; ++k) {
      int64_t lo = shape.in_len[k], hi = 0;
      for (const auto& child : children)
        for (const auto& in : child.bindings)
          if (in.gradient >= 0 && in.input == k && in.len) {
            lo = std::min(lo, in.offset);
            hi = std::max(hi, in.offset + in.len);
          }
      if (lo >= hi) continue;
      touched[size_t(k)] = {lo, hi};
      partials[size_t(k)].assign(size_t(shape.in_len[k]), 0.0);
    }
  }
  // A child's runner, its windows as bindings.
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
      if (w.input < 0 || w.input >= shape.n_in || w.offset < 0 || w.len < 0 ||
          w.at < 0 || w.offset > shape.in_len[w.input] ||
          w.len > shape.in_len[w.input] - w.offset ||
          w.at > int64_t(child.input.size()) ||
          w.len > int64_t(child.input.size()) - w.at)
        throw std::logic_error("invalid reduction window");
      child.bindings.push_back({child.input.data() + w.at, w.input, w.offset,
                                w.len, w.active ? w.at : -1});
    }
    return child;
  }
  static void forward_job(void* state, size_t i) {
    auto& self = *static_cast<ReductionState*>(state);
    auto& child = self.children[i];
    for (const auto& in : child.bindings)
      std::copy_n(self.context->in[in.input].data + in.offset, in.len,
                  in.value);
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
  }
  // Adds the children's gradients for elements [begin, end) of one
  // input's partials, in chunk order.
  struct Merge {
    ReductionState* self;
    size_t input;
    int64_t tile;
  };
  void merge(size_t k, int64_t begin, int64_t end) {
    double* dst = partials[k].data();
    std::fill(dst + begin, dst + end, 0.0);
    for (const auto& child : children)
      for (const auto& in : child.bindings) {
        if (in.gradient < 0 || size_t(in.input) != k) continue;
        const int64_t lo = std::max(begin, in.offset);
        const int64_t hi = std::min(end, in.offset + in.len);
        const double* g = child.gradient.data() + in.gradient - in.offset;
        for (int64_t j = lo; j < hi; ++j) dst[j] += g[j];
      }
  }
  static void merge_job(void* state, size_t t) {
    const auto& m = *static_cast<const Merge*>(state);
    const auto& range = m.self->touched[m.input];
    const int64_t begin = range.first + int64_t(t) * m.tile;
    m.self->merge(m.input, begin, std::min(begin + m.tile, range.second));
  }
  // A ParForOnly context (spare cores on auto) lends its team to outlined
  // loops alone: the chunks then run in order on this thread.
  ir::ParForTeam* team() const {
    return context->eval_state && context->eval_state->reduce &&
                   !context->eval_state->reduce->parfor_only()
               ? &context->eval_state->reduce->team()
               : nullptr;
  }
  // The children run as a fixed-partition ParFor: on the chain's team when
  // it has one, else on this thread in chunk order. Either way each child
  // keeps its own value and gradient, and the lowest failing chunk's
  // exception reaches the caller.
  void run(void (*job)(void*, size_t)) {
    ir::parfor(team(), children.size(), this, job);
  }
  // Every element's partial is the sum of the children's gradients in chunk
  // order. Long inputs split into element tiles, which the team adds in
  // parallel; the tiles change who adds an element, never the order.
  void merge_partials() {
    ir::ParForTeam* workers = team();
    for (size_t k = 0; k < partials.size(); ++k) {
      const auto [begin, end] = touched[k];
      if (begin >= end) continue;
      constexpr int64_t kTile = 2048;
      if (workers == nullptr || workers->threads() < 2 ||
          end - begin < 2 * kTile) {
        merge(k, begin, end);
        continue;
      }
      Merge m{this, k, kTile};
      ir::parfor(workers, size_t((end - begin + kTile - 1) / kTile), &m,
                 merge_job);
    }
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
  const double seed = c.out_adj;
  for (size_t k = 0; k < state.partials.size(); ++k) {
    double* adj = c.in_adj[k].data;
    if (adj == nullptr) continue;
    const auto [begin, end] = state.touched[k];
    const double* partial = state.partials[k].data();
    for (int64_t j = begin; j < end; ++j) adj[j] += seed * partial[j];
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
