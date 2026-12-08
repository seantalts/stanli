#include <stanli/reduce_sum.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_runner.hpp>
#include <algorithm>
#include <stdexcept>

namespace stanli {
// A chain's reduction team is a ParForTeam; the context keeps its public
// name for the C, Python and R interfaces.
struct ReduceExecutionContext::Impl {
  explicit Impl(int threads) : team(threads) {}
  ir::ParForTeam team;
};

ReduceExecutionContext::ReduceExecutionContext(int threads)
    : impl_(std::make_unique<Impl>(threads)) {}
ReduceExecutionContext::~ReduceExecutionContext() = default;
int ReduceExecutionContext::threads() const { return impl_->team.threads(); }
void ReduceExecutionContext::run(size_t count, void* state,
                                 void (*work)(void*, size_t)) {
  impl_->team.run(count, state, work);
}
ir::ParForTeam& ReduceExecutionContext::team() { return impl_->team; }

namespace {
struct ReductionState : KernelState {
  struct Binding {
    double* value;
    int slot;
    int input;
    int64_t offset, len, gradient;
    const double* borrowed = nullptr;
    bool can_borrow = false;
  };
  struct Child {
    std::unique_ptr<Executor> executor;
    // A StanLIR child: its runner and flat input. Bindings then point into
    // `input`, and `gradient` holds d(partial sum)/d(input).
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

  explicit ReductionState(const ReduceSumSpec& spec, const Op& op,
                          const Slot* slots) {
    if (spec.children.empty())
      throw std::logic_error("empty retained reduction");
    std::call_once(spec.prototypes_built, [&] {
      std::vector<std::unique_ptr<Executor>> built;
      for (const auto& program : spec.children) {
        if (program.program) {
          built.push_back(nullptr);
          continue;
        }
        std::vector<Executor::Borrow> borrows;
        for (const auto& view : program.shared) {
          if (view.slot < 0 ||
              size_t(view.slot) >= program.graph.slots.size() ||
              view.block < 0 || size_t(view.block) >= spec.blocks.size())
            throw std::logic_error("invalid reduction data binding");
          const auto& block = spec.blocks[size_t(view.block)];
          const int64_t len = program.graph.slots[size_t(view.slot)].len;
          if (view.offset < 0 || size_t(view.offset) > block.size() ||
              size_t(len) > block.size() - size_t(view.offset))
            throw std::logic_error("reduction data binding exceeds block");
          borrows.push_back({view.slot, block.data() + view.offset});
        }
        built.push_back(
            std::make_unique<Executor>(program.graph, std::move(borrows)));
        for (const auto& fill : program.fills)
          built.back()->set_values(fill.first, fill.second.data(),
                                   fill.second.size());
      }
      spec.prototypes = std::move(built);
    });
    for (size_t c = 0; c < spec.children.size(); ++c) {
      const auto& program = spec.children[c];
      if (program.program) {
        children.push_back(program_child(program, op, slots));
        continue;
      }
      Child child;
      // Writing an import into a data slot (value_ptr below) detaches this
      // copy's data from the prototype's, so chains never share a write.
      child.executor = std::make_unique<Executor>(*spec.prototypes[c]);
      const auto& graph = child.executor->graph();
      if (graph.result_slot < 0 || graph.slots.at(graph.result_slot).len != 1)
        throw std::logic_error("reduction child must return a scalar");
      std::vector<char> written(graph.slots.size(), 0);
      for (const auto& cop : graph.ops) {
        if (cop.out >= 0) written[(size_t)cop.out] = 1;
        if (cop.out2 >= 0) written[(size_t)cop.out2] = 1;
      }
      int64_t parameters = 0;
      std::vector<int64_t> parameter_offset(graph.slots.size(), -1);
      for (size_t s = 0; s < graph.slots.size(); ++s)
        if (graph.slots[s].is_param) {
          parameter_offset[s] = parameters;
          parameters += graph.slots[s].len;
        }
      std::vector<bool> bound(graph.slots.size(), false);
      for (const auto& in : program.imports) {
        if (in.slot < 0 || size_t(in.slot) >= graph.slots.size() ||
            bound[in.slot] || in.input < 0 || in.input >= op.n_in ||
            in.offset < 0)
          throw std::logic_error("invalid reduction import");
        const auto len = graph.slots[in.slot].len;
        if (in.offset > slots[op.in[in.input]].len ||
            len > slots[op.in[in.input]].len - in.offset)
          throw std::logic_error("reduction import exceeds input");
        bound[in.slot] = true;
        const bool borrowable = len >= 64 && !written[(size_t)in.slot] &&
                                in.slot != graph.result_slot;
        child.bindings.push_back(
            {child.executor->value_ptr(in.slot), in.slot, in.input, in.offset,
             len, parameter_offset[in.slot], nullptr, borrowable});
      }
      for (size_t s = 0; s < graph.slots.size(); ++s)
        if (graph.slots[s].is_param && graph.slots[s].len && !bound[s])
          throw std::logic_error("unbound reduction parameter");
      child.gradient.resize(parameters);
      children.push_back(std::move(child));
    }
    partials.resize(size_t(op.n_in));
    touched.assign(size_t(op.n_in), {0, 0});
    for (int k = 0; k < op.n_in; ++k) {
      int64_t lo = slots[op.in[k]].len, hi = 0;
      for (const auto& child : children)
        for (const auto& in : child.bindings)
          if (in.gradient >= 0 && in.input == k && in.len) {
            lo = std::min(lo, in.offset);
            hi = std::max(hi, in.offset + in.len);
          }
      if (lo >= hi) continue;
      touched[size_t(k)] = {lo, hi};
      partials[size_t(k)].assign(size_t(slots[op.in[k]].len), 0.0);
    }
  }
  // The runner of a StanLIR child, its windows as bindings.
  static Child program_child(const ReduceSumSpec::Child& program, const Op& op,
                             const Slot* slots) {
    Child child;
    const ir::StanLirProgram& p = *program.program;
    if (p.n_outputs() != 1 || p.has_target)
      throw std::logic_error("reduction child must return a scalar");
    child.runner = std::make_unique<ir::StanLirRunner>(program.program);
    child.input.assign(size_t(p.n_inputs()), 0.0);
    child.gradient.assign(child.input.size(), 0.0);
    for (const auto& w : program.windows) {
      if (w.input < 0 || w.input >= op.n_in || w.offset < 0 || w.len < 0 ||
          w.at < 0 || w.offset > slots[op.in[w.input]].len ||
          w.len > slots[op.in[w.input]].len - w.offset ||
          w.at > int64_t(child.input.size()) ||
          w.len > int64_t(child.input.size()) - w.at)
        throw std::logic_error("invalid reduction window");
      child.bindings.push_back({child.input.data() + w.at, -1, w.input,
                                w.offset, w.len, w.active ? w.at : -1, nullptr,
                                false});
    }
    return child;
  }
  static void forward_job(void* state, size_t i) {
    auto& self = *static_cast<ReductionState*>(state);
    auto& child = self.children[i];
    if (child.runner) {
      for (const auto& in : child.bindings)
        std::copy_n(self.context->in[in.input].data + in.offset, in.len,
                    in.value);
      if (self.values_only) {
        child.runner->forward_values(child.input.data(), &child.value);
        return;
      }
      // As below: the chunk's unit-seed gradient while it is in cache.
      child.runner->forward(child.input.data(), &child.value);
      const double one = 1.0;
      child.runner->reverse(&one, 0.0, child.gradient.data());
      return;
    }
    for (auto& in : child.bindings) {
      if (!in.len) continue;
      const double* src = self.context->in[in.input].data + in.offset;
      if (in.can_borrow) {
        if (in.borrowed != src) {
          if (child.executor->rebind_read_only_slot(in.slot, src)) {
            in.borrowed = src;
            continue;
          }
          in.can_borrow = false;
        } else {
          continue;
        }
      }
      std::copy_n(src, in.len, in.value);
    }
    if (self.values_only) {
      child.value = child.executor->forward_value_only();
      return;
    }
    // Stan Math's reduce_sum takes each slice's gradient with unit seed
    // while it evaluates the slice, and the outer reverse scales the summed
    // partials by the result's adjoint. Do the same: the chunk's reverse
    // runs while its values are still in cache.
    child.value = child.executor->forward();
    child.executor->reverse(child.gradient.data(), 1.0);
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
  ir::ParForTeam* team() const {
    return context->eval_state && context->eval_state->reduce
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
KernelState* make_state(const Op& op, const Slot* slots) {
  if (!op.udata) throw std::logic_error("missing reduction program");
  return new ReductionState(*static_cast<const ReduceSumSpec*>(op.udata), op,
                            slots);
}
}  // namespace
void register_reduce_sum_kernel() {
  register_kernel(OP_REDUCE_SUM, {forward, backward, nullptr, make_state});
}
}  // namespace stanli
