#include <stanli/pairwise_sum.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/threading.hpp>
#include <stanli/optable.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace stanli {
struct ReduceExecutionContext::Impl {
 public:
  explicit Impl(int threads) : threads_(threads) {
    if (threads < 1)
      throw std::invalid_argument("reduce_sum thread count must be positive");
    if (threads > 1 && !thread_safe_build())
      throw std::invalid_argument(
          "reduce_sum workers require a TLS-safe native build");
    try {
#if defined(STAN_THREADS) && !defined(__EMSCRIPTEN__)
      for (int i = 1; i < threads; ++i)
        workers_.emplace_back([this] { worker(); });
#endif
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [&] { return ready_ == workers_.size(); });
      if (startup_error_) std::rethrow_exception(startup_error_);
    } catch (...) {
      stop();
      throw;
    }
  }
  ~Impl() { stop(); }
  int threads() const { return threads_; }
  void run(size_t count, void* state, void (*work)(void*, size_t)) {
    if (busy_.test_and_set())
      throw std::logic_error("reduce_sum context already in use");
    struct Release {
      std::atomic_flag& busy;
      ~Release() { busy.clear(); }
    } release{busy_};
    if (workers_.empty()) {
      for (size_t i = 0; i < count; ++i) work(state, i);
      return;
    }
    errors_.resize(count);
    jobs_ = count;
    state_ = state;
    work_ = work;
    std::fill(errors_.begin(), errors_.end(), nullptr);
    {
      std::lock_guard<std::mutex> lock(mu_);
      next_.store(0, std::memory_order_relaxed);
      remaining_ = workers_.size();
      ++generation_;
    }
    wake_.notify_all();
    consume();
    {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [&] { return remaining_ == 0; });
    }
    for (const auto& error : errors_)
      if (error) std::rethrow_exception(error);
  }

 private:
  void consume() {
    for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < jobs_;
         i = next_.fetch_add(1, std::memory_order_relaxed)) {
      try {
        work_(state_, i);
      } catch (...) {
        errors_[i] = std::current_exception();
      }
    }
  }
  void worker() {
    // No Stan vars survive a job; each thread owns its nested-tape stack.
    std::unique_ptr<stan::math::ChainableStack> tape;
    // A team cannot tell how many chains run beside it.
    const ParallelChainsScope parallel_chains(
        ParallelChainsScope::kUnknownParallelism);
    try {
      tape = std::make_unique<stan::math::ChainableStack>();
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!startup_error_) startup_error_ = std::current_exception();
      ++ready_;
      done_.notify_all();
      return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    ++ready_;
    done_.notify_all();
    size_t seen = 0;
    for (;;) {
      wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
      if (stopping_) return;
      seen = generation_;
      lock.unlock();
      consume();
      lock.lock();
      --remaining_;
      done_.notify_all();
    }
  }
  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    wake_.notify_all();
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
  }
  int threads_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  void* state_ = nullptr;
  size_t jobs_ = 0, ready_ = 0, remaining_ = 0, generation_ = 0;
  void (*work_)(void*, size_t) = nullptr;
  std::vector<std::exception_ptr> errors_;
  std::exception_ptr startup_error_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable wake_, done_;
  std::atomic<size_t> next_{0};
  bool stopping_ = false;
};

ReduceExecutionContext::ReduceExecutionContext(int threads)
    : impl_(std::make_unique<Impl>(threads)) {}
ReduceExecutionContext::~ReduceExecutionContext() = default;
int ReduceExecutionContext::threads() const { return impl_->threads(); }
void ReduceExecutionContext::run(size_t count, void* state,
                                 void (*work)(void*, size_t)) {
  impl_->run(count, state, work);
}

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
    std::vector<Binding> bindings;
    std::vector<double> gradient;
    double value = 0;
  };
  std::vector<Child> children;
  KernelCtx* context = nullptr;
  bool values_only = false, ready = false;

  explicit ReductionState(const ReduceSumSpec& spec, const Op& op,
                          const Slot* slots) {
    if (spec.children.empty())
      throw std::logic_error("empty retained reduction");
    for (const auto& program : spec.children) {
      Child child;
      std::vector<Executor::Borrow> borrows;
      for (const auto& view : program.shared) {
        if (view.slot < 0 || size_t(view.slot) >= program.graph.slots.size() ||
            view.block < 0 || size_t(view.block) >= spec.blocks.size())
          throw std::logic_error("invalid reduction data binding");
        const auto& block = spec.blocks[size_t(view.block)];
        const int64_t len = program.graph.slots[size_t(view.slot)].len;
        if (view.offset < 0 || size_t(view.offset) > block.size() ||
            size_t(len) > block.size() - size_t(view.offset))
          throw std::logic_error("reduction data binding exceeds block");
        borrows.push_back({view.slot, block.data() + view.offset});
      }
      child.executor =
          std::make_unique<Executor>(program.graph, std::move(borrows));
      for (const auto& fill : program.fills)
        child.executor->set_values(fill.first, fill.second.data(),
                                   fill.second.size());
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
  }
  static void forward_job(void* state, size_t i) {
    auto& self = *static_cast<ReductionState*>(state);
    auto& child = self.children[i];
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
    child.value = self.values_only ? child.executor->forward_value_only()
                                   : child.executor->forward();
  }
  static void backward_job(void* state, size_t i) {
    auto& self = *static_cast<ReductionState*>(state);
    auto& child = self.children[i];
    child.executor->reverse(child.gradient.data(), self.context->out_adj);
  }
  struct ReduceSlice {
    ReductionState* self;
    int input;
    int64_t offset, len;
    int64_t tile;
    std::vector<int64_t> grad_offsets;
  };
  static void reduce_grad_job(void* state, size_t t) {
    const auto& r = *static_cast<const ReduceSlice*>(state);
    const int64_t begin = (int64_t)t * r.tile;
    const int64_t end = std::min(begin + r.tile, r.len);
    double* dst = r.self->context->in_adj[r.input].data + r.offset;
    for (size_t c = 0; c < r.self->children.size(); ++c) {
      const int64_t goff = r.grad_offsets[c];
      if (goff < 0) continue;
      const double* g = r.self->children[c].gradient.data() + goff;
      for (int64_t j = begin; j < end; ++j) dst[j] += g[j];
    }
  }
  void run(void (*job)(void*, size_t)) {
    if (context->eval_state && context->eval_state->reduce)
      context->eval_state->reduce->run(children.size(), this, job);
    else
      for (size_t i = 0; i < children.size(); ++i) job(this, i);
  }
};
void forward(KernelCtx& c) {
  auto& state = *static_cast<ReductionState*>(c.state);
  state.ready = false;
  state.context = &c;
  state.values_only = values_only(c);
  state.run(ReductionState::forward_job);
  c.out.data[0] =
      pairwise_sum(0, (int64_t)state.children.size(),
                   [&](int64_t i) { return state.children[(size_t)i].value; });
  state.ready = !state.values_only;
}
void backward(KernelCtx& c) {
  auto& state = *static_cast<ReductionState*>(c.state);
  if (!state.ready)
    throw std::logic_error("reduction reverse requires forward");
  state.ready = false;
  state.context = &c;
  state.run(ReductionState::backward_job);
  auto* pool = c.eval_state && c.eval_state->reduce &&
                       c.eval_state->reduce->threads() > 1
                   ? c.eval_state->reduce
                   : nullptr;
  // Detect large shared active imports (identical input/offset/len across
  // children) and reduce them across disjoint j-tiles in parallel while
  // preserving exact child-order addition per element.
  if (pool && state.children.size() > 1 &&
      !state.children[0].bindings.empty()) {
    const auto& b0 = state.children[0].bindings;
    bool all_same_shape = true;
    for (size_t ch = 1; ch < state.children.size() && all_same_shape; ++ch)
      if (state.children[ch].bindings.size() != b0.size())
        all_same_shape = false;
    if (all_same_shape) {
      std::vector<char> handled(b0.size(), 0);
      for (size_t bi = 0; bi < b0.size(); ++bi) {
        const auto& ref = b0[bi];
        if (ref.gradient < 0 || !c.in_adj[ref.input].data || ref.len < 1024)
          continue;
        bool shared = true;
        ReductionState::ReduceSlice slice{&state,  ref.input, ref.offset,
                                          ref.len, 0,         {}};
        slice.grad_offsets.resize(state.children.size(), -1);
        for (size_t ch = 0; ch < state.children.size(); ++ch) {
          const auto& b = state.children[ch].bindings[bi];
          if (b.input != ref.input || b.offset != ref.offset ||
              b.len != ref.len) {
            shared = false;
            break;
          }
          slice.grad_offsets[ch] = b.gradient;
        }
        if (!shared) continue;
        const size_t nt = (size_t)pool->threads();
        const int64_t tile =
            std::max<int64_t>(256, (ref.len + (int64_t)nt - 1) / (int64_t)nt);
        const size_t n_tiles = (size_t)((ref.len + tile - 1) / tile);
        slice.tile = tile;
        pool->run(n_tiles, &slice, ReductionState::reduce_grad_job);
        handled[bi] = 1;
      }
      for (const auto& child : state.children)
        for (size_t bi = 0; bi < child.bindings.size(); ++bi) {
          if (handled[bi]) continue;
          const auto& in = child.bindings[bi];
          if (in.gradient >= 0 && c.in_adj[in.input].data)
            for (int64_t j = 0; j < in.len; ++j)
              c.in_adj[in.input].data[in.offset + j] +=
                  child.gradient[in.gradient + j];
        }
      return;
    }
  }
  for (const auto& child : state.children)
    for (const auto& in : child.bindings)
      if (in.gradient >= 0 && c.in_adj[in.input].data)
        for (int64_t j = 0; j < in.len; ++j)
          c.in_adj[in.input].data[in.offset + j] +=
              child.gradient[in.gradient + j];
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
