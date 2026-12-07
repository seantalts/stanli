#include <stanli/stanlir_parfor.hpp>

#include <stanli/dense_blas.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/threading.hpp>

#include <stan/math/rev/core/chainablestack.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace stanli::ir {

ParForPartition parfor_partition(int64_t n, int64_t grain, int64_t max_chunks,
                                 int64_t max_len) {
  if (n < 0 || grain < 1 || max_chunks < 1 || max_len < 1)
    throw std::invalid_argument(
        "parfor_partition: needs n >= 0 and grain, max_chunks and max_len "
        ">= 1");
  const auto ceil_div = [](int64_t a, int64_t b) {
    return a == 0 ? 0 : 1 + (a - 1) / b;
  };
  ParForPartition partition;
  partition.n = n;
  partition.chunks =
      std::max<int64_t>({1, ceil_div(n, max_len),
                         std::min(ceil_div(n, grain), max_chunks)});
  return partition;
}

double parfor_sum(const double* partial, size_t count) {
  return pairwise_sum(0, static_cast<int64_t>(count),
                      [&](int64_t i) { return partial[i]; });
}

namespace {

// One chunk under the BLAS policy that every thread of a team uses.
inline void run_chunk(void (*work)(void*, size_t), void* state, size_t i) {
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  work(state, i);
}

inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield");
#endif
}

// How long a thread polls before it sleeps. A gradient evaluation runs a
// forward and a reverse dispatch, and the sampler starts the next
// evaluation within microseconds; the window covers those gaps and little
// more, so an idle chain gives its cores back quickly.
constexpr std::chrono::microseconds kSpinWindow{200};

// Polls `ready` until it returns true or the window closes. Returns
// whether it became true.
template <typename Ready>
bool spin_until(const Ready& ready) {
  const auto deadline = std::chrono::steady_clock::now() + kSpinWindow;
  for (unsigned k = 1;; ++k) {
    if (ready()) return true;
    cpu_relax();
    if (k % 256 == 0) {
      if (std::chrono::steady_clock::now() >= deadline) return ready();
      // Give the core away now and then, in case the machine runs more
      // threads than it has cores.
      std::this_thread::yield();
    }
  }
}

}  // namespace

struct ParForTeam::Impl {
  explicit Impl(int threads) : threads_(threads) {
    if (threads < 1)
      throw std::invalid_argument("parallel team thread count must be positive");
    if (threads > 1 && !thread_safe_build())
      throw std::invalid_argument(
          "parallel team workers require a TLS-safe native build");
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
    if (busy_.test_and_set(std::memory_order_acquire))
      throw std::logic_error("parallel team already in use");
    struct Release {
      std::atomic_flag& busy;
      ~Release() { busy.clear(std::memory_order_release); }
    } release{busy_};
    // One chunk, or no workers: nothing to share.
    if (workers_.empty() || count <= 1) {
      for (size_t i = 0; i < count; ++i) run_chunk(work, state, i);
      return;
    }
    // Every worker acknowledges every run before run() returns, so these
    // fields stay put while any thread can read them.
    errors_.assign(count, nullptr);
    count_ = count;
    state_ = state;
    work_ = work;
    next_.store(0, std::memory_order_relaxed);
    remaining_.store(workers_.size(), std::memory_order_relaxed);
    bool wake = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      generation_.store(generation_.load(std::memory_order_relaxed) + 1,
                        std::memory_order_release);
      wake = sleepers_ > 0;
    }
    if (wake) wake_.notify_all();
    consume();
    const auto finished = [&] {
      return remaining_.load(std::memory_order_acquire) == 0;
    };
    if (!spin_until(finished)) {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, finished);
    }
    for (const auto& error : errors_)
      if (error) std::rethrow_exception(error);
  }

 private:
  void consume() {
    for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < count_;
         i = next_.fetch_add(1, std::memory_order_relaxed)) {
      try {
        run_chunk(work_, state_, i);
      } catch (...) {
        errors_[i] = std::current_exception();
      }
    }
  }

  void worker() {
    // No Stan vars survive a chunk; each thread owns its nested-tape stack.
    std::unique_ptr<stan::math::ChainableStack> tape;
    try {
      tape = std::make_unique<stan::math::ChainableStack>();
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!startup_error_) startup_error_ = std::current_exception();
      ++ready_;
      done_.notify_all();
      return;
    }
    size_t seen = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      seen = generation_.load(std::memory_order_relaxed);
      ++ready_;
      done_.notify_all();
    }
    const auto posted = [&] {
      return stopping_.load(std::memory_order_acquire) ||
             generation_.load(std::memory_order_acquire) != seen;
    };
    for (;;) {
      if (!spin_until(posted)) {
        std::unique_lock<std::mutex> lock(mu_);
        ++sleepers_;
        wake_.wait(lock, posted);
        --sleepers_;
      }
      if (stopping_.load(std::memory_order_acquire)) return;
      seen = generation_.load(std::memory_order_acquire);
      consume();
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        // The caller may be asleep; it checks `remaining_` under the lock.
        std::lock_guard<std::mutex> lock(mu_);
        done_.notify_all();
      }
    }
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_.store(true, std::memory_order_release);
    }
    wake_.notify_all();
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
  }

  int threads_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  // The current run; see run().
  void* state_ = nullptr;
  void (*work_)(void*, size_t) = nullptr;
  size_t count_ = 0;
  std::vector<std::exception_ptr> errors_;
  // Each on its own cache line: the claim counter is written for every
  // chunk, the generation is polled by spinning workers.
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<size_t> generation_{0};
  alignas(64) std::atomic<size_t> remaining_{0};
  alignas(64) std::atomic<bool> stopping_{false};
  std::mutex mu_;
  std::condition_variable wake_, done_;
  size_t sleepers_ = 0, ready_ = 0;
  std::exception_ptr startup_error_;
  std::vector<std::thread> workers_;
};

ParForTeam::ParForTeam(int threads) : impl_(std::make_unique<Impl>(threads)) {}
ParForTeam::~ParForTeam() = default;
int ParForTeam::threads() const { return impl_->threads(); }
void ParForTeam::run(size_t count, void* state, void (*work)(void*, size_t)) {
  impl_->run(count, state, work);
}

void parfor(ParForTeam* team, size_t count, void* state,
            void (*work)(void*, size_t)) {
  if (team != nullptr) {
    team->run(count, state, work);
    return;
  }
  for (size_t i = 0; i < count; ++i) run_chunk(work, state, i);
}

}  // namespace stanli::ir
