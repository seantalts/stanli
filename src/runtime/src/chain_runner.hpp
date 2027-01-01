// Sampler-agnostic multi-chain execution shared by NUTS and WALNUTS.
// Deliberately includes no Stan Math headers so both C++17 (nuts.cpp) and
// C++20 (walnuts.cpp) translation units can include it directly.
#ifndef STANLI_CHAIN_RUNNER_HPP
#define STANLI_CHAIN_RUNNER_HPP

#include <stanli/dense_blas.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/nuts.hpp>
#include <stanli/threading.hpp>
#include "service_poll.hpp"
#include "x87_control.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace stanli {
namespace detail {

// CmdStan-style refresh selection: first transition, every `refresh`-th
// transition within the phase (accounting for `sample_offset` post-warmup),
// and the phase's final transition.
inline bool should_report_chain_progress(int64_t warmup, int64_t samples,
                                         int64_t sample_offset, int64_t i,
                                         bool is_warmup, int refresh) {
  if (refresh <= 0) return false;
  const int64_t completed = i + 1;
  const int64_t phase_total = is_warmup ? warmup : samples;
  const int64_t numbered = is_warmup ? completed : sample_offset + completed;
  return completed == 1 || completed == phase_total || numbered % refresh == 0;
}

// Shared per-chain completion & error aggregation context for streaming C API
// samplers (NUTS and WALNUTS).
struct ChainStreamStatus {
  int failed = 0;
  std::string first_error;

  void record(int chain_id, int c, int n_chains, bool interrupted,
              int* interrupted_out, const std::string& error) {
    if (interrupted_out != nullptr && interrupted) *interrupted_out = 1;
    if (!error.empty() && failed++ == 0) {
      first_error = n_chains == 1 ? error
                                  : "chain " + std::to_string(chain_id + c) +
                                        ": " + error;
    }
  }
};

// Shared C-API progress callback adapter across NUTS and WALNUTS.
template <typename ProgressFn>
inline ChainProgressObserver make_chain_progress_observer(
    ProgressFn progress_fn, void* user, int chain_id, int64_t warmup,
    int64_t sample_offset, int64_t samples, int refresh) {
  if (progress_fn == nullptr || refresh <= 0) return {};
  return [=](int chain, int64_t i, bool is_warmup, int64_t ndiv, int64_t ntd) {
    const int64_t completed =
        is_warmup ? i + 1 : warmup + sample_offset + i + 1;
    progress_fn(chain_id + chain, completed, warmup + sample_offset + samples,
                is_warmup ? 1 : 0, ndiv, ntd, user);
  };
}

// Runs `n_chains` independent chains indexed 0..n_chains-1 using up to
// `n_threads` worker threads (clamped to 1 when !thread_safe_build()).
//
// `run_one(c, one_progress, chain_poll)` runs chain `c`:
//   - On the sequential fast path (threads <= 1), `chain_poll` is `poll` and
//     `one_progress` invokes `progress` directly on the calling thread.
//   - On the parallel path (threads > 1), `chain_poll` is empty; the calling
//     thread polls `poll` every ~100 ms and sets `*stop = true`, while workers
//     enqueue selected progress events for main-thread dispatch.
template <typename ShouldReport, typename RunOne>
void run_chains_parallel(size_t n_chains, int n_threads,
                         std::atomic<bool>* stop,
                         const ChainProgressObserver& progress,
                         const ShouldReport& should_report,
                         const std::function<bool()>& poll,
                         const RunOne& run_one) {
  // Threads are honoured only where stan-math's autodiff stack is
  // thread_local. Everywhere else this clamps to sequential, because the
  // alternative is two chains silently sharing one nested var tape --
  // a wrong answer rather than a slow one.
  int threads = n_threads;
  if (threads > (int)n_chains) threads = (int)n_chains;
  if (!thread_safe_build()) threads = 1;

  if (threads <= 1) {
    std::exception_ptr progress_error;
    for (size_t c = 0; c < n_chains; ++c) {
      ProgressObserver one_progress;
      if (progress)
        one_progress = [&, c](int64_t i, bool warmup, int64_t ndiv,
                              int64_t ntd) {
          if (!should_report(i, warmup) || progress_error) return;
          try {
            progress((int)c, i, warmup, ndiv, ntd);
          } catch (...) {
            progress_error = std::current_exception();
          }
        };
      run_one(c, one_progress, poll);
    }
    if (progress_error) std::rethrow_exception(progress_error);
    return;
  }

  // A shared cursor rather than a static split: chains of the same model
  // still finish at different times (adaptation picks different
  // trajectories), so handing each thread a fixed third leaves cores idle.
  std::atomic<size_t> next{0};

  // The caller's poll runs on this thread, between progress events, so a
  // busy progress stream and a silent one both see it about every period.
  // It runs once before the pool starts as well: a stop that is already
  // pending is then seen by every chain ahead of its first transition.
  constexpr auto poll_period = std::chrono::milliseconds(100);
  ThrottledPoll poll_throttle(poll ? &poll : nullptr);
  const auto maybe_poll = [&] {
    if (!stop->load() && poll_throttle.stop_requested()) stop->store(true);
  };
  maybe_poll();

  // R's console API is main-thread-only, and a Python callback from a new
  // native thread has avoidable interpreter overhead. Workers therefore
  // enqueue only these small fields; this calling thread drains them and
  // invokes the public observer while the pool runs.
  struct ProgressEvent {
    int chain;
    int64_t i;
    bool warmup;
    int64_t n_divergent;
    int64_t n_max_treedepth;
  };
  std::mutex progress_mutex;
  std::condition_variable progress_ready;
  std::deque<ProgressEvent> progress_events;
  int live_workers = 0;
  const auto dec_live_workers = [&] {
    std::lock_guard<std::mutex> lock(progress_mutex);
    --live_workers;
  };
  MessageQueue* const parent_message_queue = current_thread_message_queue();

  std::vector<std::exception_ptr> worker_errors((size_t)threads);

  // Declared after all shared state so unwinding joins every launched worker
  // (e.g. if a later std::thread launch or a C++ poll callback throws) before
  // any captured state, worker_errors, or the caller's borrowed MessageQueue
  // is destroyed.
  struct PoolJoinGuard {
    std::vector<std::thread>& pool;
    std::atomic<bool>* stop_flag;
    bool active = true;
    ~PoolJoinGuard() {
      if (!active) return;
      stop_flag->store(true, std::memory_order_relaxed);
      for (auto& th : pool)
        if (th.joinable()) th.join();
    }
  };
  std::vector<std::thread> pool;
  pool.reserve((size_t)threads);
  PoolJoinGuard join_guard{pool, stop, true};

  const auto x87 = X87ControlWord::of_this_thread();
  for (int t = 0; t < threads; ++t) {
    {
      std::lock_guard<std::mutex> lock(progress_mutex);
      ++live_workers;
    }
    try {
      pool.emplace_back([&, x87, t] {
        // Completion is part of the condition-variable predicate, so mutate
        // it under the same mutex on EVERY exit path (normal or exception).
        // Otherwise the final notify can race between the caller's predicate
        // check and its wait and be lost.
        struct WorkerDone {
          std::mutex& mu;
          std::condition_variable& cv;
          int& live;
          ~WorkerDone() {
            {
              std::lock_guard<std::mutex> lock(mu);
              --live;
            }
            cv.notify_one();
          }
        } worker_done{progress_mutex, progress_ready, live_workers};
        try {
          x87.apply_to_this_thread();
          const ScopedThreadMessageQueue scoped_message_queue(
              parent_message_queue);
          const ParallelChainsScope parallel_chains(threads);
          for (size_t c = next++; c < n_chains; c = next++) {
            ProgressObserver one_progress;
            if (progress)
              one_progress = [&, c](int64_t i, bool warmup, int64_t ndiv,
                                    int64_t ntd) {
                if (!should_report(i, warmup)) return;
                {
                  std::lock_guard<std::mutex> lock(progress_mutex);
                  progress_events.push_back({(int)c, i, warmup, ndiv, ntd});
                }
                progress_ready.notify_one();
              };
            run_one(c, one_progress, {});
          }
        } catch (...) {
          worker_errors[(size_t)t] = std::current_exception();
          stop->store(true, std::memory_order_relaxed);
        }
      });
    } catch (...) {
      dec_live_workers();
      throw;
    }
  }

  std::exception_ptr progress_error;
  if (progress || poll) {
    for (;;) {
      maybe_poll();
      ProgressEvent event{};
      {
        std::unique_lock<std::mutex> lock(progress_mutex);
        progress_ready.wait_for(lock, poll_period, [&] {
          return !progress_events.empty() || live_workers == 0;
        });
        if (progress_events.empty()) {
          if (live_workers == 0) break;
          continue;
        }
        event = progress_events.front();
        progress_events.pop_front();
      }
      // A public C++ observer is allowed to throw. Keep draining so workers
      // cannot block behind an abandoned queue, join every thread, and only
      // then let the exception escape; destroying a joinable std::thread
      // during unwinding would terminate the process.
      if (!progress_error) {
        try {
          progress(event.chain, event.i, event.warmup, event.n_divergent,
                   event.n_max_treedepth);
        } catch (...) {
          progress_error = std::current_exception();
        }
      }
    }
  }
  for (auto& th : pool) th.join();
  join_guard.active = false;
  for (auto& ex : worker_errors)
    if (ex) std::rethrow_exception(ex);
  if (progress_error) std::rethrow_exception(progress_error);
}

}  // namespace detail
}  // namespace stanli

#endif  // STANLI_CHAIN_RUNNER_HPP
