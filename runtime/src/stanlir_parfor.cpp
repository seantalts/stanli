#include <stanli/stanlir_parfor.hpp>
#include <stanli/message_sink.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/threading.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <limits>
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
  partition.rows = n;
  partition.chunks = std::max<int64_t>(
      {1, ceil_div(n, max_len), std::min(ceil_div(n, grain), max_chunks)});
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
    if (k % 1024 == 0) {
      if (std::chrono::steady_clock::now() >= deadline) return ready();
      // Give the core away occasionally, in case the machine runs more
      // threads than it has cores.
      if (k % 16384 == 0) std::this_thread::yield();
    }
  }
}

}  // namespace

// The claim word (claim_, a ParForClaim) and who may change it.
//
// States, for the generation g of the last run that the caller posted:
//   Closed(g)   left == 0: no chunk of run g can be claimed. The team
//               starts in Closed(0).
//   Open(g, r)  0 < r: chunks 0 .. r - 1 of run g are not claimed yet.
// Transitions, the only writes to the word:
//   post   Closed(g) -> Open(g + 1, count), parfor_post. The caller only,
//          after every chunk of run g has finished and after it has written
//          the fields of the new run; a release store publishes them.
//   claim  Open(g, r) -> Open(g, r - 1), or Closed(g) when r == 1, giving
//          chunk r - 1 to the thread, parfor_claim. Any thread that runs
//          chunks of run g: a compare-and-swap from the word it loaded.
// Invariants:
//   - A chunk is claimed at most once: within a generation `left` only
//     falls, and a post starts a new generation. A thread that loaded
//     Open(g, r) and stalls can claim again only if the word comes back to
//     the same value, 2^32 runs later.
//   - Every chunk runs: run() returns when the finished count reaches
//     count, and a thread adds to that count only for a chunk it claimed.
//   - No thread touches a run after run() returns: a thread reads the
//     run's fields (state_, work_, errors_) and adds to finished_ only
//     between claiming a chunk and finishing it, and run() waits for every
//     claimed chunk. When run() writes the next run's fields the word is
//     Closed, so no thread can claim until the post publishes them.
// Liveness: the caller claims chunks too, so it waits only for chunks that
// a worker claimed and is running; a worker that sleeps, wakes late, or
// that the run leaves out never holds it up. helpers_ only tells a worker
// whether to take part in a run and which ones to wake; a stale value
// makes a worker join a run that did not ask for it, or sit one out, and
// has no part in the invariants. test_row_kernel walks every interleaving
// of these steps for one caller and two workers over two runs.
namespace {
// Process-wide cap on extra helper threads allowed under CRAN's
// _R_CHECK_LIMIT_CORES_ budget (at most 1 extra worker alongside a caller).
std::atomic<int> g_cran_parfor_workers{0};

struct CranWorkerSlot {
  int held = 0;
  CranWorkerSlot(bool active, int want) noexcept {
    if (!active || want <= 0) return;
    int cur = g_cran_parfor_workers.load(std::memory_order_relaxed);
    while (cur < 1) {
      if (g_cran_parfor_workers.compare_exchange_weak(
              cur, cur + 1, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        held = 1;
        return;
      }
    }
  }
  ~CranWorkerSlot() {
    if (held > 0)
      g_cran_parfor_workers.fetch_sub(held, std::memory_order_acq_rel);
  }
};
}  // namespace

struct ParForTeam::Impl {
  explicit Impl(int threads)
      : threads_(cran_limit_cores() && threads > 2 ? 2 : threads) {
    if (threads < 1)
      throw std::invalid_argument(
          "parallel team thread count must be positive");
    threads = threads_;
    if (threads > 1 && !thread_safe_build())
      throw std::invalid_argument(
          "parallel team workers require a TLS-safe native build");
    try {
#if defined(STAN_THREADS) && !defined(__EMSCRIPTEN__)
      for (int i = 0; i < threads; ++i) {
        wake_.push_back(std::make_unique<std::condition_variable>());
        sleeping_.push_back(0);
      }
      for (int i = 1; i < threads; ++i)
        workers_.emplace_back([this, i] { worker(i); });
#endif
      std::unique_lock<std::mutex> lock(mu_);
      done_cv_.wait(lock, [&] { return ready_ == workers_.size(); });
      if (startup_error_) std::rethrow_exception(startup_error_);
    } catch (...) {
      stop();
      throw;
    }
  }
  ~Impl() { stop(); }
  int threads() const { return threads_; }

  void run(size_t count, void* state, void (*work)(void*, size_t),
           int max_threads) {
    if (busy_.test_and_set(std::memory_order_acquire))
      throw std::logic_error("parallel team already in use");
    struct Release {
      std::atomic_flag& busy;
      ~Release() { busy.clear(std::memory_order_release); }
    } release{busy_};
    const bool limit_cores = cran_limit_cores();
    int wanted =
        std::min<int>((int)workers_.size(), std::max(max_threads, 1) - 1);
    const CranWorkerSlot cran_slot(limit_cores, wanted);
    if (limit_cores) wanted = cran_slot.held;
    const int helpers = throttle_.helpers(wanted);
    // One chunk, or no helpers: nothing to share.
    if (helpers <= 0 || count <= 1) {
      for (size_t i = 0; i < count; ++i) run_chunk(work, state, i);
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    if (count > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("parallel run has too many chunks");
    // Closed: the fields are the caller's until the post.
    const ParForClaim closed =
        ParForClaim::unpack(claim_.load(std::memory_order_relaxed));
    if (closed.left != 0)
      throw std::logic_error("parallel team posted while a run is open");
    errors_.assign(count, nullptr);
    state_ = state;
    work_ = work;
    message_queue_ = current_thread_message_queue();
    helpers_.store(helpers, std::memory_order_relaxed);
    finished_.store(0, std::memory_order_relaxed);
    const ParForClaim open = parfor_post(closed, (uint32_t)count);
    {
      // Wake only the sleeping workers that this run takes.
      std::lock_guard<std::mutex> lock(mu_);
      claim_.store(open.pack(), std::memory_order_release);
      for (int w = 1; w <= helpers; ++w)
        if (sleeping_[(size_t)w]) wake_[(size_t)w]->notify_one();
    }
    const size_t own = consume(open.gen);
    // Every chunk is claimed; wait for those that others are running.
    const auto claimed_all = std::chrono::steady_clock::now();
    const auto finished = [&] {
      return finished_.load(std::memory_order_acquire) == count;
    };
    unsigned spins = 0;
    while (!finished()) {
      cpu_relax();
      if ((++spins & 255u) == 0 && !finished()) std::this_thread::yield();
    }
    const auto end = std::chrono::steady_clock::now();
    // The helpers did not help when the caller ran every chunk itself, or
    // when it spent most of the run waiting for a chunk that a worker had
    // taken (a worker that the system had descheduled).
    throttle_.record(helpers, wanted,
                     own == count || (end - claimed_all) * 2 > (end - start));
    for (const auto& error : errors_)
      if (error) std::rethrow_exception(error);
  }

 private:
  // Claims and runs chunks of run `gen` until none is left. Returns at once
  // when another run has been posted since.
  // Returns the number of chunks this thread ran.
  size_t consume(uint32_t gen) {
    size_t ran = 0;
    uint64_t c = claim_.load(std::memory_order_acquire);
    for (;;) {
      ParForClaim next;
      uint32_t chunk;
      if (!parfor_claim(ParForClaim::unpack(c), gen, &next, &chunk)) return ran;
      if (!claim_.compare_exchange_weak(c, next.pack(),
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire))
        continue;
      // The chunk is ours, so the run cannot finish before it does: its
      // fields stay put.
      try {
        const ScopedThreadMessageQueue scoped_message_queue(message_queue_);
        run_chunk(work_, state_, chunk);
      } catch (...) {
        errors_[chunk] = std::current_exception();
      }
      finished_.fetch_add(1, std::memory_order_acq_rel);
      ++ran;
      c = claim_.load(std::memory_order_acquire);
    }
  }

  void worker(int id) {
    uint32_t seen = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      ++ready_;
      done_cv_.notify_all();
    }
    const auto generation = [&] {
      return ParForClaim::unpack(claim_.load(std::memory_order_acquire)).gen;
    };
    const auto posted = [&] {
      return stopping_.load(std::memory_order_acquire) || generation() != seen;
    };
    // A worker that the last run left out sleeps at once rather than
    // spinning on cores that the run did not give it.
    bool left_out = false;
    for (;;) {
      if (left_out || !spin_until(posted)) {
        std::unique_lock<std::mutex> lock(mu_);
        sleeping_[(size_t)id] = 1;
        // Woken by a run that takes this worker, or by stop().
        wake_[(size_t)id]->wait(lock, [&] {
          return stopping_.load(std::memory_order_acquire) ||
                 (generation() != seen &&
                  id <= helpers_.load(std::memory_order_relaxed));
        });
        sleeping_[(size_t)id] = 0;
      }
      if (stopping_.load(std::memory_order_acquire)) return;
      seen = generation();
      left_out = id > helpers_.load(std::memory_order_relaxed);
      if (!left_out) consume(seen);
    }
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_.store(true, std::memory_order_release);
    }
    for (auto& cv : wake_) cv->notify_all();
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
  }

  int threads_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  // The current run; see run().
  void* state_ = nullptr;
  void (*work_)(void*, size_t) = nullptr;
  MessageQueue* message_queue_ = nullptr;
  // How many workers a run may take, adapted to how runs went: two runs in
  // a row in which the workers did not help (the machine is busy with
  // other work) take one fewer, and after kProbe runs that went well, or
  // kProbe runs without workers, the next run tries one more. Only the
  // caller's thread touches it. It changes which thread runs a chunk, never
  // the chunks, so the results stay the same.
  struct Throttle {
    static constexpr int kProbe = 64;
    int cap = 1 << 20;
    int bad = 0, good = 0, idle = 0;
    int helpers(int wanted) {
      if (cap <= 0 && ++idle >= kProbe) {
        idle = 0;
        cap = 1;
      }
      return std::min(wanted, cap);
    }
    void record(int used, int wanted, bool unhelpful) {
      if (unhelpful) {
        good = 0;
        if (++bad >= 2) {
          bad = 0;
          cap = used - 1;
        }
        return;
      }
      bad = 0;
      if (used < wanted && used >= cap && ++good >= kProbe) {
        good = 0;
        cap = used + 1;
      }
    }
  } throttle_;
  std::vector<std::exception_ptr> errors_;
  // Each on its own cache line: the claim word is written for every chunk,
  // the finished count once per chunk.
  alignas(64) std::atomic<uint64_t> claim_{0};
  alignas(64) std::atomic<size_t> finished_{0};
  alignas(64) std::atomic<int> helpers_{0};
  alignas(64) std::atomic<bool> stopping_{false};
  std::mutex mu_;
  // One wake-up per worker, so that a run wakes only the workers it takes;
  // sleeping_[w] (under mu_) says that worker w waits on wake_[w].
  std::vector<std::unique_ptr<std::condition_variable>> wake_;
  std::vector<char> sleeping_;
  std::condition_variable done_cv_;
  size_t ready_ = 0;
  std::exception_ptr startup_error_;
  std::vector<std::thread> workers_;
};

ParForTeam::ParForTeam(int threads) : impl_(std::make_unique<Impl>(threads)) {}
ParForTeam::~ParForTeam() = default;
int ParForTeam::threads() const { return impl_->threads(); }
void ParForTeam::run(size_t count, void* state, void (*work)(void*, size_t),
                     int max_threads) {
  impl_->run(count, state, work, max_threads);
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

// The shared pieces of chunked runs (parallel_chunk.hpp).
namespace stanli {

int64_t ChunkCost::chunks(double work_ns, int64_t cap) const {
  if (!splits(work_ns)) return 1;
  const double most = (double)std::min(kParallelMaxChunks, cap);
  return (int64_t)std::max(0.0, std::min(std::floor(work_ns / chunk_ns), most));
}

namespace {
constexpr size_t kChunkLayers = 2;
constexpr size_t kDispatchKinds = 4;
// Set only by tests (ChunkScope) on one thread; read on every call, so a
// plain relaxed atomic rather than a thread_local lookup.
std::atomic<int64_t> g_scoped_chunks[kChunkLayers]{};
std::atomic<int64_t> g_dispatches[kChunkLayers][kDispatchKinds]{};

// Each layer reads its developer switch once, on its own first use.
int64_t read_chunk_switch(const char* name) {
  const char* v = debug_env(name);
  return v ? std::atoll(v) : 0;
}
int64_t switch_chunks(ChunkLayer layer) {
  if (layer == ChunkLayer::Row) {
    static const int64_t row = read_chunk_switch("STANLI_ROW_CHUNKS");
    return row;
  }
  static const int64_t loop = read_chunk_switch("STANLI_PARFOR_CHUNKS");
  return loop;
}
}  // namespace

ChunkScope::ChunkScope(ChunkLayer layer, int64_t chunks)
    : layer_(layer),
      previous_(
          g_scoped_chunks[(size_t)layer].load(std::memory_order_relaxed)) {
  g_scoped_chunks[(size_t)layer].store(chunks, std::memory_order_relaxed);
}
ChunkScope::~ChunkScope() {
  g_scoped_chunks[(size_t)layer_].store(previous_, std::memory_order_relaxed);
}

int64_t forced_chunks(ChunkLayer layer) {
  const int64_t scoped =
      g_scoped_chunks[(size_t)layer].load(std::memory_order_relaxed);
  return scoped != 0 ? scoped : switch_chunks(layer);
}

DispatchCounts dispatch_counts(ChunkLayer layer) {
  const auto& n = g_dispatches[(size_t)layer];
  return {n[0].load(std::memory_order_relaxed),
          n[1].load(std::memory_order_relaxed),
          n[2].load(std::memory_order_relaxed),
          n[3].load(std::memory_order_relaxed)};
}
void count_dispatch(ChunkLayer layer, DispatchKind kind) {
  g_dispatches[(size_t)layer][(size_t)kind].fetch_add(
      1, std::memory_order_relaxed);
}

void ChunkPartials::reset(int n_in) {
  ops_.assign((size_t)n_in, Operand{});
  for (auto& op : ops_) op.begin = std::numeric_limits<int64_t>::max();
}

void ChunkPartials::touch(int k, int64_t first, int64_t count) {
  Operand& op = ops_[(size_t)k];
  op.begin = std::min(op.begin, first);
  op.end = std::max(op.end, first + count);
}

bool ChunkPartials::allocate(const int64_t* operand_len) {
  bool any = false;
  for (size_t k = 0; k < ops_.size(); ++k) {
    Operand& op = ops_[k];
    if (op.begin >= op.end) {
      op.begin = op.end = 0;
      continue;
    }
    op.sum.assign((size_t)operand_len[k], 0.0);
    any = true;
  }
  return any;
}

void ChunkPartials::zero() {
  for (auto& op : ops_)
    if (op.begin < op.end)
      std::fill(op.sum.data() + op.begin, op.sum.data() + op.end, 0.0);
}

void ChunkPartials::merge(ir::ParForTeam* team, int threads, void* state,
                          void (*add)(void*, size_t, int64_t, int64_t,
                                      double*)) {
  constexpr int64_t kTile = 2048;
  struct Tile {
    Operand* op;
    size_t k;
    int64_t begin;
    int64_t end;
  };
  struct Batch {
    const Tile* tiles;
    void* state;
    void (*add)(void*, size_t, int64_t, int64_t, double*);
    static void job(void* self, size_t i) {
      const auto& b = *static_cast<const Batch*>(self);
      const Tile& t = b.tiles[i];
      double* sum = t.op->sum.data();
      std::fill(sum + t.begin, sum + t.end, 0.0);
      b.add(b.state, t.k, t.begin, t.end, sum);
    }
  };
  int64_t total_elems = 0;
  size_t n_tiles = 0;
  for (const auto& op : ops_) {
    if (op.begin >= op.end) continue;
    const int64_t len = op.end - op.begin;
    total_elems += len;
    n_tiles += (size_t)((len + kTile - 1) / kTile);
  }
  if (team == nullptr || threads < 2 || total_elems < 2 * kTile ||
      n_tiles <= 1) {
    for (size_t k = 0; k < ops_.size(); ++k) {
      Operand& op = ops_[k];
      if (op.begin >= op.end) continue;
      double* sum = op.sum.data();
      std::fill(sum + op.begin, sum + op.end, 0.0);
      add(state, k, op.begin, op.end, sum);
    }
    return;
  }
  constexpr size_t kStackTiles = 32;
  Tile stack_tiles[kStackTiles];
  std::vector<Tile> heap_tiles;
  Tile* tiles = stack_tiles;
  if (n_tiles > kStackTiles) {
    heap_tiles.reserve(n_tiles);
    heap_tiles.resize(n_tiles);
    tiles = heap_tiles.data();
  }
  size_t idx = 0;
  for (size_t k = 0; k < ops_.size(); ++k) {
    Operand& op = ops_[k];
    if (op.begin >= op.end) continue;
    for (int64_t b = op.begin; b < op.end; b += kTile)
      tiles[idx++] = {&op, k, b, std::min(b + kTile, op.end)};
  }
  Batch batch{tiles, state, add};
  team->run(idx, &batch, Batch::job, threads);
}

void ChunkPartials::apply(KernelCtx& ctx, double seed) const {
  for (size_t k = 0; k < ops_.size(); ++k) {
    double* adj = ctx.in_adj[k].data;
    if (adj == nullptr) continue;
    const Operand& op = ops_[k];
    const double* sum = op.sum.data();
    for (int64_t j = op.begin; j < op.end; ++j) adj[j] += seed * sum[j];
  }
}

}  // namespace stanli
