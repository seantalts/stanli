// Deterministic parallel loops over a fixed partition (StanLIR milestone 4,
// part 2).
//
// A parallel reduction gives the same bits on every run only if three
// things do not depend on how many threads run it or on which thread runs
// which chunk:
//
// 1. the partition. parfor_partition cuts [0, n) from n, the grain and a
//    fixed cap alone. The thread count is not an input;
// 2. the order of the reduction. Each chunk writes its own partial result,
//    and parfor_sum adds the partials in one fixed pairwise order;
// 3. the error that the caller sees. When chunks throw, parfor rethrows the
//    exception of the chunk with the lowest index, whichever finished first.
//
// Each chunk also runs under one BLAS policy on every thread
// (ParallelChainsScope::kUnknownParallelism, which keeps Accelerate
// single-threaded), so that a chunk computes the same bits on the calling
// thread and on a worker.
//
// Threads claim chunks dynamically, which balances uneven chunks. Only the
// assignment of chunks to threads varies from run to run, and by 1-3 above
// the result does not depend on it.
//
// A ParForTeam owns its worker threads. Workers spin for a short time after
// a run before they sleep, because a gradient evaluation dispatches a
// forward and a reverse run within microseconds of each other, and waking a
// sleeping thread costs tens of microseconds on macOS. The caller runs
// chunks too, and it waits only for chunks that a worker has started: a
// worker that wakes late, or that is busy elsewhere, holds nothing up, and
// when no worker comes the caller runs every chunk itself.
#ifndef STANLI_STANLIR_PARFOR_HPP
#define STANLI_STANLIR_PARFOR_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

namespace stanli::ir {

// At most this many chunks for a partition whose chunk count Stan leaves to
// the implementation (reduce_sum, not reduce_sum_static), unless chunks
// would then exceed kParForMaxChunkLen. It gives 4 chunks per thread at 8
// threads per chain, enough to balance uneven chunks, while the cost of
// preparing each chunk (about 0.5 ms) stays small.
inline constexpr int64_t kParForMaxChunks = 32;

// At most this many elements per chunk. A kernel that calls Stan Math
// allocates its temporaries on every evaluation, one double per element of
// its chunk. macOS's allocator serves blocks of up to 32 KiB (4096 doubles)
// from per-thread size classes, but larger blocks take one process-wide
// lock: with 16 threads, an allocation and a free of 33 KiB took 25 us
// against 3 us at 32 KiB, and 4 chains of normal_id_glm over 10^5 rows ran
// no faster with 4 threads each than with 1 until chunks had 4096 rows.
inline constexpr int64_t kParForMaxChunkLen = 4096;

// Chunk p of n elements covers [begin(p), end(p)). Chunk sizes differ by at
// most one element.
struct ParForPartition {
  int64_t n = 0;
  int64_t chunks = 1;
  int64_t begin(int64_t p) const { return n * p / chunks; }
  int64_t end(int64_t p) const { return n * (p + 1) / chunks; }
};

// ceil(n / grain) chunks, but at most max_chunks, except that no chunk is
// longer than max_len; and at least one chunk. That is
// max(ceil(n / max_len), min(ceil(n / grain), max_chunks)). Depends on
// nothing else. Throws std::invalid_argument for a negative n or for a
// grain, max_chunks or max_len below 1.
ParForPartition parfor_partition(int64_t n, int64_t grain,
                                 int64_t max_chunks = kParForMaxChunks,
                                 int64_t max_len = kParForMaxChunkLen);

// The claim word of a ParForTeam: the generation of the last run that was
// posted and how many of its chunks no thread has claimed yet. The state
// machine that it follows is written out in stanlir_parfor.cpp; these two
// functions are its only transitions, and the team does nothing to the word
// but apply them.
struct ParForClaim {
  uint32_t gen = 0;
  uint32_t left = 0;
  static constexpr ParForClaim unpack(uint64_t word) {
    return {static_cast<uint32_t>(word >> 32), static_cast<uint32_t>(word)};
  }
  constexpr uint64_t pack() const { return (uint64_t)gen << 32 | left; }
};

// Post: closed (left 0) -> the next generation with `count` chunks open.
// The generation wraps around after 2^32 runs.
constexpr ParForClaim parfor_post(ParForClaim w, uint32_t count) {
  return {w.gen + 1, count};
}

// Claim: for a thread that runs chunks of generation `gen`, a word of that
// generation with chunks left gives up chunk left - 1 and becomes `next`.
// Returns false (claims nothing) for a closed word or another generation.
constexpr bool parfor_claim(ParForClaim w, uint32_t gen, ParForClaim* next,
                            uint32_t* chunk) {
  if (w.gen != gen || w.left == 0) return false;
  *next = {gen, w.left - 1};
  *chunk = w.left - 1;
  return true;
}

// A team of threads - 1 workers plus the calling thread.
class ParForTeam {
 public:
  explicit ParForTeam(int threads);
  ~ParForTeam();
  ParForTeam(const ParForTeam&) = delete;
  ParForTeam& operator=(const ParForTeam&) = delete;
  int threads() const;
  // Runs work(state, i) exactly once for every i in [0, count), on the
  // calling thread and at most max_threads - 1 workers. Returns when every
  // chunk has finished. Workers take chunks as they come; the caller runs
  // whatever no worker has taken and waits only for chunks that a worker
  // is running. If chunks throw, the other chunks still run, and run() then
  // rethrows the exception of the lowest such i. A team runs one call at a
  // time: reentry, from a chunk or from another thread, throws
  // std::logic_error.
  void run(size_t count, void* state, void (*work)(void*, size_t),
           int max_threads = 1 << 20);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// run() on `team`, or on the calling thread alone in index order when
// `team` is null. Both select the same exception: the serial loop stops at
// the first chunk that throws, which has the lowest index.
void parfor(ParForTeam* team, size_t count, void* state,
            void (*work)(void*, size_t));

// The partials summed in one fixed pairwise order (pairwise_sum).
double parfor_sum(const double* partial, size_t count);

}  // namespace stanli::ir

#endif
