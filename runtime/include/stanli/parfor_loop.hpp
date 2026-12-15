// Auto-parallelization of kParallelSafe StanLIR::For reduction loops
// (issue #757 Part B).
//
// A top-level StanLIR::For loop with no loop-carried values (pure TargetAdd
// reduction, no Print/Rng/stateful/nested-parallel effects) and static work
// above kParForMinWorkNs is outlined once into a single child StanLirProgram
// taking (lo, hi, captured...) and replaced in the parent by CallKernel
// (OP_PAR_FOR) + TargetAdd.
//
// At runtime, OP_PAR_FOR runs a fixed contiguous chunk partition depending
// only on (lo, hi, chunks) — never on threads_per_chain, active chains, or
// machine — using one reusable StanLirRunner per worker thread on
// ctx.eval_state->reduce when row_threads > 1, and serially in chunk order
// otherwise. Chunk values combine via pairwise parfor_sum and chunk gradients
// combine in fixed chunk order 0..C-1, guaranteeing bit-identical lp, grad,
// and MCMC draws across all threads_per_chain. Lowest failing chunk's
// exception always wins deterministically.
//
// threads_per_chain left on auto (capi.h) gives a sampling chain spare
// cores only for these loops (auto_threads_per_chain), and a loop uses
// them only once its measured serial time reaches kParForAutoMinNs. A
// model with no outlined loop never builds a team.
#ifndef STANLI_PARFOR_LOOP_HPP
#define STANLI_PARFOR_LOOP_HPP

#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

// Static estimated total loop work (forward + backward, in nanoseconds) below
// which a kParallelSafe For loop is NOT outlined (zero overhead on small-N
// models).
inline constexpr double kParForMinWorkNs = 200'000.0;
// Target work per chunk (nanoseconds) and upper bound on chunks.
inline constexpr double kParForChunkNs = 30'000.0;
inline constexpr int64_t kParForMaxChunks = 32;
// Estimated work below which OP_PAR_FOR stays serial even if a team exists
// (unless a test override forced outlining).
inline constexpr double kParForDispatchMinNs = 200'000.0;
// On a chain whose threads_per_chain was left on auto (a ParForOnly
// ReduceExecutionContext), an OP_PAR_FOR site first runs its chunks in
// order on the chain's thread and times the whole loop. Only when the
// fastest of those runs took at least this long does the site use the
// team; otherwise it stays serial for the rest of the chain. The choice
// only changes which thread runs a chunk: the chunks, and so every bit of
// the result, are the same either way.
inline constexpr double kParForAutoMinNs = 200'000.0;
// The gradient runs that a site times before it chooses: kParForAutoProbes
// runs of generated code, or kParForAutoMaxProbes runs of any engine when
// no generated code arrives (a build or program without the JIT), since an
// interpreted run would otherwise make the loop look slower than it
// becomes. A site that chose the team from interpreted runs alone times
// its loop again, once, when generated code arrives. A site keeps its
// choice only for the context that it chose under, so every sampling call
// chooses afresh.
inline constexpr int kParForAutoProbes = 2;
inline constexpr int kParForAutoMaxProbes = 16;

// Immutable specification attached to an OP_PAR_FOR KernelSite::udata.
struct ParForSpec {
  // One captured outer value passed from a parent OP_PAR_FOR operand into
  // the child program's flat input (at offset `at >= 2`, after lo and hi).
  // A whole binding passes elements [offset, offset + len) to every chunk.
  // A row window (`rows`) passes each chunk only the rows it reads: the
  // chunk whose trips are [c_lo, c_hi] gets elements starting at
  // offset + (c_lo - lo), (c_hi - c_lo + 1) + span of them, and `len` is the
  // child slot's length, the longest chunk plus span.
  struct Binding {
    int input = -1;
    int64_t offset = 0;
    int64_t len = 0;
    int64_t at = 0;
    bool active = false;
    bool rows = false;
    int64_t span = 0;
  };
  std::shared_ptr<const ir::StanLirProgram> program;
  std::vector<Binding> bindings;
  int64_t lo = 0;
  int64_t hi = 0;
  int64_t chunks = 1;
  double work_ns = 0.0;

  // floor(total * c / chunks) for 0 <= c <= chunks, without forming
  // total * c. With total = q * chunks + r, the result is
  // q * c + floor(r * c / chunks), and r * c < chunks^2 fits in uint64_t
  // because chunks <= total < 2^32 (loop bounds are 32-bit ints).
  static int64_t partition_point(int64_t total, int64_t chunks, int64_t c) {
    const int64_t q = total / chunks;
    const uint64_t r = (uint64_t)(total % chunks);
    return q * c + (int64_t)((r * (uint64_t)c) / (uint64_t)chunks);
  }
  // The trip count of the longest chunk: ceil(total / chunks).
  static int64_t longest_chunk(int64_t total, int64_t chunks) {
    return total / chunks + (total % chunks != 0 ? 1 : 0);
  }
  // Chunk c's trips [*c_lo, *c_hi]. The partition depends only on lo, hi
  // and chunks, never on the thread count.
  void chunk_bounds(int64_t c, int64_t* c_lo, int64_t* c_hi) const {
    const int64_t total = hi - lo + 1;
    *c_lo = lo + partition_point(total, chunks, c);
    *c_hi = lo + partition_point(total, chunks, c + 1) - 1;
  }
  // Binding b's first parent element and element count in chunk c.
  void window(const Binding& b, int64_t c, int64_t* first,
              int64_t* count) const {
    if (!b.rows) {
      *first = b.offset;
      *count = b.len;
      return;
    }
    int64_t c_lo = 0, c_hi = 0;
    chunk_bounds(c, &c_lo, &c_hi);
    *first = b.offset + (c_lo - lo);
    *count = c_hi - c_lo + 1 + b.span;
  }
};

// While it lives, overrides the chunk count for kParallelSafe For loops:
//   chunks > 0 : force outlining of any kParallelSafe loop with >= 2 trips
//                into min(chunks, trip_count) chunks (and allow team dispatch
//                even when work_ns < kParForDispatchMinNs).
//   chunks < 0 : disable outlining completely.
//   chunks == 0: restore default threshold heuristic (or STANLI_PARFOR_CHUNKS).
// For tests and benchmarks; not for concurrent use.
class ParForScope {
 public:
  explicit ParForScope(int64_t chunks);
  ~ParForScope();
  ParForScope(const ParForScope&) = delete;
  ParForScope& operator=(const ParForScope&) = delete;

 private:
  int64_t previous_;
};

// While it lives, every OP_PAR_FOR site on an auto chain takes `ns` as
// the measured time of its loop instead of reading the clock, and takes
// `native` as whether the site runs generated code. ns <= 0 restores the
// clock and the engine. For tests, which must not depend on the speed of
// the machine or on when the JIT finishes; not for concurrent use.
class ParForCostScope {
 public:
  explicit ParForCostScope(double ns, bool native = true);
  ~ParForCostScope();
  ParForCostScope(const ParForCostScope&) = delete;
  ParForCostScope& operator=(const ParForCostScope&) = delete;

 private:
  double previous_;
  bool previous_native_;
};

// threads_per_chain left on auto: the threads each sampling chain may use,
// counting its own, when `concurrent_chains` chains run at once on a
// machine with `performance_cores` physical performance cores
// (dense_blas.hpp). 1, meaning no team at all, unless this build has
// threads, the chains leave at least one core free
// (concurrent_chains < performance_cores) and every chain can have two
// threads. Otherwise performance_cores / concurrent_chains, so that the
// chains together never use more threads than there are cores.
int auto_threads_per_chain(int concurrent_chains, int performance_cores);

// Whether the environment pins the thread count: STAN_NUM_THREADS is set
// (to anything). Then threads_per_chain on auto means one thread per chain.
bool stan_num_threads_pinned();

// Result of static kParallelSafe analysis on a single For op.
struct ParForAnalysis {
  bool safe = false;
  int64_t lo = 0;
  int64_t hi = 0;
  int64_t trip_count = 0;
  double work_ns = 0.0;
  std::string reason;  // non-empty when !safe
};

// Analyzes whether `for_op` in function `fn_idx` of High-stage module `m` is
// a kParallelSafe pure TargetAdd reduction loop with constant bounds.
ParForAnalysis analyze_parfor_loop(const ir::Module& m, uint32_t fn_idx,
                                   ir::OpId for_op);

// Outlines every eligible kParallelSafe top-level For loop (with work_ns >=
// kParForMinWorkNs, or forced by ParForScope / STANLI_PARFOR_CHUNKS) in
// function `fn_idx` into a single child StanLirProgram and replaces the For
// loop with CallKernel(OP_PAR_FOR) + TargetAdd. Returns the number of loops
// outlined. If `outlined_chunks` is non-null, appends each outlined loop's
// chunk count.
int pass_outline_parfor_loops(ir::Module& m, uint32_t fn_idx,
                              std::vector<int64_t>* outlined_chunks = nullptr);

// Process-wide dispatch counters for OP_PAR_FOR (for tests and benchmarks).
struct ParForDispatchCounts {
  int64_t team = 0;
  int64_t serial = 0;
  // Of `serial`: runs on an auto chain that timed the loop before the site
  // chose (probe).
  int64_t auto_probe = 0;
  // Choices by a site on an auto chain to stay serial, one per choice. The
  // runs after such a choice are counted nowhere, so that they cost no more
  // than the loop itself.
  int64_t auto_declined = 0;
};
ParForDispatchCounts parfor_dispatch_counts();

void register_parfor_loop_kernel();

}  // namespace stanli

#endif
