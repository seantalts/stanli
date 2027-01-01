// Auto-parallelization of kParallelSafe StanLIR::For reduction loops
// (issue #757 Part B).
//
// A top-level StanLIR::For loop with no loop-carried values (pure TargetAdd
// reduction, no Print/Rng/stateful/nested-parallel effects) and static work
// above kLoopChunkCost.split_min_ns is outlined once into a single child
// StanLirProgram taking (lo, hi, captured...) and replaced in the parent by
// CallKernel (OP_PAR_FOR) + TargetAdd.
//
// At runtime, OP_PAR_FOR runs a fixed contiguous chunk partition depending
// only on (lo, hi, chunks) — never on threads_per_chain, active chains, or
// machine — using one reusable StanLirRunner per worker thread on
// ctx.eval_state->reduce when row_threads > 1, and serially in chunk order
// otherwise. Chunk values combine via pairwise parfor_sum and chunk gradients
// combine in fixed chunk order 0..C-1, guaranteeing bit-identical lp, grad,
// and MCMC draws across STANLI_THREADS_PER_CHAIN_AUTO and all
// threads_per_chain > 1. Lowest failing chunk's exception always wins
// deterministically.
//
// When threads_per_chain == 1 is explicitly pinned (not auto), outlining is
// skipped (CompileOptions::outline_parfor = false) so the parent program
// executes both plain and data-segmented loops inline without child-program
// compilation or chunk copy/merge overhead; log density and gradients agree
// with threads_per_chain > 1 to floating-point tolerance (sampling the same
// posterior, though chaotic NUTS trajectories can diverge).
//
// threads_per_chain left on auto (capi.h) gives a sampling chain spare
// cores only for these loops (auto_threads_per_chain), and a loop uses
// them only once its measured serial time reaches kParForAutoMinNs. A
// model with no outlined loop never builds a team.
#ifndef STANLI_PARFOR_LOOP_HPP
#define STANLI_PARFOR_LOOP_HPP

#include <stanli/parallel_chunk.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

// A kParallelSafe For loop is outlined only when its static estimated work
// (forward and backward) reaches kLoopChunkCost.split_min_ns
// (parallel_chunk.hpp), about kLoopChunkCost.chunk_ns of work per chunk,
// which keeps small-N models free of overhead. OP_PAR_FOR uses a team only
// above kParallelDispatchMinNs of estimated work (unless a ChunkScope
// forced the outlining).
//
// On a chain whose threads_per_chain was left on auto (a ParForOnly
// ReduceExecutionContext), an OP_PAR_FOR site first runs its chunks in
// order on the chain's thread and times the whole loop. Only when the
// fastest of those runs took at least kParForAutoMinNs does the site use
// the team. Otherwise it stays serial, but not for good: the cost of a
// loop can depend on the parameters, and the first gradients of a chain
// (initialization, the first warmup steps) may be far cheaper than the
// gradients that follow. So after kParForAutoRecheckRuns more gradient
// runs the site times its loop again, and the wait doubles after every
// further choice to stay serial, up to kParForAutoRecheckMaxRuns. Timing a
// serial run costs two clock reads. A site that chose the team keeps it.
// The choice only changes which thread runs a chunk: the chunks, and so
// every bit of the result, are the same either way.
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
// The measured serial time of a whole loop at which an auto chain's site
// uses the team. It is lower than kParallelDispatchMinNs, which applies to
// static estimates: a measured time is a real one, and the team's workers
// spin between the gradients of a sampler, so a dispatch costs a few
// microseconds. On an Apple M3 Ultra, models whose whole gradient took 50
// to 140 us with one thread (cogmod's exwald, lnr and rdm) sampled 2.5x to
// 3.8x faster with 8 threads.
inline constexpr double kParForAutoMinNs = 50'000;
// The gradient runs that a site which chose to stay serial waits before it
// times its loop again: kParForAutoRecheckRuns after the first such choice,
// twice as many after each further one, at most kParForAutoRecheckMaxRuns.
inline constexpr int64_t kParForAutoRecheckRuns = 64;
inline constexpr int64_t kParForAutoRecheckMaxRuns = 8192;

// Optional runtime fallback metadata for segmented loops whose body has a
// guarded speculative NaN hole-fill branch.
struct ParForFallback;

// Immutable specification attached to an OP_PAR_FOR KernelSite::udata.
struct ParForSpec {
  // One captured outer value passed from a parent OP_PAR_FOR operand into
  // the child program's flat input (at offset `at >= 2`, after lo and hi).
  // A whole binding passes elements [offset, offset + len) to every chunk.
  // A row window (`rows`) passes each chunk only the rows it reads: the
  // chunk whose trips are [c_lo, c_hi] gets elements starting at
  // offset + (c_lo - lo), (c_hi - c_lo + 1) + span of them, and `len` is the
  // child slot's length, the longest chunk plus span.
  using Binding = ChildWindow;
  std::shared_ptr<const ir::StanLirProgram> program;
  std::vector<Binding> bindings;
  std::shared_ptr<const ParForFallback> fallback;
  int64_t lo = 0;
  int64_t hi = 0;
  int64_t chunks = 1;
  double work_ns = 0.0;

  // The partition of the trips [lo, hi]: it depends only on lo, hi and
  // chunks, never on the thread count.
  ChunkPlan plan() const { return {hi - lo + 1, chunks, 1, work_ns}; }
  // Chunk c's trips [*c_lo, *c_hi].
  void chunk_bounds(int64_t c, int64_t* c_lo, int64_t* c_hi) const {
    const ChunkPlan p = plan();
    *c_lo = lo + p.begin(c);
    *c_hi = lo + p.end(c) - 1;
  }
  // Binding b's parent elements in chunk c.
  ChildWindow::Slice window(const Binding& b, int64_t c) const {
    if (!b.rows) return b.slice(0, 0);
    const ChunkPlan p = plan();
    return b.slice(p.begin(c), p.end(c) - p.begin(c));
  }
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
// a kParallelSafe pure TargetAdd reduction loop with constant bounds, or a
// single-slot +0.0-initialized ScalarSum / direct-indexed ScatterOverwrite /
// +0.0-initialized direct-indexed ScatterSum reduction feeding a sole
// unconditional sibling TargetAdd.
ParForAnalysis analyze_parfor_loop(const ir::Module& m, uint32_t fn_idx,
                                   ir::OpId for_op);

// Result of static segmentation analysis on a For op with carried values.
struct SegmentedParForAnalysis {
  bool safe = false;
  int64_t lo = 0;
  int64_t hi = 0;
  // Inclusive end of the data-only/setup prologue prefix [lo, prologue_end];
  // less than lo when there is no prologue.
  int64_t prologue_end = -1;
  // Contiguous independent post-prologue segments [s_lo, s_hi].
  std::vector<std::pair<int64_t, int64_t>> segments;
  int64_t n_readonly_slots = 0;
  int64_t n_private_slots = 0;
  int64_t n_hybrid_slots = 0;
  int64_t n_scatter_sum_slots = 0;
  int64_t n_data_carried_slots = 0;
  double work_ns = 0.0;
  std::string reason;  // non-empty when !safe
};

// Analyzes whether a carried-value For op in function `fn_idx` of High-stage
// module `m` can be partitioned at staging time into independent contiguous
// segments with an optional prologue prefix and provably safe privatization.
SegmentedParForAnalysis analyze_segmented_parfor_loop(const ir::Module& m,
                                                      uint32_t fn_idx,
                                                      ir::OpId for_op);

// Outlines every eligible resetting-recurrence top-level For loop (with
// carried values) in function `fn_idx` into a prologue loop (when present)
// plus a segmented CallKernel(OP_PAR_FOR). Returns the number of loops
// outlined. If `outlined_chunks` is non-null, appends each outlined loop's
// chunk count.
int pass_outline_segmented_parfor_loops(
    ir::Module& m, uint32_t fn_idx,
    std::vector<int64_t>* outlined_chunks = nullptr);

// Outlines every eligible kParallelSafe top-level For loop (including
// single-slot +0.0-initialized ScalarSum and direct-indexed ScatterOverwrite /
// +0.0-initialized ScatterSum loops feeding a sole unconditional sibling
// TargetAdd) with work_ns >= kLoopChunkCost.split_min_ns (or forced by a
// ChunkScope for ChunkLayer::Loop / STANLI_PARFOR_CHUNKS) in LogProb function
// `fn_idx` into a single child StanLirProgram and replaces the For loop with
// CallKernel(OP_PAR_FOR) + TargetAdd (or remaps the sole TargetAdd). Also
// outlines eligible data-segmented resetting-recurrence and sum-slot For loops
// with carried values. Returns the number of loops outlined. If
// `outlined_chunks` is non-null, appends each outlined loop's chunk count.
int pass_outline_parfor_loops(ir::Module& m, uint32_t fn_idx,
                              std::vector<int64_t>* outlined_chunks = nullptr);

// dispatch_counts(ChunkLayer::Loop) (parallel_chunk.hpp) counts OP_PAR_FOR
// runs; the C API reads them through these names.
using ParForDispatchCounts = DispatchCounts;
inline ParForDispatchCounts parfor_dispatch_counts() {
  return dispatch_counts(ChunkLayer::Loop);
}

void register_parfor_loop_kernel();

}  // namespace stanli

#endif
