// Row-separable kernels: one fixed partition of a kernel's rows into chunks.
//
// A kernel whose forward and backward work row by row (a GLM, a density over
// a long vector, a rowwise reduction) can cut its rows into chunks, keep the
// sums of each chunk apart, and combine them in chunk order. The result then
// depends on the partition and not on which thread ran which chunk, so the
// chunks can run on the chain's ParForTeam (stanlir_parfor.hpp) or one after
// another on the calling thread with the same bits.
//
// row_plan() decides the partition (a ChunkPlan, parallel_chunk.hpp) from
// the number of rows and a fixed cost per row that the kernel declares (a
// constant of the kernel, never a measurement), so the partition does not
// depend on threads_per_chain, the number of chains, the machine or whether
// a team exists. Below kRowChunkCost.split_min_ns of estimated work the plan
// has one chunk, and the kernel keeps its serial code and bits.
//
// row_for() runs the chunks. Whether it hands them to the team is a
// question of speed only (row_dispatch); the chunk results are the same.
#ifndef STANLI_ROW_KERNEL_HPP
#define STANLI_ROW_KERNEL_HPP

#include <stanli/parallel_chunk.hpp>

#include <cstddef>
#include <cstdint>

namespace stanli {

struct KernelCtx;

// What a row-separable kernel declares about one call, from its idata and
// input lengths alone (Kernel::row_cost): its rows, a fixed cost per row in
// nanoseconds for a forward and backward, and the multiple of rows that a
// chunk boundary must be.
struct RowCost {
  int64_t rows = 0;
  double ns_per_row = 0;
  int64_t align = 1;
};

// A row kernel's partition: chunk boundaries are multiples of `align` rows,
// and work_ns is rows * the kernel's cost per row.
using RowPlan = ChunkPlan;

// The partition of `rows` rows at `ns_per_row` each: chunks by
// kRowChunkCost, and no chunk shorter than `align` rows. A ChunkScope for
// ChunkLayer::Row replaces the chunk count (tests); so does the developer
// switch STANLI_ROW_CHUNKS.
RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align);
inline RowPlan row_plan(const RowCost& c) {
  return row_plan(c.rows, c.ns_per_row, c.align);
}

// Estimated work (RowPlan::work_ns) below which row_for keeps a call on the
// calling thread.
inline constexpr double kRowDispatchMinNs = kParallelDispatchMinNs;

// While it lives, one more chain of this process is running. run_nuts
// (nuts.cpp) holds one for each chain, so that chains that finish early
// leave their cores to the rest, and chains of separate sampling calls
// share them.
class ActiveChainScope {
 public:
  ActiveChainScope();
  ~ActiveChainScope();
  ActiveChainScope(const ActiveChainScope&) = delete;
  ActiveChainScope& operator=(const ActiveChainScope&) = delete;
};
// The running chains, at least 1.
int active_chains();
// The running chains, possibly 0.
int running_chains();
// The threads a row kernel of a chain may use: its team's (threads_per_chain),
// but no more than the performance cores (dense_blas.hpp) divided between
// the running chains, and at least 1.
int row_threads(int team_threads);

// While it lives, holds up to `want` helper threads (threads besides the
// chain's own) for a team run of an auto chain's outlined loop
// (parfor_loop.hpp), from the performance cores that neither the running
// chains nor other such runs hold. It takes them in one atomic step, so
// that two chains that dispatch at once cannot both count the same free
// cores. helpers() is what it got, possibly 0.
class HelperReservation {
 public:
  explicit HelperReservation(int want);
  ~HelperReservation();
  HelperReservation(const HelperReservation&) = delete;
  HelperReservation& operator=(const HelperReservation&) = delete;
  int helpers() const { return helpers_; }

 private:
  int helpers_ = 0;
};
// The helper threads that HelperReservations hold now. For tests.
int reserved_helpers();

// Runs fn(state, c) once for every chunk c of `plan`. With a team in the
// evaluation (EvalState::reduce), work_ns >= kRowDispatchMinNs and
// row_threads > 1, the chunks go to the team, which takes only workers that
// are free; otherwise they run in chunk order on this thread. Either way the
// chunks are the same, so the result is too. A chunk that throws stops
// nothing else; afterwards the exception of the lowest such chunk reaches
// the caller, as a serial loop would give. dispatch_counts(ChunkLayer::Row)
// counts the calls with more than one chunk: those that went to a team, and
// those that ran on the calling thread (no team, work below
// kRowDispatchMinNs, or row_threads of 1).
void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t));

// Whether row_for would hand `plan` to a team. A kernel whose chunks give
// the same bits as one pass (independent rows) runs in one pass otherwise.
bool row_dispatches(const KernelCtx& ctx, const RowPlan& plan);

template <typename F>
void row_for(const KernelCtx& ctx, const RowPlan& plan, F& f) {
  row_for(ctx, plan, &f,
          [](void* s, size_t c) { (*static_cast<F*>(s))((int64_t)c); });
}

}  // namespace stanli

#endif
