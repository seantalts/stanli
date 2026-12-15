// Row-separable kernels: one fixed partition of a kernel's rows into chunks.
//
// A kernel whose forward and backward work row by row (a GLM, a density over
// a long vector, a rowwise reduction) can cut its rows into chunks, keep the
// sums of each chunk apart, and combine them in chunk order. The result then
// depends on the partition and not on which thread ran which chunk, so the
// chunks can run on the chain's ParForTeam (stanlir_parfor.hpp) or one after
// another on the calling thread with the same bits.
//
// row_plan() decides the partition from the number of rows and a fixed cost
// per row that the kernel declares (a constant of the kernel, never a
// measurement), so the partition does not depend on threads_per_chain, the
// number of chains, the machine or whether a team exists. Below
// kRowSplitMinNs of estimated work the plan has one chunk, and the kernel
// keeps its serial code and bits.
//
// row_for() runs the chunks. Whether it hands them to the team is a
// question of speed only (row_dispatch); the chunk results are the same.
#ifndef STANLI_ROW_KERNEL_HPP
#define STANLI_ROW_KERNEL_HPP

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

// Estimated work below which a row kernel stays in one piece.
inline constexpr double kRowSplitMinNs = 100'000;
// The work that one chunk should carry, and the most chunks of one call.
inline constexpr double kRowChunkNs = 20'000;
inline constexpr int64_t kRowMaxChunks = 32;

struct RowPlan {
  int64_t rows = 0;
  int64_t chunks = 1;
  // Chunk boundaries are multiples of `align` rows.
  int64_t align = 1;
  // rows * the kernel's cost per row.
  double work_ns = 0;
  int64_t begin(int64_t c) const {
    return c <= 0 ? 0 : (rows * c / chunks) / align * align;
  }
  int64_t end(int64_t c) const { return c + 1 >= chunks ? rows : begin(c + 1); }
};

// The partition of `rows` rows at `ns_per_row` each: one chunk below
// kRowSplitMinNs, otherwise about kRowChunkNs of work per chunk, at most
// kRowMaxChunks, and no chunk shorter than `align` rows. A RowSplitScope
// replaces the chunk count (tests); so does the developer switch
// STANLI_ROW_CHUNKS.
RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align);
inline RowPlan row_plan(const RowCost& c) {
  return row_plan(c.rows, c.ns_per_row, c.align);
}

// While it lives, row_plan cuts every call with at least 2 * align rows
// into `chunks` chunks (0: no override), in the whole process. For tests
// that need the chunked path at small sizes; not for concurrent use.
class RowSplitScope {
 public:
  explicit RowSplitScope(int64_t chunks);
  ~RowSplitScope();
  RowSplitScope(const RowSplitScope&) = delete;
  RowSplitScope& operator=(const RowSplitScope&) = delete;

 private:
  int64_t previous_;
};

// Estimated work (RowPlan::work_ns) below which row_for keeps a call on the
// calling thread: below it, waking workers costs more than they save.
inline constexpr double kRowDispatchMinNs = 200'000;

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
// the caller, as a serial loop would give.
void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t));

// Process-wide counts of row_for calls with more than one chunk: those that
// went to a team, and those that ran on the calling thread (no team, work
// below kRowDispatchMinNs, or row_threads of 1). For tests and benchmarks.
struct RowDispatchCounts {
  int64_t team = 0;
  int64_t serial = 0;
};
RowDispatchCounts row_dispatch_counts();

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
