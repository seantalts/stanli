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
// row_for() runs the chunks.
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
// kRowMaxChunks, and no chunk shorter than `align` rows. A RowSplitScope on
// this thread replaces the chunk count (tests); so does the developer switch
// STANLI_ROW_CHUNKS.
RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align);
inline RowPlan row_plan(const RowCost& c) {
  return row_plan(c.rows, c.ns_per_row, c.align);
}

// While it lives, row_plan on this thread cuts every call with at least
// 2 * align rows into `chunks` chunks (0: no override). For tests that need
// the chunked path at small sizes.
class RowSplitScope {
 public:
  explicit RowSplitScope(int64_t chunks);
  ~RowSplitScope();
  RowSplitScope(const RowSplitScope&) = delete;
  RowSplitScope& operator=(const RowSplitScope&) = delete;

 private:
  int64_t previous_;
};

// Runs fn(state, c) once for every chunk c of `plan`, in chunk order on this
// thread. A chunk that throws stops the rest, so the exception of the lowest
// failing chunk reaches the caller.
void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t));

template <typename F>
void row_for(const KernelCtx& ctx, const RowPlan& plan, F& f) {
  row_for(ctx, plan, &f,
          [](void* s, size_t c) { (*static_cast<F*>(s))((int64_t)c); });
}

}  // namespace stanli

#endif
