// What stanli's three chunked parallel runs share.
//
// Row kernels (row_kernel.hpp), outlined loops (OP_PAR_FOR, parfor_loop.hpp)
// and reduce_sum children (OP_REDUCE_SUM, reduce_sum.hpp) all cut their work
// into a fixed number of chunks, run the chunks on the chain's ParForTeam
// (stanlir_parfor.hpp) or one after another on the calling thread, and
// combine the chunk results in chunk order. This header holds the pieces
// that they have in common:
//
// - ChunkPlan: the partition of n rows into chunks. It depends on n, the
//   chunk count and an alignment only, never on the thread count, so every
//   thread count gives the same chunks and the same bits.
// - ChildWindow: the part of a kernel operand that a chunk's child program
//   reads, and where in the child's flat input it goes.
// - ChunkCost: how many chunks an estimated amount of work gets, with one
//   named policy for each layer, and the work below which a team is not
//   worth waking.
// - ChunkScope and the dispatch counters: per-layer test overrides of the
//   chunk count, and per-layer counts of team and serial runs.
// - ChunkPartials: the summed unit-seed gradients of a kernel's chunks per
//   operand, merged in chunk order and applied in the reverse pass.
#ifndef STANLI_PARALLEL_CHUNK_HPP
#define STANLI_PARALLEL_CHUNK_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stanli {

struct KernelCtx;
namespace ir {
class ParForTeam;
}  // namespace ir

// ---------------------------------------------------------------------------
// Partition

// `rows` rows (rows of a kernel, elements of a slice or trips of a loop) cut
// into `chunks` chunks. Chunk c covers [begin(c), end(c)): the boundary
// before chunk c is floor(rows * c / chunks), rounded down to a multiple of
// `align`. With align 1, chunk lengths differ by at most one.
struct ChunkPlan {
  int64_t rows = 0;
  int64_t chunks = 1;
  int64_t align = 1;
  // Estimated work of all rows (forward and backward), in nanoseconds.
  double work_ns = 0;

  // floor(total * c / chunks) for 0 <= c <= chunks, without forming
  // total * c. With total = q * chunks + r, the result is
  // q * c + floor(r * c / chunks), and r * c < chunks^2 fits in uint64_t
  // for chunks < 2^32.
  static int64_t point(int64_t total, int64_t chunks, int64_t c) {
    const int64_t q = total / chunks;
    const uint64_t r = (uint64_t)(total % chunks);
    return q * c + (int64_t)((r * (uint64_t)c) / (uint64_t)chunks);
  }
  int64_t begin(int64_t c) const {
    return c <= 0 ? 0 : point(rows, chunks, c) / align * align;
  }
  int64_t end(int64_t c) const { return c + 1 >= chunks ? rows : begin(c + 1); }
  // The rows of the longest chunk with align 1: ceil(rows / chunks).
  int64_t longest() const {
    return rows / chunks + (rows % chunks != 0 ? 1 : 0);
  }
};

// ---------------------------------------------------------------------------
// Child windows

// A window of kernel operand `input` that a chunk's child program reads:
// `len` values from element `offset`, copied to position `at` of the
// child's flat input. An active window takes the child's gradient.
//
// A whole window (rows == false) gives every chunk the same elements. A row
// window gives each chunk only the rows it reads: the chunk whose rows are
// [first, first + n) gets n + span elements from offset + first, and `len`
// is the child slot's length, the longest chunk plus span.
struct ChildWindow {
  int input = -1;
  int64_t offset = 0;
  int64_t len = 0;
  int64_t at = 0;
  bool active = false;
  bool rows = false;
  int64_t span = 0;

  struct Slice {
    int64_t first = 0;
    int64_t count = 0;
  };
  // The operand elements that the chunk with rows [first, first + n) reads.
  Slice slice(int64_t first, int64_t n) const {
    return rows ? Slice{offset + first, n + span} : Slice{offset, len};
  }
  // Whether slice `s` lies within an operand of `operand_len` elements,
  // fits the window's slot, and the slot lies within a child input of
  // `child_len` values at or after `min_at`.
  bool fits(Slice s, int n_in, const int64_t* operand_len, int64_t child_len,
            int64_t min_at) const {
    return input >= 0 && input < n_in && s.first >= 0 && s.count >= 0 &&
           s.first <= operand_len[input] &&
           s.count <= operand_len[input] - s.first && s.count <= len &&
           at >= min_at && len <= child_len - at;
  }
};

// ---------------------------------------------------------------------------
// Cost policy

// At most this many chunks for one call of any layer. It gives 4 chunks per
// thread at 8 threads per chain, enough to balance uneven chunks.
inline constexpr int64_t kParallelMaxChunks = 32;

// Estimated (or, on an auto chain, measured) work in nanoseconds below
// which a chunked run stays on the calling thread: below it, waking
// workers costs more than they save.
inline constexpr double kParallelDispatchMinNs = 200'000;

// How a layer cuts estimated work into chunks: one chunk below
// `split_min_ns`, otherwise about `chunk_ns` of work per chunk, and at most
// kParallelMaxChunks.
struct ChunkCost {
  double split_min_ns;
  double chunk_ns;

  bool splits(double work_ns) const { return work_ns >= split_min_ns; }
  // The chunks that `work_ns` of work asks for, at most `cap` (and at most
  // kParallelMaxChunks), at least 0; 1 below split_min_ns. A layer adds its
  // own limits (alignment, per-chunk overhead).
  int64_t chunks(double work_ns, int64_t cap) const;
};

// Row kernels: their chunks are cheap to set up (no child program).
inline constexpr ChunkCost kRowChunkCost{100'000, 20'000};
// Outlined loops: each chunk runs a child program whose flat input and
// gradient a chunk must fill and read back.
inline constexpr ChunkCost kLoopChunkCost{kParallelDispatchMinNs, 30'000};

// ---------------------------------------------------------------------------
// Test overrides and dispatch counters

// The layers that choose chunk counts at run or lowering time (reduce_sum's
// chunks are fixed in its program, stanlir_lower_mir.cpp).
enum class ChunkLayer : uint8_t { Row, Loop };

// While it lives, replaces the chunk count of `layer` in the whole process:
//   chunks > 0 : Row: cut every call of at least 2 * align rows into
//                `chunks` chunks. Loop: outline every kParallelSafe loop of
//                at least 2 trips into min(chunks, trips) chunks, and let
//                it use a team whatever its estimated work.
//   chunks < 0 : Loop: outline no loop. Row: as 0.
//   chunks == 0: the cost rule (or the developer switch STANLI_ROW_CHUNKS /
//                STANLI_PARFOR_CHUNKS).
// For tests and benchmarks; not for concurrent use.
class ChunkScope {
 public:
  ChunkScope(ChunkLayer layer, int64_t chunks);
  ~ChunkScope();
  ChunkScope(const ChunkScope&) = delete;
  ChunkScope& operator=(const ChunkScope&) = delete;

 private:
  ChunkLayer layer_;
  int64_t previous_;
};

// The chunk count that a ChunkScope or the developer switch sets for
// `layer` (0: none).
int64_t forced_chunks(ChunkLayer layer);

// Process-wide counts of a layer's runs with more than one chunk, for tests
// and benchmarks.
struct DispatchCounts {
  // Runs on a team.
  int64_t team = 0;
  // Runs on the calling thread (no team, too little work, or no spare
  // cores).
  int64_t serial = 0;
  // Loop only. Of `serial`: runs on an auto chain that timed the loop
  // before the site chose (probe).
  int64_t auto_probe = 0;
  // Loop only. Choices by a site on an auto chain to stay serial, one per
  // choice. The runs after such a choice are counted nowhere, so that they
  // cost no more than the loop itself.
  int64_t auto_declined = 0;
};
enum class DispatchKind : uint8_t { Team, Serial, AutoProbe, AutoDeclined };
DispatchCounts dispatch_counts(ChunkLayer layer);
void count_dispatch(ChunkLayer layer, DispatchKind kind);

// ---------------------------------------------------------------------------
// Team and gradients

// The team on which a kernel may run fixed chunks: the chain's
// (EvalState::reduce), or null without one or when it is a ParForOnly
// context, which lends its team to outlined loops alone (reduce_sum.cpp).
ir::ParForTeam* chunk_team(const KernelCtx& ctx);

// Per kernel operand: the sum of the chunks' unit-seed gradients, and the
// range [begin, end) of elements that some chunk differentiates. The
// reverse pass scales the sums by the output's adjoint, as Stan Math's
// reduce_sum does.
class ChunkPartials {
 public:
  // Empty ranges for `n_in` operands.
  void reset(int n_in);
  // Widens operand k's range by `count` > 0 elements from `first`.
  void touch(int k, int64_t first, int64_t count);
  // Allocates a sum for every touched operand, given the operands'
  // lengths. Returns whether any operand is touched.
  bool allocate(const int64_t* operand_len);
  size_t size() const { return ops_.size(); }
  bool touched(size_t k) const { return ops_[k].begin < ops_[k].end; }
  int64_t begin(size_t k) const { return ops_[k].begin; }
  int64_t end(size_t k) const { return ops_[k].end; }
  double* sum(size_t k) { return ops_[k].sum.data(); }
  // Zeroes every touched range.
  void zero();
  // Sets every touched element to the sum of the chunks' gradients:
  // zeroes [begin, end) of operand k and calls add(state, k, begin, end,
  // sum), which must add the chunks' gradients for those elements in chunk
  // order. Long ranges split into tiles that `team` adds in parallel (with
  // at most `threads` threads); a tile changes who adds an element, never
  // the order.
  void merge(ir::ParForTeam* team, int threads, void* state,
             void (*add)(void* state, size_t k, int64_t begin, int64_t end,
                         double* sum));
  // adj[j] += seed * sum[j] over each touched range of an operand with an
  // adjoint.
  void apply(KernelCtx& ctx, double seed) const;

 private:
  struct Operand {
    int64_t begin = 0, end = 0;
    std::vector<double> sum;
  };
  std::vector<Operand> ops_;
};

}  // namespace stanli

#endif
