// Stable data layouts shared by the StanLIR runner and native kernels. Keep
// programs, runners and their payload types out: the expensive kernel
// translation units should not rebuild for changes to program ownership or
// execution policy.
#ifndef STANLI_KERNEL_TYPES_HPP
#define STANLI_KERNEL_TYPES_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace stanli {

class WaRng;
class ReduceExecutionContext;

// Mutable state owned by one runner and one kernel site. Most kernels need
// none.
struct KernelState {
  virtual ~KernelState() = default;
  // Called on fresh state when copying an Executor. Reuse is optional: a
  // refusal must leave the destination fresh and the source untouched.
  // Implementations must relocate every mutable pointer into private storage.
  virtual bool clone_from(const KernelState&) { return false; }
};

// Reusable 64-byte-aligned bump allocator for kernel scratch buffers.
// Backed by chunked slab blocks so earlier pointers returned within a scope
// never invalidate when subsequent allocations grow the arena. Owned per
// runner / evaluator (one per chain/worker, never shared across threads) and
// freed deterministically on teardown.
class ScratchArena {
 public:
  static constexpr size_t kAlign = 64;
  static constexpr size_t kMinBlockBytes = 64 * 1024;
  static constexpr size_t kMaxRegularBlockBytes = size_t{1} << 20;

  struct Mark {
    size_t block = 0;
    size_t off = 0;
  };

  struct ScatterCorrection {
    double error = 0.0;
    int64_t count = 0;
  };

  ScratchArena() = default;
  ~ScratchArena() = default;
  ScratchArena(const ScratchArena&) = delete;
  ScratchArena& operator=(const ScratchArena&) = delete;
  ScratchArena(ScratchArena&& o) noexcept
      : blocks_(std::move(o.blocks_)),
        cur_block_(o.cur_block_),
        cur_off_(o.cur_off_),
        next_regular_cap_(o.next_regular_cap_),
        scatter_corr_(std::move(o.scatter_corr_)) {
    o.cur_block_ = 0;
    o.cur_off_ = 0;
    o.next_regular_cap_ = kMinBlockBytes;
  }
  ScratchArena& operator=(ScratchArena&& o) noexcept {
    if (this != &o) {
      blocks_ = std::move(o.blocks_);
      cur_block_ = o.cur_block_;
      cur_off_ = o.cur_off_;
      next_regular_cap_ = o.next_regular_cap_;
      scatter_corr_ = std::move(o.scatter_corr_);
      o.cur_block_ = 0;
      o.cur_off_ = 0;
      o.next_regular_cap_ = kMinBlockBytes;
    }
    return *this;
  }

  Mark save() const noexcept { return {cur_block_, cur_off_}; }
  void restore(Mark m) noexcept {
    cur_block_ = m.block;
    cur_off_ = m.off;
  }
  void reset() noexcept {
    cur_block_ = 0;
    cur_off_ = 0;
  }

  void* alloc_raw(size_t bytes) {
    if (bytes == 0) return nullptr;
    const size_t aligned = (bytes + (kAlign - 1)) & ~(kAlign - 1);
    if (aligned < bytes) throw std::bad_alloc();
    if (cur_block_ < blocks_.size()) {
      Block& b = blocks_[cur_block_];
      if (aligned <= b.cap - cur_off_) {
        void* p = b.ptr + cur_off_;
        cur_off_ += aligned;
        return p;
      }
    }
    return alloc_slow_(aligned);
  }

  template <typename T>
  T* alloc(size_t n) {
    static_assert(std::is_trivially_destructible_v<T>,
                  "ScratchArena only supports trivially destructible types");
    static_assert(alignof(T) <= kAlign, "ScratchArena alignment exceeded by T");
    if (n == 0) return nullptr;
    if (n > (static_cast<size_t>(-1) / sizeof(T))) throw std::bad_alloc();
    return ::new (alloc_raw(n * sizeof(T))) T[n];
  }

  template <typename T>
  T* alloc_zero(size_t n) {
    static_assert(std::is_trivially_destructible_v<T>,
                  "ScratchArena only supports trivially destructible types");
    static_assert(alignof(T) <= kAlign, "ScratchArena alignment exceeded by T");
    if (n == 0) return nullptr;
    if (n > (static_cast<size_t>(-1) / sizeof(T))) throw std::bad_alloc();
    return ::new (alloc_raw(n * sizeof(T))) T[n]();
  }

  // Reusable zeroed correction table for sparse scatter_add so warm calls clear
  // only visited entries (O(n) instead of O(n_slots)). Guarded by
  // scatter_in_use_ so reentrant callbacks safely fall back to bump allocation.
  bool scatter_in_use() const noexcept { return scatter_in_use_; }
  void set_scatter_in_use(bool on) noexcept { scatter_in_use_ = on; }
  std::vector<ScatterCorrection>& scatter_corrections(size_t n_slots) {
    if (scatter_corr_.size() < n_slots) scatter_corr_.resize(n_slots);
    return scatter_corr_;
  }

  size_t block_count() const noexcept { return blocks_.size(); }
  size_t total_capacity_bytes() const noexcept {
    size_t total = 0;
    for (const Block& b : blocks_) total += b.cap;
    return total;
  }

 private:
  struct Block {
    std::byte* ptr = nullptr;
    size_t cap = 0;
    Block() = default;
    Block(std::byte* p, size_t c) noexcept : ptr(p), cap(c) {}
    ~Block() {
      if (ptr != nullptr) ::operator delete(ptr, std::align_val_t{kAlign});
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    Block(Block&& o) noexcept : ptr(o.ptr), cap(o.cap) {
      o.ptr = nullptr;
      o.cap = 0;
    }
    Block& operator=(Block&& o) noexcept {
      if (this != &o) {
        if (ptr != nullptr) ::operator delete(ptr, std::align_val_t{kAlign});
        ptr = o.ptr;
        cap = o.cap;
        o.ptr = nullptr;
        o.cap = 0;
      }
      return *this;
    }
  };

  [[gnu::noinline]] void* alloc_slow_(size_t aligned) {
    if (cur_block_ < blocks_.size()) {
      ++cur_block_;
      cur_off_ = 0;
      while (cur_block_ < blocks_.size()) {
        if (aligned <= blocks_[cur_block_].cap) {
          void* p = blocks_[cur_block_].ptr;
          cur_off_ = aligned;
          return p;
        }
        ++cur_block_;
      }
    }
    size_t cap = aligned;
    if (aligned <= next_regular_cap_) {
      cap = next_regular_cap_;
      next_regular_cap_ = next_regular_cap_ <= kMaxRegularBlockBytes / 2
                              ? next_regular_cap_ * 2
                              : kMaxRegularBlockBytes;
    }
    cap = (cap + (kAlign - 1)) & ~(kAlign - 1);
    if (cap < aligned) throw std::bad_alloc();
    Block owned(
        static_cast<std::byte*>(::operator new(cap, std::align_val_t{kAlign})),
        cap);
    std::byte* raw = owned.ptr;
    blocks_.push_back(std::move(owned));
    cur_block_ = blocks_.size() - 1;
    cur_off_ = aligned;
    return raw;
  }

  std::vector<Block> blocks_;
  size_t cur_block_ = 0;
  size_t cur_off_ = 0;
  size_t next_regular_cap_ = kMinBlockBytes;
  std::vector<ScatterCorrection> scatter_corr_;
  bool scatter_in_use_ = false;
};

// RAII scope guard for ScratchArena. Rewinds the bump watermark in O(1) on
// scope exit (including when a kernel throws). When constructed with nullptr
// (e.g. standalone unit tests without EvalState), falls back to a lazily
// allocated local ScratchArena freed at scope exit.
class ScratchMark {
 public:
  explicit ScratchMark(ScratchArena* arena) noexcept
      : arena_(arena), mark_(arena ? arena->save() : ScratchArena::Mark{}) {}
  ~ScratchMark() {
    if (arena_ != nullptr) arena_->restore(mark_);
  }
  ScratchMark(const ScratchMark&) = delete;
  ScratchMark& operator=(const ScratchMark&) = delete;

  template <typename T>
  T* alloc(size_t n) {
    if (n == 0) return nullptr;
    return ensure_arena_()->alloc<T>(n);
  }

  template <typename T>
  T* alloc_zero(size_t n) {
    if (n == 0) return nullptr;
    return ensure_arena_()->alloc_zero<T>(n);
  }

  ScratchArena* arena() { return ensure_arena_(); }

 private:
  ScratchArena* ensure_arena_() {
    if (arena_ != nullptr) return arena_;
    if (!fallback_) fallback_ = std::make_unique<ScratchArena>();
    return fallback_.get();
  }

  ScratchArena* arena_;
  ScratchArena::Mark mark_;
  std::unique_ptr<ScratchArena> fallback_;
};

// Per-evaluation resources that are neither graph structure nor arena state.
// The caller owns every pointed-to resource. In particular, an RNG stream
// belongs to one chain/drawing thread, never to a compiled model or executor.
struct EvalState {
  WaRng* wa_rng = nullptr;
  ReduceExecutionContext* reduce = nullptr;
  ScratchArena* work = nullptr;
  // Executor::forward_value_only(), CmdStan's log_prob<double>: a kernel may
  // skip work whose only consumer is its own backward, and takes the double
  // overload where Stan Math's double and var overloads differ.
  bool values_only = false;
  // No later reverse sweep can consume history. Unlike values_only, this
  // preserves the chosen active forward arithmetic (for example QR vs LU).
  bool no_reverse = false;
  // Executor::gradient(): a reverse sweep seeded with 1 follows this
  // forward. A kernel may then take an op's gradient in the forward when
  // the op is marked Op::unit_seed. Other forwards leave it false, so a
  // value-only caller of forward() pays nothing for that work.
  bool unit_reverse_follows = false;
};

// A view of one contiguous buffer. len == 1 means scalar.
struct Desc {
  double* data;
  int64_t len;
};

// A value in the graph. Slots with is_param are the unconstrained parameter
// vector, in declaration order; everything else is data or an intermediate.
struct Slot {
  int64_t offset = 0;  // within its bound value buffer (filled at bind)
  int64_t len = 0;
  bool is_param = false;
  // Read from outside the graph after a forward run, such as a write_array
  // column, or filled once at bind. A forward-only executor never gives a
  // pinned slot's storage to another slot.
  bool pinned = false;
};

struct Op {
  uint16_t opcode = 0;
  // Opcode-specific compact mode, read and written through the opcode
  // family's typed view (DensityMode, SolverActivity, ...); other kernels use
  // it for contracts such as an RNG family.
  uint8_t variant = 0;
  int out = -1;
  int out2 = -1;  // optional second output (e.g. constrain jacobian term)
  int in[6] = {-1, -1, -1, -1, -1, -1};
  int n_in = 0;
  const int* idata = nullptr;  // integer immediates (outcome counts, dims)
  int64_t n_idata = 0;
  // Opaque per-op payload for kernels that need compile-time structure the
  // integer immediates cannot carry (ODEs, messages, declaration checks).
  const void* udata = nullptr;
  // Operands that are logical views into a fixed capacity. dyn_extent_in
  // names the input holding the live length; dyn_lengths names the operands
  // it applies to. Storage stays at dyn_capacity throughout.
  int64_t dyn_capacity = 0;
  int8_t dyn_extent_in = -1;
  uint8_t dyn_lengths = 0;
  // Mirrors KernelSite::unit_seed: every reverse sweep gives this op's
  // scalar output the adjoint that the sweep seeds the result with, which is
  // 1 in a log-density gradient. A kernel may then
  // take its gradient in the forward, but it must still check out_adj and
  // fall back when the seed is not 1. Zero everywhere else.
  uint8_t unit_seed = 0;
  // CSE may share a pure forward value and scratch while retaining each
  // source pullback and its separate adjoint. Names the surviving output;
  // the survivor names itself. Fits the existing tail padding of Op.
  int32_t primal_source = -1;
};

// Op::variant of the general density kernels. Encoders write every field;
// a zero byte means no argument is autodiff, the summed lp, and no propto.
struct DensityMode {
  uint8_t active = 0;        // bit k: in[k] is autodiff (k < 6)
  bool elementwise = false;  // out[n] is element n's lp instead of the sum
  bool propto = false;       // drop terms constant in the active arguments

  static constexpr uint8_t kActiveBits = 0x3f;
  static constexpr uint8_t kElementwiseBit = 1u << 6;
  static constexpr uint8_t kProptoBit = 1u << 7;

  constexpr bool is_active(int k) const { return ((active >> k) & 1u) != 0; }
  constexpr uint8_t byte() const {
    return (uint8_t)((active & kActiveBits) |
                     (elementwise ? kElementwiseBit : 0u) |
                     (propto ? kProptoBit : 0u));
  }
  static constexpr DensityMode of(uint8_t byte) {
    return {(uint8_t)(byte & kActiveBits), (byte & kElementwiseBit) != 0,
            (byte & kProptoBit) != 0};
  }
  static constexpr DensityMode all_active(int n_args, bool propto = false) {
    return {(uint8_t)((1u << n_args) - 1u), false, propto};
  }
};

// How OP_SUM_VEC and OP_MEAN add their terms; the op's variant holds it.
// InOrder is how Matrix<var>, std::vector and strided Eigen views reduce.
// Packet is Eigen's packet grouping for a container whose first element is
// aligned; Phased is the same for a view that starts `offset` elements into
// one. Pairwise is for the sums that the passes build from a loop's target
// terms, which no Stan expression fixes the order of. None of
// them depends on the address of the slot. A sum of more than kPlainSumMax
// terms with any grouping but Pairwise is compensated (compensated_sum).
enum class SumGrouping : uint8_t {
  InOrder = 0,
  Packet = 1,
  Phased = 2,
  Pairwise = 3
};

// Op::variant of OP_ODE, OP_ODE_ADJOINT, OP_DAE and OP_QUADRATURE: bit k says
// in[k] is autodiff. Runtime-control inputs are never active.
struct SolverActivity {
  uint8_t inputs = 0;

  constexpr bool is_active(int k) const { return ((inputs >> k) & 1u) != 0; }
  constexpr bool any() const { return inputs != 0; }
  constexpr uint8_t byte() const { return inputs; }
  static constexpr SolverActivity of(uint8_t byte) { return {byte}; }
};

// Op::variant of OP_EIGENVALUES_SYM and OP_EIGENVECTORS_SYM. Set by
// pass_eigen_share (stanli/stanlir_passes.hpp) on the second op of a
// pair over one matrix: in = {A, vectors, values} holds the decomposition that
// the first op computed, and the forward copies it instead of solving again,
// except under values_only. Zero is today's single-input op.
inline constexpr uint8_t kEigFromPair = 1u;

// Bit 6 of a dynamic-length mask names the output; bits 0..5 name inputs.
inline constexpr uint8_t kDynamicLengthOutput = 1u << 6;
// Bit 7: the flagged inputs are runtime ranges `x[lo:hi]` of their slots.
// in[dyn_extent_in] holds lo and in[dyn_extent_in + 1] holds hi, both
// 1-based; each flagged input (and its adjoint) becomes the view of
// elements lo..hi, empty when hi < lo. The lowering has already checked
// the bounds in Stan's order.
inline constexpr uint8_t kDynamicRange = 1u << 7;
static_assert(sizeof(Op::in) / sizeof(Op::in[0]) == 6,
              "a dynamic-length mask has one bit per input");

// Per-call view handed to kernels. Assembled by the executor; kernels never
// see slots or arenas directly.
struct KernelCtx {
  Desc in[6]{};
  int n_in = 0;
  Desc out{nullptr, 0};
  uint8_t variant = 0;
  double* scratch = nullptr;
  const int* idata = nullptr;
  int64_t n_idata = 0;
  const void* udata = nullptr;
  EvalState* eval_state = nullptr;
  KernelState* state = nullptr;
  Desc out2{nullptr, 0};  // second output value (scalar), if any
  // Backward only. Data inputs get {nullptr, len}: kernels skip them.
  Desc in_adj[6]{};
  double out_adj = 0;            // scalar-output ops
  Desc out_adj_vec{nullptr, 0};  // vector-output ops
  double out2_adj = 0;           // adjoint of the second output
  int64_t dyn_capacity = 0;
  int8_t dyn_extent_in = -1;
  uint8_t dyn_lengths = 0;
  // Bit 0: Op::unit_seed (copied by the executor).
  // Bit 1 (kCtxAdjOverwrite): backward call's first-write overwrite flag
  // (Op::flags & kAdjOverwrite); kernels that support overwrite may store
  // directly into in_adj instead of accumulating (+=).
  uint8_t unit_seed = 0;
};

inline constexpr uint8_t kCtxUnitSeed = 1u << 0;
inline constexpr uint8_t kCtxAdjOverwrite = 1u << 1;

// The evaluation's EvalState::values_only. A context run outside an
// evaluation (no EvalState) is a full forward.
inline bool values_only(const KernelCtx& ctx) {
  return ctx.eval_state != nullptr && ctx.eval_state->values_only;
}

inline ScratchArena* ctx_scratch(const KernelCtx& ctx) noexcept {
  return ctx.eval_state != nullptr ? ctx.eval_state->work : nullptr;
}

// Both are copied per call on hot paths; the typed views above decode the
// existing byte rather than widening either struct.
static_assert(sizeof(void*) != 8 || sizeof(Op) == 80, "Op grew");
static_assert(sizeof(void*) != 8 || sizeof(KernelCtx) == 336, "KernelCtx grew");

inline DensityMode density_mode(const KernelCtx& c) {
  return DensityMode::of(c.variant);
}
inline DensityMode density_mode(const Op& op) {
  return DensityMode::of(op.variant);
}
// The same density call writing one lp per element.
inline uint8_t elementwise_density(uint8_t variant) {
  DensityMode mode = DensityMode::of(variant);
  mode.elementwise = true;
  return mode.byte();
}
inline SolverActivity solver_activity(const KernelCtx& c) {
  return SolverActivity::of(c.variant);
}
inline SolverActivity solver_activity(const Op& op) {
  return SolverActivity::of(op.variant);
}

inline void apply_dynamic_range(KernelCtx& c, bool forward) {
  assert(c.in[c.dyn_extent_in].len == 1 && c.in[c.dyn_extent_in + 1].len == 1);
  const double lo = c.in[c.dyn_extent_in].data[0];
  const double hi = c.in[c.dyn_extent_in + 1].data[0];
  int64_t begin = 0, len = 0;
  if (hi >= lo) {
    if (!(lo >= 1) || !(hi <= static_cast<double>(c.dyn_capacity)) ||
        lo != static_cast<double>(static_cast<int64_t>(lo)) ||
        hi != static_cast<double>(static_cast<int64_t>(hi)))
      throw std::domain_error("logical range exceeds graph capacity");
    begin = static_cast<int64_t>(lo) - 1;
    len = static_cast<int64_t>(hi) - begin;
  }
  for (size_t k = 0; k < sizeof(c.in) / sizeof(c.in[0]); ++k)
    if (c.dyn_lengths & (1u << k)) {
      if (c.in[k].data) c.in[k].data += begin;
      c.in[k].len = len;
      if (!forward) {
        if (c.in_adj[k].data) c.in_adj[k].data += begin;
        c.in_adj[k].len = len;
      }
    }
  c.n_in = c.dyn_extent_in;
}

// `forward`: a forward call, whose in_adj the kernel does not read.
inline void apply_dynamic_length(KernelCtx& c, bool forward) {
  if (c.dyn_lengths & kDynamicRange) {
    apply_dynamic_range(c, forward);
    return;
  }
  assert(c.in[c.dyn_extent_in].len == 1);
  const double raw = c.in[c.dyn_extent_in].data[0];
  const int64_t live = static_cast<int64_t>(raw);
  if (!(raw >= 0) || raw > static_cast<double>(c.dyn_capacity) ||
      static_cast<double>(live) != raw)
    throw std::domain_error("logical extent exceeds graph capacity");
  for (size_t k = 0; k < sizeof(c.in) / sizeof(c.in[0]); ++k)
    if (c.dyn_lengths & (1u << k)) {
      c.in[k].len = live;
      c.in_adj[k].len = live;
    }
  if (c.dyn_lengths & kDynamicLengthOutput) {
    c.out.len = live;
    c.out_adj_vec.len = live;
  }
  c.n_in = c.dyn_extent_in;
}

// A matrix-vector product with dynamic lengths may also have runtime columns,
// flagged by idata[flag]. in[3] then holds the column count and in[4] the
// vector's live length.
inline int64_t live_product_cols(const KernelCtx& c, int64_t flag) {
  if (!c.dyn_lengths || c.n_idata <= flag || !c.idata[flag]) return c.idata[1];
  const double cols = c.in[3].data[0], rows = c.in[4].data[0];
  const int64_t live = static_cast<int64_t>(cols);
  if (!(cols >= 0) || cols > static_cast<double>(c.idata[1]) ||
      static_cast<double>(live) != cols)
    throw std::domain_error("logical extent exceeds graph capacity");
  if (rows != cols)
    throw std::invalid_argument("multiply: Columns of m1 (" +
                                std::to_string(live) + ") and Rows of m2 (" +
                                std::to_string(static_cast<int64_t>(rows)) +
                                ") must match in size");
  return live;
}

enum BwdMicroKind : uint8_t {
  kMicroAdd,
  kMicroSub,
  kMicroScaled,
  kMicroFn,
  kMicroFnNonzero,
};

struct BwdMicro {
  double* dst;
  const double* seed;
  const double* a;
  const double* b;
  double (*fn)(double seed, double a, double b);
  uint8_t kind;
  uint16_t opcode;
};

inline void run_bwd_micro(const BwdMicro& m) {
  switch (m.kind) {
    case kMicroAdd:
      *m.dst += *m.seed;
      break;
    case kMicroSub:
      *m.dst -= *m.seed;
      break;
    case kMicroScaled:
      if (m.b != nullptr && *m.b == 0.0) break;
      *m.dst += *m.seed * *m.a;
      break;
    case kMicroFn:
      *m.dst += m.fn(*m.seed, *m.a, *m.b);
      break;
    case kMicroFnNonzero:
      if (*m.a != 0.0) *m.dst += m.fn(*m.seed, *m.a, *m.b);
      break;
  }
}

inline BwdMicro bwd_micro(uint8_t kind, double* dst, const double* seed,
                          const double* a = nullptr, const double* b = nullptr,
                          double (*fn)(double, double, double) = nullptr) {
  return BwdMicro{dst, seed, a, b, fn, kind, 0};
}

// Appends the micro-ops that reproduce this context's backward exactly, in
// its order, and returns true; returns false and appends nothing when the
// backward is not of that form.
using CachedMicroFn = bool (*)(const KernelCtx&, std::vector<BwdMicro>&);

// OP_COMPARE's scalar rule. Variants 6-8 test only `a`.
inline bool compare_values(uint8_t variant, double a, double b) {
  switch (variant) {
    case 0:
      return a < b;
    case 1:
      return a <= b;
    case 2:
      return a > b;
    case 3:
      return a >= b;
    case 4:
      return a == b;
    case 5:
      return a != b;
    case 6:
      return a == 0;
    case 7:
      return std::isnan(a);
    case 8:
      return std::isinf(a);
    default:
      throw std::logic_error("invalid comparison variant");
  }
}
inline constexpr uint8_t kCompareVariantCount = 9;

// One scalar forward step of a kernel whose scalar path is a single IEEE
// operation, a comparison, or one call of the scalar function that the
// kernel itself applies per element. A runner may run them in place of
// kernel calls.
enum FwdMicroKind : uint8_t {
  kFwdAdd,
  kFwdSub,
  kFwdMul,
  kFwdDiv,
  kFwdNeg,
  kFwdSquare,
  kFwdSqrt,
  kFwdCompare,  // aux = the op's variant
  kFwdFn1,      // *out = fn(*a)
  kFwdGuardIf,  // aux = the recorded decision; a = the condition cell
};

struct FwdMicro {
  double* out;
  const double* a;
  union {
    const double* b;
    double (*fn)(double);
  };
  uint16_t opcode;  // for diagnostics
  uint8_t kind;
  uint8_t aux;
};
static_assert(sizeof(void*) != 8 || sizeof(FwdMicro) == 32, "FwdMicro grew");

// Runs [m, end) in order. Returns false at the first guard whose condition
// no longer has its recorded decision; earlier steps have already run.
inline bool run_fwd_micros(const FwdMicro* m, const FwdMicro* end) {
  for (; m != end; ++m) {
    switch (m->kind) {
      case kFwdAdd:
        *m->out = *m->a + *m->b;
        break;
      case kFwdSub:
        *m->out = *m->a - *m->b;
        break;
      case kFwdMul:
        *m->out = *m->a * *m->b;
        break;
      case kFwdDiv:
        *m->out = *m->a / *m->b;
        break;
      case kFwdNeg:
        *m->out = -*m->a;
        break;
      case kFwdSquare:
        *m->out = *m->a * *m->a;
        break;
      case kFwdSqrt:
        *m->out = std::sqrt(*m->a);
        break;
      case kFwdCompare:
        *m->out = compare_values(m->aux, *m->a, *m->b) ? 1 : 0;
        break;
      case kFwdFn1:
        *m->out = m->fn(*m->a);
        break;
      case kFwdGuardIf:
        if ((*m->a != 0.0) != (m->aux != 0)) return false;
        break;
    }
  }
  return true;
}

// Writes the micro-op that computes this length-1 context's forward exactly
// and returns true; returns false when the forward is not of that form. It
// decides from lengths, variant and the number of inputs, never from values.
using CachedFwdMicroFn = bool (*)(const KernelCtx&, FwdMicro&);

}  // namespace stanli

#endif
