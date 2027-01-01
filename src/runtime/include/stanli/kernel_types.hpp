// Stable data layouts shared by the StanLIR runner and native kernels. Keep
// programs, runners and their payload types out: the expensive kernel
// translation units should not rebuild for changes to program ownership or
// execution policy.
#ifndef STANLI_KERNEL_TYPES_HPP
#define STANLI_KERNEL_TYPES_HPP

#include <stanli/poison_scratch.hpp>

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

#ifndef STANLI_ALIGN_FUNCTION_64
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#define STANLI_ALIGN_FUNCTION_64 __attribute__((aligned(64)))
#else
#define STANLI_ALIGN_FUNCTION_64
#endif
#endif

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
  // Releases any transient forward state left unconsumed when an evaluation
  // unwinds (e.g. reject() or an exception before backward runs), while
  // keeping reusable solver allocations intact.
  virtual void discard_pending() noexcept {}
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
        poison_bytes(p, aligned);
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
          poison_bytes(p, aligned);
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
    poison_bytes(raw, cap);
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

// Per-runner pool of growable 64-byte-aligned home buffers indexed by strong
// HomeId (1-based; HomeId{0} is unowned/empty). Non-copyable so runners and
// workers can never accidentally shallow-copy payload ownership. Provides
// O(slots) high-water-mark memory reuse across loop trips and evaluations.
class DynStoragePool {
 public:
  static constexpr size_t kAlign = 64;

  DynStoragePool() = default;
  ~DynStoragePool() = default;
  DynStoragePool(const DynStoragePool&) = delete;
  DynStoragePool& operator=(const DynStoragePool&) = delete;
  DynStoragePool(DynStoragePool&&) noexcept = default;
  DynStoragePool& operator=(DynStoragePool&&) noexcept = default;

  double* resize(uint32_t slot_id, int64_t n) {
    if (slot_id == 0)
      throw std::logic_error("DynStoragePool::resize: invalid HomeId 0");
    if (n < 0)
      throw std::domain_error("DynStoragePool::resize: negative element count");
    if (n == 0) return nullptr;
    if (static_cast<uint64_t>(n) >
        static_cast<uint64_t>(static_cast<size_t>(-1) / sizeof(double)))
      throw std::length_error("DynStoragePool::resize: byte size overflow");
    const size_t idx = static_cast<size_t>(slot_id - 1);
    if (idx >= slots_.size()) slots_.resize(idx + 1);
    Slot& s = slots_[idx];
    const size_t need = static_cast<size_t>(n);
    if (s.cap >= need) return reinterpret_cast<double*>(s.ptr);
    size_t grow = s.cap > 0 ? s.cap : 0;
    if (grow > static_cast<size_t>(-1) / 2)
      grow = need;
    else
      grow = std::max(need, grow * 2);
    const size_t bytes = grow * sizeof(double);
    if (bytes / sizeof(double) != grow) throw std::bad_alloc();
    std::byte* raw = static_cast<std::byte*>(
        ::operator new(bytes, std::align_val_t{kAlign}));
    Slot next(raw, grow);
    s = std::move(next);
    return reinterpret_cast<double*>(s.ptr);
  }

  double* resize_zero(uint32_t slot_id, int64_t n) {
    double* p = resize(slot_id, n);
    if (p != nullptr)
      std::memset(p, 0, static_cast<size_t>(n) * sizeof(double));
    return p;
  }

  size_t bytes_allocated() const noexcept {
    size_t total = 0;
    for (const Slot& s : slots_) total += s.cap * sizeof(double);
    return total;
  }
  size_t slot_count() const noexcept { return slots_.size(); }

 private:
  struct Slot {
    std::byte* ptr = nullptr;
    size_t cap = 0;
    Slot() = default;
    Slot(std::byte* p, size_t c) noexcept : ptr(p), cap(c) {}
    ~Slot() {
      if (ptr != nullptr) ::operator delete(ptr, std::align_val_t{kAlign});
    }
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&& o) noexcept : ptr(o.ptr), cap(o.cap) {
      o.ptr = nullptr;
      o.cap = 0;
    }
    Slot& operator=(Slot&& o) noexcept {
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
  std::vector<Slot> slots_;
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
  // The runner has bound data other than the module's own
  // (InterpRunner::set_data). A kernel must then not use anything that a
  // pass read from the module's data while it prepared the program.
  bool data_rebound = false;
};

// A view of one contiguous buffer. len == 1 means scalar.
struct Desc {
  double* data;
  int64_t len;
};

// The bound shape of one kernel call, which Kernel::scratch_size and
// Kernel::make_state size from. Input k of the call has in_len[k] doubles
// and the output has out_len. When a call has dynamic extents, these are the
// bound capacities, not the live lengths of one evaluation. Callers build
// one on the stack.
struct KernelShape {
  // A call has at most this many inputs.
  static constexpr int kMaxInputs = 6;
  uint16_t opcode = 0;
  // Opcode-specific compact mode, read through the opcode family's typed
  // view (DensityMode, SolverActivity, ...).
  uint8_t variant = 0;
  // KernelSite::unit_seed: every reverse sweep gives the call's scalar
  // output the adjoint that the sweep seeds the result with, which is 1 in
  // a log-density gradient. A kernel may then take its gradient in the
  // forward, which can need more scratch, but it must still check out_adj
  // and fall back when the seed is not 1.
  uint8_t unit_seed = 0;
  int n_in = 0;
  int64_t in_len[kMaxInputs] = {0, 0, 0, 0, 0, 0};
  int64_t out_len = 0;
  const int* idata = nullptr;  // integer immediates (outcome counts, dims)
  int64_t n_idata = 0;
  // Opaque per-call payload for kernels that need compile-time structure
  // that the integer immediates cannot carry (ODEs, messages, checks).
  const void* udata = nullptr;
};

// The variant of the general density kernels. Encoders write every field;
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

// How a Reduce Sum, OP_SUM_VEC, OP_SLIDING_SUM and OP_MEAN add their terms;
// the op's law or variant holds it. InOrder adds them in order, as Stan
// Math does for autodiff values; a sum of more than kPlainSumMax terms is
// compensated (compensated_sum). Compensated is compensated at any length:
// the sums and means of values without autodiff, which Stan Math reduces
// with Eigen's packets, so that cancelling terms keep their remainder
// (mean([1e16, 1, -1e16, 1]) is 0.5). Pairwise is for the sums that the
// passes build from a loop's target terms, which no Stan expression fixes
// the order of. None depends on the address of the slot. See sum_grouped.
enum class SumGrouping : uint8_t { InOrder = 0, Pairwise = 1, Compensated = 2 };

// The variant of OP_ODE, OP_ODE_ADJOINT, OP_DAE and OP_QUADRATURE: bit k says
// in[k] is autodiff. Runtime-control inputs are never active.
struct SolverActivity {
  uint8_t inputs = 0;

  constexpr bool is_active(int k) const { return ((inputs >> k) & 1u) != 0; }
  constexpr bool any() const { return inputs != 0; }
  constexpr uint8_t byte() const { return inputs; }
  static constexpr SolverActivity of(uint8_t byte) { return {byte}; }
};

// The variant of OP_EIGENVALUES_SYM and OP_EIGENVECTORS_SYM. Set by
// pass_eigen_share (stanli/stanlir_passes.hpp) on the second op of a
// pair over one matrix: in = {A, vectors, values} holds the decomposition that
// the first op computed, and the forward copies it instead of solving again,
// except under values_only. Zero is today's single-input op.
inline constexpr uint8_t kEigFromPair = 1u;

// The variant mode bits (bits 0..1) of OP_SVD; bit 6 is kMatrixActiveForward.
// Full computes and differentiates all three factors (U, d, V); the
// single-factor modes select one slice (singular_values, svd_U, svd_V) so
// values_only skips unused factors and reverse AD matches Stan Math's
// per-factor pullback (e.g. finite singular_values adjoints at repeated or
// zero singular values).
inline constexpr uint8_t kSvdModeMask = 0x03u;
inline constexpr uint8_t kSvdModeFull = 0u;
inline constexpr uint8_t kSvdModeValues = 1u;
inline constexpr uint8_t kSvdModeU = 2u;
inline constexpr uint8_t kSvdModeV = 3u;

// Bit 0..5 of a mask name inputs.
static_assert(sizeof(KernelShape::in_len) / sizeof(int64_t) == 6,
              "an input mask has one bit per input");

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
  // Bit 0: KernelSite::unit_seed (copied by the executor).
  // Bit 1 (kCtxAdjOverwrite): backward call's first-write overwrite flag
  // (the op's kAdjOverwrite flag); kernels that support overwrite may store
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

// Copied per call on hot paths; the typed views above decode the existing
// byte rather than widening the struct.
static_assert(sizeof(void*) != 8 || sizeof(KernelCtx) == 328, "KernelCtx grew");

inline DensityMode density_mode(const KernelCtx& c) {
  return DensityMode::of(c.variant);
}
inline DensityMode density_mode(const KernelShape& shape) {
  return DensityMode::of(shape.variant);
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
inline SolverActivity solver_activity(const KernelShape& shape) {
  return SolverActivity::of(shape.variant);
}

struct CheckedRange {
  int64_t begin = 0;
  int64_t len = 0;
};

// Check a 1-based runtime range [lo, hi] against a vector of length `size`;
// empty when hi < lo (NaN included). Both range checks run before any
// double-to-int64_t cast so UBSan float-cast-overflow cannot fire.
inline CheckedRange checked_range(double lo, double hi, int64_t size) {
  if (!(hi >= lo)) return {};
  if (!(lo >= 1) || !(hi <= static_cast<double>(size)) || !(lo < 0x1p63) ||
      !(hi < 0x1p63) || lo != static_cast<double>(static_cast<int64_t>(lo)) ||
      hi != static_cast<double>(static_cast<int64_t>(hi)))
    throw std::domain_error("logical range exceeds graph capacity");
  const int64_t begin = static_cast<int64_t>(lo) - 1;
  return {begin, static_cast<int64_t>(hi) - begin};
}

}  // namespace stanli

#endif
