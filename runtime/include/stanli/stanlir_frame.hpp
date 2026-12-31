// StanLIR runtime frame (IrFrame) and reverse-sweep tape arena (TapeArena).
#ifndef STANLI_STANLIR_FRAME_HPP
#define STANLI_STANLIR_FRAME_HPP

#include <stanli/poison_scratch.hpp>
#include <stanli/stanlir_module.hpp>

#include <cstdint>
#include <exception>
#include <string>
#include <type_traits>

namespace stanli {
namespace ir {

// Value-only stacks for the reverse sweep. Bwd pops (single sweep) or
// reads below a cursor (multi-sweep); the Fwd only pushes. Storage persists
// across evaluations at its high-water mark. f64 storage is 64-byte aligned.
struct TapeArena {
  double* f64 = nullptr;
  int64_t f64_top = 0;
  int64_t f64_cap = 0;
  int64_t f64_cursor = 0;
  uint64_t* bits = nullptr;
  int64_t bit_top = 0;
  int64_t bit_cap = 0;  // in bits, a multiple of 64
  int64_t bit_cursor = 0;
  int64_t* trips = nullptr;
  int64_t trip_top = 0;
  int64_t trip_cap = 0;
  int64_t trip_cursor = 0;

  TapeArena() = default;
  TapeArena(const TapeArena&) = delete;
  TapeArena& operator=(const TapeArena&) = delete;
  TapeArena(TapeArena&& o) noexcept { swap(o); }
  TapeArena& operator=(TapeArena&& o) noexcept {
    swap(o);
    return *this;
  }
  ~TapeArena() { release(); }

  void swap(TapeArena& o) noexcept;
  void release() noexcept;
  // Empties every stack and keeps the storage.
  void reset() noexcept {
#ifdef STANLI_HAVE_POISON_SCRATCH
    if (poison_scratch_enabled()) {
      // Poison the full allocated capacity rather than [0, top): after a
      // single-sweep backward, pops may have already reduced top to 0 while
      // leaving stale bytes in the reused storage.
      if (f64 && f64_cap > 0)
        poison_doubles_unchecked(f64, static_cast<size_t>(f64_cap));
      if (bits && bit_cap > 0)
        poison_bytes_unchecked(
            bits, static_cast<size_t>(bit_cap / 64) * sizeof(uint64_t));
      if (trips && trip_cap > 0)
        poison_i64_unchecked(trips, static_cast<size_t>(trip_cap));
    }
#endif
    f64_top = f64_cursor = bit_top = bit_cursor = trip_top = trip_cursor = 0;
  }
  // Bwd entry in multi-sweep mode.
  void rewind_cursors() noexcept {
    f64_cursor = f64_top;
    bit_cursor = bit_top;
    trip_cursor = trip_top;
  }
  // Capacity for `need` items in stack `which` (0 f64, 1 bits, 2 trips),
  // keeping the contents. Throws std::bad_alloc.
  void grow(int which, int64_t need);
  void reserve_f64(int64_t need) {
    if (need > f64_cap) grow(0, need);
  }
  void push_f64(const double* x, int64_t n) {
    reserve_f64(f64_top + n);
    for (int64_t k = 0; k < n; ++k) f64[f64_top + k] = x[k];
    f64_top += n;
  }
  void push_bit(bool b) {
    if (bit_top + 1 > bit_cap) grow(1, bit_top + 1);
    const uint64_t mask = uint64_t{1} << (bit_top & 63);
    if (b)
      bits[bit_top >> 6] |= mask;
    else
      bits[bit_top >> 6] &= ~mask;
    ++bit_top;
  }
  bool bit_at(int64_t i) const {
    return ((bits[i >> 6] >> (i & 63)) & 1u) != 0;
  }
  void push_trip(int64_t t) {
    if (trip_top + 1 > trip_cap) grow(2, trip_top + 1);
    trips[trip_top++] = t;
  }
};

// One activation of a StanLIR function. Every InterpRunner owns its own, so
// a kernel may run a nested StanLIR function without touching this frame.
struct IrFrame {
  double* vals = nullptr;
  int64_t n_vals = 0;
  double* adj = nullptr;
  int64_t n_adj = 0;
  const double* data = nullptr;
  const double* pool = nullptr;
  TapeArena tape;
  KernelCtx* ctxs = nullptr;  // one per KernelSite
  int64_t n_ctxs = 0;
  EvalState* eval_state = nullptr;
  double lp = 0.0;
  double lp_adj = 1.0;
  int32_t mode = 0;  // 0 LogProb, 1 LogProbDouble, 2 WriteArray
  bool reverse_ready = false;
  bool multi_sweep = false;
  std::exception_ptr exception;
  std::string* print_sink = nullptr;
  // One per KernelSite: the runner's state for a stateful kernel, or null.
  KernelState* const* states = nullptr;
  // The Module being run; the message-template callout reads it.
  const void* module = nullptr;
  // Bit f: function f's generated code has stored the call-invariant
  // fields of its kernel calls' own contexts in ctxs. Cleared whenever an
  // address that those fields hold changes.
  uint64_t ctx_bound = 0;
  // The compensation of the target's kCompensated additions (a TargetAdd in
  // a loop, or of several terms): added to lp when the function that made
  // them returns.
  double lp_comp = 0.0;
  // Per-frame scratch for the C++ JIT (FrameOpCache: tile bank for FOR_BLOCK
  // and chunk-reduce loops), owned by the SiteStorage that bound the frame.
  void* op_cache = nullptr;
  // Per-site LIFO KernelState stacks (one per KernelSite when any site in the
  // module has KernelSite::state_stack; otherwise null).
  struct KernelStateStack* state_stacks = nullptr;
  // When nonzero, AdjZero(kAdjZeroPrefix) skips zeroing adj_[0..aux) because
  // the caller (OP_PAR_FOR serial chunk loop) already cleared the prefix.
  int32_t skip_adj_zero_prefix = 0;
  // Per-runner non-copyable pool of growable 64B-aligned home buffers for
  // dynamic container (DynBuf) primal storage roots and adjoint cells.
  DynStoragePool* dyn_pool = nullptr;
  // Read-only inherited target() prefix for recursive _lp UDF activations.
  // Inside a callee, target() == lp_prefix + lp + lp_comp; on return only the
  // callee delta (lp + lp_comp) folds once into the caller.
  double lp_prefix = 0.0;
  double effective_lp() const noexcept { return lp_prefix + lp + lp_comp; }
  // Per-runner UdfActivationPool* owned by InterpRunner for iterative CallUdf
  // trampoline dispatch (never shared across threads).
  void* udf_ctx = nullptr;
};

static_assert(std::is_standard_layout<TapeArena>::value,
              "the JIT reads TapeArena by offset");
static_assert(std::is_standard_layout<IrFrame>::value,
              "the JIT reads IrFrame by offset");

// The CallKernel and Rng ops of `m`. Each has a KernelCtx of its own in
// IrFrame::ctxs, after the one per KernelSite, in op order.
size_t kernel_call_ops(const Module& m);

}  // namespace ir
}  // namespace stanli

#endif
