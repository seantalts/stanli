// StanLIR interpreter, SiteStorage, InterpRunner, and JIT direct-call
// descriptors and C trampoline declarations.
#ifndef STANLI_STANLIR_INTERP_HPP
#define STANLI_STANLIR_INTERP_HPP

#include <stanli/stanli_jit.h>
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_frame.hpp>
#include <stanli/stanlir_module.hpp>
#include <stanli/stanlir_udf.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

struct CallbackArgLayout;

// Runs a function of `m` on `frame`: 0, or 1 with frame.exception set.
int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept;
// Runs op `oi` alone (a control op with its regions), as function fn_idx's
// interpreter would, on `frame`: the compile-time evaluation of single ops.
// Returns 0, or 1 with frame.exception set.
int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept;
// Deep-copies src[0..n) -> dst[0..n) with snapshot-before-write ownership
// semantics matching DirectEval::assign_values() (for dynamic kDyn transfers).
// Returns 0, or 1 with frame.exception set.
int32_t interpret_assign_values(const Module& m, uint32_t fn_idx,
                                IrFrame& frame, const ValueId* src,
                                const ValueId* dst, size_t n,
                                bool parallel) noexcept;

class JitRunner;

// The native forward and reverse entries of an AD pair, for a caller that
// runs them many times (a solver callback's Jacobian) without
// JitRunner::run's per-call entry search and fork check
// (JitRunner::direct). Each entry takes the frame and `base` and returns
// what JitRunner::run returns.
using JacobianIo = stanli_jit_jacobian_io;
struct JitDirect {
  using EntryFn = int32_t (*)(IrFrame* frame, const void* base);
  using JacobianFn = int32_t (*)(IrFrame* frame, const void* base,
                                 const JacobianIo* io);
  // The JIT's installation (cppjit::ExecMem) that fwd and bwd point into.
  const void* exec = nullptr;
  EntryFn fwd = nullptr;
  EntryFn bwd = nullptr;
  // The plain (values-only) entry when compiled in the same installation.
  EntryFn plain = nullptr;
  // The pair's Jacobian entry (STANLI_JIT_ENTRY_JACOBIAN), when compiled.
  JacobianFn jac = nullptr;
  const void* base = nullptr;
  explicit operator bool() const { return fwd != nullptr; }
};

// Offset and length of one parameter or result cell in vals_ / adj_.
struct CellAt {
  int64_t off;
  int64_t len;
};

// Opaque handle for steady-state native solver callback evaluation, hoisted
// once per solve. Every call checks the owning runner's data binding and JIT
// fork epoch, returning false when stale so the caller falls back safely.
struct FastCallbackFn {
  using ValuesFn = bool (*)(void* ctx, const double* const* inputs,
                            size_t n_inputs, double* out);
  using JacFn = bool (*)(void* ctx, const JacobianIo& io);
  using VjpFn = bool (*)(void* ctx, const double* const* inputs,
                         const double* seeds, double* grad, bool reuse_fwd);
  ValuesFn values_fn = nullptr;
  JacFn jac_fn = nullptr;
  VjpFn vjp_fn = nullptr;
  void* ctx = nullptr;

  bool has_values() const noexcept { return values_fn != nullptr; }
  bool has_jac() const noexcept { return jac_fn != nullptr; }
  bool has_vjp() const noexcept { return vjp_fn != nullptr; }
  explicit operator bool() const noexcept {
    return values_fn != nullptr || jac_fn != nullptr || vjp_fn != nullptr;
  }
};

// Direct function-pointer fast path for steady-state native gradient
// evaluation on a bound runner. Returns:
//   0  success (*lp_out and grad_out[0..n_params-1] written; negated by fn_neg)
//   1  model threw an exception (stored in frame.exception; caller must call
//      rethrow_failure() and must not re-run the model)
//  -1  fast path stale (e.g., fork epoch changed or data rebound; caller falls
//      back to the normal gradient path).
struct FastGradFn {
  using Fn = int32_t (*)(void* ctx, const double* q, double* lp_out,
                         double* grad_out) noexcept;
  Fn fn = nullptr;
  Fn fn_neg = nullptr;
  void* ctx = nullptr;
  explicit operator bool() const noexcept { return fn != nullptr; }
};

// Owns one IrFrame and runs the functions of an AD pair (and, optionally,
// the plain log density and a write_array function) on it.
//
// The kernel contexts and states of a module's sites, which every frame
// that runs the module's functions needs. InterpRunner owns one, and so
// does the passes' evaluator, which runs single ops of High-stage IR.
// Per-frame scratch owned by SiteStorage for C++ JIT block loops.
struct FrameOpCache {
  FrameOpCache() = default;
  FrameOpCache(const FrameOpCache&) = delete;
  FrameOpCache& operator=(const FrameOpCache&) = delete;
  ~FrameOpCache() = default;
  // 64-byte-aligned tile scratch for C++ JIT FOR_BLOCK loops (h_block_bank).
  // Owned per frame rather than thread_local to avoid non-trivial TLS
  // destructors in Windows MinGW-w64 static-posix DLLs.
  std::unique_ptr<double[]> block_bank_raw;
  double* block_bank = nullptr;
  int64_t block_bank_cap = 0;
};

// Per-site LIFO pool of KernelState instances for stateful kernels called
// inside loops with reverse sweeps. Slots stay allocated across evaluations
// for reuse and are reset to top = cursor = 0 on prepare() / unwind.
struct KernelStateStack {
  std::vector<std::unique_ptr<KernelState>> pool;
  int64_t top = 0;
  int64_t cursor = 0;

  KernelState* acquire_push_slot(const KernelSite& site) {
    if (top < 0) [[unlikely]]
      throw std::logic_error("StanLIR: kernel state stack corrupted");
    if ((size_t)top >= pool.size()) {
      std::unique_ptr<KernelState> state(site.make_state(kernel_shape(site)));
      pool.push_back(std::move(state));
    }
    return pool[(size_t)top].get();
  }

  void commit_push() noexcept { ++top; }

  KernelState* pop(bool read) {
    int64_t& pos = read ? cursor : top;
    if (pos < 1) [[unlikely]]
      throw std::logic_error("StanLIR: kernel state stack underflow");
    return pool[(size_t)--pos].get();
  }

  void reset() noexcept {
    for (int64_t i = 0; i < top; ++i)
      if (pool[(size_t)i]) pool[(size_t)i]->discard_pending();
    top = cursor = 0;
  }
  void rewind_cursor() noexcept { cursor = top; }
};

class SiteStorage {
 public:
  explicit SiteStorage(const Module& m);
  SiteStorage(const SiteStorage&) = delete;
  SiteStorage& operator=(const SiteStorage&) = delete;
  // Points `frame` at this storage and at the module's pool, data and
  // EvalState `eval`.
  void bind(const Module& m, IrFrame& frame, EvalState& eval);
  // Empties every per-site state stack while retaining pooled instances.
  void reset_state_stacks() noexcept;
  // Rewinds every per-site state stack read cursor for a multi-sweep backward.
  void rewind_state_stacks() noexcept;
  size_t dyn_pool_bytes() const noexcept { return dyn_pool_.bytes_allocated(); }
  size_t dyn_pool_slots() const noexcept { return dyn_pool_.slot_count(); }

 private:
  std::vector<KernelCtx> ctxs_;
  std::vector<std::unique_ptr<KernelState>> states_;
  std::vector<KernelState*> state_ptrs_;
  std::vector<KernelStateStack> state_stacks_;
  ScratchArena scratch_;
  DynStoragePool dyn_pool_;
  FrameOpCache op_cache_;
};

// Zeroes dst[0, n). Small models' adjoint arrays hold a few doubles, and
// clang turns a loop of zero stores into a call to bzero, so up to 15
// doubles are zeroed by memsets of fixed size, each of which compiles to
// stores. InterpRunner uses it to clear adjoints before each gradient.
inline void zero_values(double* dst, size_t n) {
  if (n >= 16) {
    std::memset(dst, 0, n * sizeof(double));
    return;
  }
  for (size_t chunk = 8; chunk > 1; chunk /= 2) {
    if (n & chunk) {
      std::memset(dst, 0, chunk * sizeof(double));
      dst += chunk;
    }
  }
  if (n & 1) *dst = 0.0;
}

// Runs a module at IrStage::Core; the constructor verifies the stage.
class InterpRunner {
 public:
  InterpRunner(const Module& m, AdResult ad, uint32_t logprob_fn = kNone,
               uint32_t wa_fn = kNone);
  InterpRunner(const InterpRunner&) = delete;
  InterpRunner& operator=(const InterpRunner&) = delete;

  void set_data(const double* data) {
    if (data != frame_.data) frame_.ctx_bound = 0;
    frame_.data = data;
    eval_.data_rebound =
        data != (m_.data_pool.empty() ? nullptr : m_.data_pool.data());
  }
  void set_print_sink(std::string* sink) { frame_.print_sink = sink; }

  // LogProb: the Fwd, recording the tape; returns lp.
  double forward(const double* params);
  // The gradient of lp. Needs a forward since the last backward unless the
  // pair is multi-sweep.
  void backward(double* grad);
  // Joint LogProb + gradient in one shot (uses ad_.fwdbwd_fn when present,
  // otherwise runs forward + reverse).
  double gradient(const double* params, double lp_adj, double* grad);
  // Serial chunk gradient fast path (requires ad_.fwdbwd_fn != kNone):
  // when `reload_all` is false, copies only the first two scalar inputs
  // (lo, hi) into vals_ instead of all parameters (caller keeps the rest
  // unchanged since the previous call on this runner). Adds each parameter
  // cell's adjoint directly into `dst_ptrs[i]` (+=) when non-null.
  // Returns false (without running) if the program is not joint FwdBwd or
  // the prefix shape does not match.
  bool gradient_chunk_add(const double* params, bool reload_all,
                          bool skip_prefix, double* const* dst_ptrs,
                          size_t n_dsts, double* lp_out,
                          bool* prefix_clean_out);
  // Parameter cell lengths in parameter order (used to validate direct
  // chunk accumulation bindings once at state construction).
  std::vector<int64_t> param_lengths() const;
  // Dynamic container home-buffer pool telemetry (for lifetime/RSS tests).
  size_t dyn_pool_bytes() const noexcept { return sites_.dyn_pool_bytes(); }
  size_t dyn_pool_slots() const noexcept { return sites_.dyn_pool_slots(); }
  // log_prob<double>: the plain function, values only.
  double forward_double(const double* params, WaRng* rng = nullptr);
  void write_array(const double* params, double* out, WaRng* rng = nullptr);
  // A callback: results of the Fwd, then one vector-Jacobian product per
  // seed. Multi-sweep pairs allow any number of backward sweeps.
  void callback_forward(const double* params, double* results);
  void callback_backward(const double* seeds, double* grad);
  // Dynamic-container callback variants (used only when callback.dyn_args is
  // non-empty; zero overhead on the static path above).
  void callback_values_dyn(const double* params, const double* dyn_hdr,
                           const double* dyn_theta, int64_t dyn_theta_len,
                           const std::vector<CallbackArgLayout>& dyn_args,
                           double* results);
  void callback_forward_dyn(const double* params, const double* dyn_hdr,
                            const double* dyn_theta, int64_t dyn_theta_len,
                            const std::vector<CallbackArgLayout>& dyn_args,
                            double* results);
  void callback_backward_dyn(const double* seeds, double* grad,
                             double* dyn_theta_grad, const double* dyn_hdr,
                             int64_t dyn_theta_len,
                             const std::vector<CallbackArgLayout>& dyn_args);
  // callback_forward on io.inputs, then the Jacobian rows, written where
  // `io` says: row r from one reverse sweep with result element r's
  // adjoint 1 and every other cell that the sweep can touch 0
  // (touched_adjoint_ranges), which gives the bits of callback_backward
  // seeded with that element. A single-sweep pair allows one result
  // element. Native code runs it through the pair's Jacobian entry when
  // there is one.
  void callback_jacobian(const JacobianIo& io);
  // One reverse sweep seeded with `seeds` on the results (null: zero) and
  // `lp_adj` on the accumulated target; writes the parameter gradient.
  void reverse(const double* seeds, double lp_adj, double* grad);
  // The same sweep with each parameter's adjoint cell starting from
  // grad's value instead of zero; grad receives the totals.
  void reverse_continue(const double* seeds, double lp_adj, double* grad);
  // The results that the last forward of the AD pair (or write_array) left.
  void read_results(uint32_t fn, double* out) const;
  uint32_t fwd_fn() const {
    return ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn : ad_.fwd_fn;
  }

  IrFrame& frame() { return frame_; }
  const EvalState& eval_state() const { return eval_; }
  // The chain's reduce_sum team, which an OP_REDUCE_SUM site runs its
  // children on (null: the calling thread alone).
  void set_reduce_context(ReduceExecutionContext* context) {
    eval_.reduce = context;
  }
  // Runs every function through `code` from now on: its generated code
  // where it has an entry, the interpreter otherwise. Both give the same
  // bits. `code` must have been compiled from this runner's module; null
  // goes back to the interpreter.
  void set_jit(std::shared_ptr<const JitRunner> code);
  // Runs the plain function (forward_double) through `code`, which was
  // compiled for it alone, instead of set_jit's code.
  void set_values_jit(std::shared_ptr<const JitRunner> code);
  const JitRunner* jit() const { return jit_ ? jit_.get() : values_jit_.get(); }
  // set_jit's code alone, which runs the gradient; null until there is some.
  const JitRunner* gradient_jit() const { return jit_.get(); }
  // Direct function-pointer fast path for steady-state native gradient
  // evaluation. Empty when unavailable (interpreter, stateful kernel stacks,
  // or no current native direct entries).
  FastGradFn fast_grad() const noexcept;
  // Direct function-pointer fast path for steady-state native solver callback
  // evaluation, hoisted once per solve. Empty when unavailable (interpreter,
  // stateful kernel stacks, stale fork epoch, or rebound data).
  FastCallbackFn fast_callback() const noexcept;
  // Rethrows frame.exception after a FastGradFn or FastCallbackFn call
  // returned 1.
  [[noreturn]] void rethrow_failure() { throw_failure(); }
  int64_t n_params() const;
  int64_t n_results() const;

 private:
  void prepare(int32_t mode, bool values_only);
  // The part of prepare outside the frame's tape, lp and mode, which the
  // Jacobian entry sets itself.
  void prepare_eval(int32_t mode, bool values_only);
  void load_params(const Function& fn, const double* params);
  // Fills the Args' slots of prefill_ when frame_.data is the module's
  // data, and records which data they hold (see Prefill).
  void fill_args();
  void run_or_throw(uint32_t fn);
  void run_backward(const double* seeds, double lp_adj, double* grad,
                    bool continue_params = false);
  void update_fast_grad();
  void update_fast_callback();
  [[noreturn]] void throw_failure();
#ifdef STANLI_HAVE_POISON_SCRATCH
  void poison_working_vals() noexcept;
  void poison_all_adj() noexcept;
#endif

  struct FreeDeleter {
    void operator()(void* p) const noexcept { std::free(p); }
  };

  const Module& m_;
  AdResult ad_;
  uint32_t lp_fn_;
  uint32_t wa_fn_;
  bool wa_has_dyn_ = false;
  // Allocated with std::calloc so dead tail roots stay on untouched demand-zero
  // pages until written (avoids faulting/zeroing unused value slots).
  std::unique_ptr<double[], FreeDeleter> vals_;
  size_t n_vals_ = 0;
  std::vector<double> adj_;
#ifdef STANLI_HAVE_POISON_SCRATCH
  // Non-prefilled [begin, end) double ranges of vals_ poisoned before every
  // forward/joint/values/write_array eval. Empty when poisoning is disabled.
  std::vector<std::pair<int64_t, int64_t>> poison_vals_ranges_;
  int64_t n_total_params_ = 0;
#endif
  // The adjoint cells that a reverse sweep zeroes before it starts: the
  // sweep function's n_adj_entry, or all of adj_.
  int64_t adj_zero_ = 0;
  int64_t az_prefix_ = 0;
  bool prefix_covered_by_params_ = false;
  // Parameters saved by forward() on a joint FwdBwd runner for legacy
  // forward()+reverse() callers.
  std::vector<double> last_params_;
  // Per parameter and per result of the forward function, in order: its
  // adjoint cell's offset in adj_ (-1 for none) and its length.
  std::vector<CellAt> param_cells_, result_cells_;
  // The same for the values of the forward function's parameters and
  // results: their offsets in vals_.
  std::vector<CellAt> param_vals_, result_vals_;
  // Value offsets for the plain function (lp_fn_ when distinct from fwd).
  std::vector<CellAt> plain_param_vals_, plain_result_vals_;
  SiteStorage sites_;
  EvalState eval_;
  UdfActivationPool udf_pool_;
  IrFrame frame_;
  std::shared_ptr<const JitRunner> jit_;
  std::shared_ptr<const JitRunner> values_jit_;
  // jit_'s entries for the AD pair, which forward, the reverse sweeps and
  // callback_jacobian call directly; empty without native code for both
  // functions.
  JitDirect direct_;
  // The cells that callback_jacobian zeroes before each sweep, computed at
  // its first call.
  std::vector<AdjRange> jac_zero_;
  bool jac_zero_ready_ = false;
  // The Const and Arg outputs that vals_ holds from construction on, whose
  // ops the interpreter skips (stanlir_interp.cpp); null for none.
  struct Prefill;
  std::shared_ptr<Prefill> prefill_;
  // Lazily compiled flat bytecode per function (stanlir_interp.cpp).
  struct VmCache;
  std::shared_ptr<VmCache> vm_cache_;
  // Pre-validated state for fast_grad() (stanlir_interp.cpp). Allocated at
  // most once and updated in place so borrowed FastGradFn::ctx pointers never
  // dangle across set_jit() or fork recovery.
  struct FastGradState;
  std::shared_ptr<FastGradState> fast_grad_;
  // Pre-validated state for fast_callback() (stanlir_interp.cpp). Allocated
  // at most once and updated in place so hoisted FastCallbackFn::ctx pointers
  // never dangle across set_jit() or fork recovery.
  struct FastCallbackState;
  std::shared_ptr<FastCallbackState> fast_cb_;
};

}  // namespace ir
}  // namespace stanli

// The kernel trampoline shared by the interpreter and generated code. It
// does not throw: a C++ exception is stored in frame->exception and 1 is
// returned.
extern "C" int32_t stanli_ir_call(stanli::KernelCtx* ctx,
                                  stanli::ir::KernelFn fn,
                                  stanli::ir::IrFrame* frame) noexcept;
// STANLI_JIT_FN_COUNT callouts, indexed by stanli_jit_fn_id.
extern "C" const void* const* stanli_jit_default_fns() noexcept;

#endif
