// StanLIR: a structured, region-based IR for one model function, and its
// compile-time reverse-mode AD.
//
// A Module holds every function of a model in one value space. A value is an
// SSA name with a static Type; it lives in a slot of IrFrame::vals (integers
// and booleans are stored exactly, as doubles). Control flow is structured:
// For, While and If own regions, a region ends with Yield, and loop-carried
// values are region arguments. build_reverse_ad turns one function into a
// Fwd function (the same program plus explicit tape pushes) and a Bwd
// function (explicit tape pops and adjoint updates). The interpreter here and
// the native code generator (stanli_jit.h) both run exactly that post-AD IR.
//
// Indices in the IR are 0-based; the front end subtracts Stan's 1. Matrices
// are column-major (Type::layout 0), as in Stan and Eigen.
#ifndef STANLI_STANLIR_HPP
#define STANLI_STANLIR_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_ops.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

inline constexpr uint32_t kNone = UINT32_MAX;

// x as an integer of type T when T holds the same number (for a floating x:
// a whole, finite number in T's range); nothing otherwise. A wider value
// is narrowed through this, or .value() where it cannot fail.
template <typename T, typename F>
std::optional<T> narrow(F x) {
  static_assert(std::is_integral_v<T> && std::is_arithmetic_v<F>);
  if constexpr (std::is_floating_point_v<F>) {
    // Both ends of T's range are powers of two, exact in F.
    const F top = std::ldexp(F(1), std::numeric_limits<T>::digits);
    const F bottom = std::is_signed_v<T> ? -top : F(0);
    if (!(x >= bottom && x < top) || x != std::trunc(x)) return std::nullopt;
    return static_cast<T>(x);
  } else {
    const T y = static_cast<T>(x);
    if (static_cast<F>(y) != x || (y < T{}) != (x < F{})) return std::nullopt;
    return y;
  }
}

// Kernel scratch on the tape starts on a multiple of this many doubles
// (64 bytes).
inline constexpr int64_t kScratchAlignment = 8;

using KernelFn = void (*)(KernelCtx&);

enum class Elem : uint8_t { F64, I32, I1 };

// kStaticVar is the caller's static type (a Stan var, from MIR); no pass
// changes it, and it decides overload-dependent rules such as the fmax tie
// law. kNeedsAdjoint is computed by compute_activity and only prunes
// pullbacks.
enum TypeFlags : uint8_t {
  kNoTypeFlags = 0,
  kStaticVar = 1u << 0,
  kNeedsAdjoint = 1u << 1,
  kData = 1u << 2,
};

struct Type {
  Elem elem = Elem::F64;
  uint8_t rank = 0;   // 0..4
  uint8_t flags = 0;  // TypeFlags
  // Static extent, or the proved capacity of a live extent (which is then an
  // op operand, not part of the type).
  std::array<int32_t, 4> dims{{1, 1, 1, 1}};

  int64_t size() const {
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) n *= dims[(size_t)k];
    return n;
  }
  bool has(uint8_t f) const { return (flags & f) != 0; }

  static Type scalar(Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    return t;
  }
  static Type vec(int32_t n, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 1;
    t.dims[0] = n;
    return t;
  }
  static Type mat(int32_t rows, int32_t cols, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 2;
    t.dims[0] = rows;
    t.dims[1] = cols;
    return t;
  }
};
static_assert(sizeof(Type) == 20, "Type must remain compact (20 bytes)");

struct ValueId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(ValueId o) const { return v == o.v; }
  constexpr bool operator!=(ValueId o) const { return v != o.v; }
};

struct OpId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(OpId o) const { return v == o.v; }
  constexpr bool operator!=(OpId o) const { return v != o.v; }
  constexpr bool operator<(OpId o) const { return v < o.v; }
};

struct RegionId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(RegionId o) const { return v == o.v; }
  constexpr bool operator!=(RegionId o) const { return v != o.v; }
  constexpr bool operator<(RegionId o) const { return v < o.v; }
};

struct FuncId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(FuncId o) const { return v == o.v; }
  constexpr bool operator!=(FuncId o) const { return v != o.v; }
  constexpr bool operator<(FuncId o) const { return v < o.v; }
};

struct SiteId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(SiteId o) const { return v == o.v; }
  constexpr bool operator!=(SiteId o) const { return v != o.v; }
  constexpr bool operator<(SiteId o) const { return v < o.v; }
};

// OpKind, UnaryOp, BinaryOp, TernaryOp, CmpOp, ReduceOp, CastOp, KernelCall,
// AdjMode, ForLaw, OpFlags, kOpTraits, shared law/aux/threshold constants,
// and what each sub-op's pullback reads and writes (unary_reads,
// unary_has_pullback, binary_reads, adj_supports_overwrite and so on) are
// defined in stanlir_ops.hpp.

struct Op {
  OpKind kind = OpKind::Const;
  uint16_t sub = 0;
  uint8_t law = 0;
  uint8_t flags = 0;
  uint16_t n_in = 0;
  uint16_t n_out = 0;
  uint16_t n_regions = 0;
  uint32_t first_in = 0;   // in Module::operands
  uint32_t first_out = 0;  // in Module::operands
  uint32_t first_region = 0;
  uint32_t aux = 0;

  constexpr RegionId region_id(int k) const {
    return RegionId{first_region + static_cast<uint32_t>(k)};
  }
  constexpr SiteId site_id() const { return SiteId{aux}; }
};
static_assert(std::is_trivially_copyable_v<Op>,
              "Op is returned by value from Module::op(OpId)");

// Whether operand k of an AdjAccum in `mode`, with the op's aux and law, is
// a cell that it adds to: a rule's inactive operands have none.
inline bool adj_writes(AdjMode mode, uint32_t aux, uint8_t law, int k) {
  switch (mode) {
    case AdjMode::BinaryRule:
      return k < 2 && ((aux >> (16 + k)) & 1u);
    case AdjMode::TernaryRule:
      return k < 3 && ((aux >> (16 + k)) & 1u);
    case AdjMode::DotRule:
      return k < 2 && ((law >> k) & 1u);
    case AdjMode::Whole:
    case AdjMode::Assign:
    case AdjMode::Index:
    case AdjMode::Slice:
    case AdjMode::Scatter:
    case AdjMode::GatherFrom:
    case AdjMode::InsertPull:
    case AdjMode::Lp:
    case AdjMode::SelectRoute:
    case AdjMode::UnaryRule:
    case AdjMode::ReduceRule:
    case AdjMode::Count_:
      return k == 0;
  }
  return k == 0;
}
inline bool adj_writes(const Op& op, int k) {
  return adj_writes((AdjMode)op.sub, op.aux, op.law, k);
}

struct Region {
  std::vector<ValueId> args;
  std::vector<OpId> ops;
};

enum class FunctionRole : uint8_t {
  LogProb,
  LogProbDouble,
  WriteArray,
  Callback,
  Fwd,
  Bwd,
  FwdBwd
};

inline bool is_post_ad_role(FunctionRole role) noexcept {
  return role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
         role == FunctionRole::FwdBwd;
}

inline bool is_backward_kernel_call(uint16_t sub) {
  const KernelCall call = static_cast<KernelCall>(sub);
  return call == KernelCall::BackwardPop || call == KernelCall::BackwardRead ||
         call == KernelCall::DensityBackwardPop ||
         call == KernelCall::DensityBackwardRead;
}

// Whether an AdjAccum op may store its result in full (kAdjOverwrite).
inline bool adj_accum_supports_overwrite(const Op& op) {
  return op.kind == OpKind::AdjAccum &&
         adj_supports_overwrite(static_cast<AdjMode>(op.sub), op.aux);
}

// Decoded adjoint-cell effects of one IR op (reads, writes, implicit
// compensation-cell reads, and full-cell overwrite coverage). Shared by
// pass_optimize_adj_zeroing (stanlir_ad.cpp) and the verifier
// (stanlir_verify.cpp) so write-coverage rules cannot diverge.
struct AdjOpEffects {
  struct Write {
    uint32_t cell = kNone;
    int64_t written_len = 0;  // actual element count written by this op
  };
  std::vector<uint32_t> reads;
  std::vector<Write> writes;
  // True when the op can validly overwrite every written cell in full:
  // !kCompensated, non-empty distinct full-cell writes, supported opcode/mode,
  // and full operand/seed/broadcast/density-primal write coverage.
  bool can_overwrite = false;
  // True when the op overwrites unconditionally without kAdjOverwrite
  // (whole-cell AdjZero, AdjZero kAdjZeroPrefix, or AdjAccum.Assign).
  bool unconditional_overwrite = false;
  // For AdjZero(kAdjZeroPrefix): prefix element count [0, prefix_zero_len).
  int64_t prefix_zero_len = -1;
};

struct Module;
struct Function;

std::vector<int64_t> compute_adj_cell_lengths(const Module& m,
                                              const Function& f);

AdjOpEffects decode_adj_op_effects(const Module& m, const Function& f,
                                   const std::vector<int64_t>& cell_len,
                                   const Op& op);

// Whether operand k of `op` names a value only to identify its adjoint cell
// (never as a runtime value, and never to be remapped by CSE/copy-prop).
inline bool is_cell_operand(const Op& op, int k) {
  if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead) return k == 0;
  if (op.kind == OpKind::AdjAccum) {
    switch (static_cast<AdjMode>(op.sub)) {
      case AdjMode::InsertPull:
        return k == 0 || k == 1;
      case AdjMode::BinaryRule:
      case AdjMode::DotRule:
        return k < 2;
      case AdjMode::TernaryRule:
        return k < 3;
      case AdjMode::Whole:
      case AdjMode::Assign:
      case AdjMode::Index:
      case AdjMode::Slice:
      case AdjMode::Scatter:
      case AdjMode::GatherFrom:
      case AdjMode::Lp:
      case AdjMode::SelectRoute:
      case AdjMode::UnaryRule:
      case AdjMode::ReduceRule:
      case AdjMode::Count_:
        return k == 0;
    }
    return k == 0;
  }
  if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub)) {
    const int n = static_cast<int>(op.law);
    if (op.n_in < 2 * n || (op.n_in - 2 * n) % 2 != 0) return false;
    const int m_out = (static_cast<int>(op.n_in) - 2 * n) / 2;
    return k < n || (k >= 2 * n && k < 2 * n + m_out);
  }
  return false;
}

// Whether the reverse AD folds compensated (kCompensated) the adjoints that
// a value of `size` elements, defined in a function of `role`, receives
// from `terms` trips of the For loops that it is outside of (-1: a count
// that preparation does not know); `in_loop`: it is defined inside a loop.
// A cell of several elements spreads the terms over its elements, and its
// compensation is zeroed and flushed once per trip of the loops that it is
// defined in. LICM moves an active value out of a loop only when this holds.
inline bool folds_compensated(FunctionRole role, int64_t terms, int64_t size,
                              bool in_loop) {
  // A callback (an ODE right-hand side, an algebraic system) runs its
  // loops over a few state elements, many times per gradient: its sums
  // stay sequential, the rule's cost without its accuracy.
  if (role == FunctionRole::Callback) return false;
  size = std::max<int64_t>(1, size);
  return terms >= 0 ? terms >= kFoldMinTerms * size : size == 1 || !in_loop;
}

struct Function {
  RegionId body;
  std::vector<ValueId> params;
  std::vector<ValueId> results;
  FunctionRole role = FunctionRole::LogProb;
  bool multi_sweep = false;
  // Per parameter: 0 when the caller holds it as data (an island live-in
  // that no parameter reaches yet). Such a parameter keeps its kStaticVar
  // (overloads and laws stay those of its MIR type) but gets no adjoint.
  // Empty means every parameter is active.
  std::vector<uint8_t> param_active;
  // Adjoint cells (Fwd and Bwd of one AD pair carry the same map). Values in
  // one class share a cell; kNone has none.
  uint32_t n_adj_cells = 0;
  std::vector<uint32_t> val_to_adj_cell;
  std::vector<int64_t> adj_cell_offset;
  int64_t n_adj = 0;
  // Prefix [0, n_adj_entry) of the adjoint array zeroed before a reverse
  // sweep; cells at [n_adj_entry, n_adj) are initialized before use either by
  // a deferred AdjZero(kAdjZeroPrefix), by full-cell overwriting writes
  // (AdjAccum.Assign / kAdjOverwrite / whole-cell AdjZero), or lazily when
  // their owning nested region (If, For, While) runs. For joint FwdBwd
  // functions with deferred prefix zeroing, n_adj_entry == 0 so entry zeroes
  // nothing and an in-body AdjZero(kAdjZeroPrefix) zeroes the prefix right
  // before the backward phase. -1 means all n_adj elements are zeroed at entry.
  int64_t n_adj_entry = -1;
  // Per adjoint cell: the cell that holds the compensation of the additions
  // that kCompensated ops make to it, or kNone (empty: none has one).
  std::vector<uint32_t> comp_cell;
};

using MakeStateFn = KernelState* (*)(const KernelShape&);

// One CallKernel's kernel and its fixed contract.
struct KernelSite {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  bool unit_seed = false;
  uint8_t n_in = 0;
  KernelFn forward = nullptr;
  KernelFn backward = nullptr;
  BackwardPrimalReadFn primal_reads = nullptr;
  AdjOverwriteFn adj_overwrite = nullptr;
  int64_t scratch_len = 0;
  std::vector<int32_t> idata;
  std::shared_ptr<const void> udata;
  bool stateful = false;
  bool may_throw = true;
  // Used when primal_reads is null: bits 0..5 inputs, bits 6..7 outputs.
  uint8_t primal_read_mask = 0xFF;
  // The inputs that may receive an adjoint (the graph op's
  // input_adjoint_mask). Activity does not flow through the others, and the
  // Bwd passes them no adjoint buffer, so an integer or data slot of an
  // active kernel stays without a derivative.
  uint8_t adjoint_mask = 0x3F;
  // Kernel::make_state for a stateful kernel, and the bound lengths it is
  // sized from. Every runner creates its own state per site.
  MakeStateFn make_state = nullptr;
  std::array<int64_t, 6> in_len{};
  int64_t out_len = 0;
  // A cheap, deterministic forward without a pullback (a read of an
  // immutable table). The Bwd may run it again from the same operands
  // instead of saving its result on the tape.
  bool rematerializable = false;
  // True when a stateful site appears inside a repeated region with a reverse
  // sweep: ForwardSaveScratch pushes a pooled per-trip KernelState and
  // BackwardPop / BackwardRead pops or reads it in LIFO order. Non-loop
  // stateful sites stay false and use the single slot in SiteStorage::states_.
  bool state_stack = false;
  // The engines may call forward and backward directly, without the
  // stanli_ir_call trampoline that catches exceptions: both are noexcept
  // and allocate nothing, and they read only the context's inputs, output,
  // idata and input adjoints. C++ exceptions must never unwind through
  // generated code, so a site sets this only when its kernels are proved
  // never to throw, not merely when may_throw is false (which a kernel
  // that can raise std::bad_alloc also has). See calls_directly.
  bool noexcept_call = false;
};

// Whether the engines call `s`'s kernels directly (KernelSite::noexcept_call
// and none of the context fields that a direct call leaves unset).
inline bool calls_directly(const KernelSite& s) {
  return s.noexcept_call && !s.may_throw && !s.stateful && !s.make_state &&
         s.scratch_len == 0 && !s.udata;
}

// The shape that Kernel::scratch_size and make_state size a site's call
// from, with `unit_seed` in place of KernelSite::unit_seed: a pass may size
// the scratch for the mark before it sets the mark on the site. Throws
// std::invalid_argument when n_in is above KernelShape::kMaxInputs.
inline KernelShape kernel_shape(const KernelSite& s, bool unit_seed) {
  if (s.n_in > KernelShape::kMaxInputs)
    throw std::invalid_argument("kernel_shape: too many kernel inputs (" +
                                std::to_string(s.n_in) + " > " +
                                std::to_string(KernelShape::kMaxInputs) + ")");
  KernelShape shape;
  shape.opcode = s.opcode;
  shape.variant = s.variant;
  shape.unit_seed = unit_seed ? 1 : 0;
  shape.n_in = s.n_in;
  for (int j = 0; j < s.n_in; ++j) shape.in_len[j] = s.in_len[(size_t)j];
  shape.out_len = s.out_len;
  shape.idata = s.idata.empty() ? nullptr : s.idata.data();
  shape.n_idata = (int64_t)s.idata.size();
  shape.udata = s.udata.get();
  return shape;
}

// The shape of a site's call as the site is marked, with
// KernelSite::unit_seed.
inline KernelShape kernel_shape(const KernelSite& s) {
  return kernel_shape(s, s.unit_seed);
}

// Whether `opcode` is a row of STANLI_SCALAR_UNARY_LIST (UnaryOp::Table).
bool is_table_unary(uint32_t opcode);

// How many blocks of trips the interpreter has run (kForBlock), process-wide.
uint64_t interp_block_runs();

// Whether a kForBlock loop body is eligible for 64-lane SIMD execution and
// chunk-64 reduction.
bool block_simd_eligible(const Module& m, const Function& fn,
                         uint32_t body_reg);

// Marks kForChunkReduce on eligible forward kForBlock loops in a standalone
// function (no AD partner). For gradient programs, ReverseAd marks
// kForChunkReduce jointly on matching plain/AD loop pairs. All engines
// (Interp, JIT SoA, JIT reg-fused) share the canonical 4xF64X2 chunk tree +
// cold !isfinite replay, so finite-sum cancellations (e.g. [DBL_MAX, DBL_MAX,
// -DBL_MAX] -> exact DBL_MAX) match bit-for-bit across all engines.
void mark_chunk_reduce_loops(Module& m, uint32_t fn_idx);

// The short log_sum_exp, of n <= kShortLogSumExp (stanlir_ops.hpp)
// elements x[0, n), and its pullback: short_lse.hpp states them, and the
// interpreter (reduce_value, reduce_pullback), its short-reduce kernels and
// OP_REDUCE_ROWS all compute them from there, so every engine gets the same
// bits. A longer log_sum_exp takes Stan Math's form.

// The Reduce op `op` with law `law` and aux `aux` over x[0, n), and its
// pullback with result y and seed t into c[0, n): the interpreter's own
// reduce_value and reduce_pullback, which OP_REDUCE_ROWS applies to each row.
double reduce_row_value(ReduceOp op, uint8_t law, uint32_t aux, const double* x,
                        int64_t n);
void reduce_row_pullback(ReduceOp op, const double* x, int64_t n, double y,
                         double t, double* c);
// Stan Math's log_sum_exp of x[0, n), except that a NaN element always gives
// NaN. Eigen's maxCoeff need not propagate a NaN (it can return an infinity
// found in another packet lane), and Stan Math then returns that infinity
// without looking at the other elements.
double log_sum_exp_value(const double* x, int64_t n);
// The law of a Max or Min Reduce over values without autodiff: a NaN
// element gives NaN. Law 0, for autodiff values, scans as Stan Math does a
// Matrix<var>: a NaN counts only as the first value.
inline constexpr uint8_t kExtremaPropagateNan = 1;

// max (maximum) or min of x[0, n), -inf or +inf when n == 0: the Reduce op's
// value, which the lowerer and the MIR interpreter also fold with. The scan
// keeps the first extremum with strict comparisons, so of +0 and -0 the
// first wins, and x[0] wins when it is a NaN. With `propagate_nan` any NaN
// element gives the first NaN: max([0, NaN, 2, 3]) is NaN, as Stan Math's
// Eigen reduction of a data vector propagates it, where the plain scan
// gives 3.
double extremum_value(const double* x, int64_t n, bool maximum,
                      bool propagate_nan);

// Specialized noexcept Core kernels for lowered Reduce and ReduceRule ops.
void reduce_short_lse_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_short_lse_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_sum_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_sum_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_max_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_min_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_extrema_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_generic_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_generic_bwd_kernel(KernelCtx& ctx) noexcept;

// log1m, log_sum_exp, log_diff_exp, multiply_log and log_mix by
// STANLI_JIT_SPECIAL_* id: the value, and the partials times t added to
// adj[0..2], as the interpreter and generated code compute them.
double special_value(uint32_t id, double a, double b, double c);
void special_pullback(uint32_t id, double a, double b, double c, double y,
                      double t, double* adj);

// OP_DOT's forward value for a[0, n) and b[0, n) and its variant (0 or
// kDotEigen); the kernel itself calls this function.
double dot_value(const double* __restrict a, const double* __restrict b,
                 int64_t n, uint32_t variant) noexcept;
// One side of OP_DOT's pullback, scattered into a run: c[k] += seed * x[k]
// for k in [0, n).
void dot_pullback(double* __restrict c, const double* __restrict x, int64_t n,
                  double seed) noexcept;

// A KernelSite bound to the registered kernel for `opcode` and sized for
// these input and output lengths (scratch, state, primal reads). Returns
// false when no kernel is registered.
bool bind_kernel_site(uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata,
                      std::shared_ptr<const void> udata, KernelSite* site);

struct Module {
  std::vector<Type> types;  // one per value
  std::vector<ValueId> operands;
  std::vector<Region> regions;
  std::vector<Function> functions;
  std::vector<double> pool;  // constants
  std::vector<KernelSite> sites;
  std::vector<std::string> messages;
  // Optional templates, by message index: when present (non-empty chunks),
  // the message renders its operands the way Stan prints them and Reject
  // throws the template's error class. `messages` then holds the plain text
  // with the values left out.
  std::vector<MessageSpec> message_specs;
  std::vector<int32_t> idata;
  std::vector<double> data_pool;  // default IrFrame::data
  // Filled by layout_values. Values that share storage (an in-place Insert)
  // have one offset.
  std::vector<uint32_t> storage_of;
  std::vector<int64_t> val_offset;
  int64_t n_vals = 0;

  // Ops are encapsulated and returned by value so callers can never hold a
  // dangling `const Op&` across `add_op(...)` reallocations.
  Op op(OpId id) const { return ops_[id.v]; }
  size_t num_ops() const { return ops_.size(); }
  OpId add_op(const Op& o) {
    const OpId id{static_cast<uint32_t>(ops_.size())};
    ops_.push_back(o);
    return id;
  }
  void replace_op(OpId id, const Op& o) { ops_[id.v] = o; }
  void truncate_ops(size_t n) { ops_.resize(n); }
  void reserve_ops(size_t n) { ops_.reserve(n); }
  void shrink_ops_to_fit() { ops_.shrink_to_fit(); }
  void set_op_flags(OpId id, uint8_t flags) { ops_[id.v].flags = flags; }
  void or_op_flags(OpId id, uint8_t flags) { ops_[id.v].flags |= flags; }
  void clear_op_flags(OpId id, uint8_t mask) { ops_[id.v].flags &= ~mask; }
  void set_op_law(OpId id, uint8_t law) { ops_[id.v].law = law; }
  void or_op_law(OpId id, uint8_t law) { ops_[id.v].law |= law; }
  void set_op_aux(OpId id, uint32_t aux) { ops_[id.v].aux = aux; }
  void set_op_inputs(OpId id, uint32_t first_in, uint16_t n_in) {
    ops_[id.v].first_in = first_in;
    ops_[id.v].n_in = n_in;
  }
  void set_op_outputs(OpId id, uint32_t first_out, uint16_t n_out) {
    ops_[id.v].first_out = first_out;
    ops_[id.v].n_out = n_out;
  }
  void set_op_region(OpId id, RegionId first_region, uint16_t n_regions) {
    ops_[id.v].first_region = first_region.v;
    ops_[id.v].n_regions = n_regions;
  }

  const Type& type(ValueId v) const { return types[v.v]; }
  ValueId in(const Op& op, int k) const {
    return operands[op.first_in + (uint32_t)k];
  }
  ValueId out(const Op& op, int k = 0) const {
    return operands[op.first_out + (uint32_t)k];
  }
  RegionId region_id(const Op& op, int k) const { return op.region_id(k); }
  const Region& region(RegionId r) const { return regions[r.v]; }
  Region& region(RegionId r) { return regions[r.v]; }
  const Region& region(const Op& op, int k) const {
    return regions[op.first_region + (uint32_t)k];
  }
  const Function& func(FuncId f) const { return functions[f.v]; }
  Function& func(FuncId f) { return functions[f.v]; }
  const KernelSite& site(SiteId s) const { return sites[s.v]; }
  KernelSite& site(SiteId s) { return sites[s.v]; }

 private:
  std::vector<Op> ops_;
};

// Primal inputs and outputs that a CallKernel's backward may read, given the
// op's actual input activity (`kNeedsAdjoint` and `s.adjoint_mask`). Works on
// both Forward CallKernel ops (inputs at 0..op.n_in-1) and Backward CallKernel
// ops (original inputs at 0..op.law-1), so ReverseAd::plan_values,
// ReverseAd::gen_kernel, and stanlir_verify share one contract.
inline BackwardPrimalReads eval_site_primal_reads(const KernelSite& s,
                                                  uint8_t in_active,
                                                  int n_fwd_in) {
  if (!s.primal_reads) {
    return BackwardPrimalReads{static_cast<uint8_t>(s.primal_read_mask & 0x3Fu),
                               static_cast<uint8_t>(s.primal_read_mask >> 6)};
  }
  return s.primal_reads(s.variant, in_active, n_fwd_in);
}

inline BackwardPrimalReads kernel_primal_reads(const Module& m, const Op& op,
                                               const KernelSite& s) {
  const int n_fwd_in = is_backward_kernel_call(op.sub)
                           ? static_cast<int>(op.law)
                           : static_cast<int>(op.n_in);
  uint8_t in_active = 0;
  for (int k = 0; k < n_fwd_in && k < op.n_in && k < 6; ++k) {
    const ValueId orig = m.in(op, k);
    if (orig.valid() && orig.v < m.types.size() &&
        m.type(orig).has(kNeedsAdjoint) && ((s.adjoint_mask >> k) & 1u) != 0) {
      in_active |= static_cast<uint8_t>(1u << k);
    }
  }
  return eval_site_primal_reads(s, in_active, n_fwd_in);
}

// Whether operand k of a post-AD op is an unread primal placeholder (emitted
// only to keep fixed operand positions, never read at runtime).
inline bool is_unused_primal_operand(const Module& m, const Op& op, int k) {
  if (op.kind == OpKind::AdjAccum) {
    switch (static_cast<AdjMode>(op.sub)) {
      case AdjMode::UnaryRule: {
        const uint8_t r = unary_reads(static_cast<UnaryOp>(op.aux & 0xFFFFu));
        return (k == 1 && !(r & kReadsA)) || (k == 2 && !(r & kReadsY));
      }
      case AdjMode::BinaryRule: {
        const auto bop = static_cast<BinaryOp>(op.aux & 0xFFFFu);
        if (bop == BinaryOp::Mul) {
          const bool act_a = ((op.aux >> 16) & 1u) != 0;
          const bool act_b = ((op.aux >> 17) & 1u) != 0;
          return (k == 2 && !act_b) || (k == 3 && !act_a) || k == 4;
        }
        const uint8_t r = binary_reads(bop);
        return (k == 2 && !(r & kReadsA)) || (k == 3 && !(r & kReadsB)) ||
               (k == 4 && !(r & kReadsY));
      }
      case AdjMode::TernaryRule: {
        const auto top = static_cast<TernaryOp>(op.aux & 0xFFFFu);
        if (top == TernaryOp::Fma) {
          const bool act_a = ((op.aux >> 16) & 1u) != 0;
          const bool act_b = ((op.aux >> 17) & 1u) != 0;
          return (k == 3 && !act_b) || (k == 4 && !act_a) || k == 5 || k == 6;
        }
        const uint8_t r = ternary_reads(top);
        return (k == 3 && !(r & kReadsA)) || (k == 4 && !(r & kReadsB)) ||
               (k == 5 && !(r & kReadsC)) || (k == 6 && !(r & kReadsY));
      }
      case AdjMode::ReduceRule: {
        const uint8_t r = reduce_reads(static_cast<ReduceOp>(op.aux));
        return (k == 1 && !(r & kReadsA)) || (k == 2 && !(r & kReadsY));
      }
      case AdjMode::DotRule:
        return (k == 2 && !(op.law & 2u)) || (k == 4 && !(op.law & 1u));
      case AdjMode::Whole:
      case AdjMode::Assign:
      case AdjMode::Index:
      case AdjMode::Slice:
      case AdjMode::Scatter:
      case AdjMode::GatherFrom:
      case AdjMode::InsertPull:
      case AdjMode::Lp:
      case AdjMode::SelectRoute:
      case AdjMode::Count_:
        return false;
    }
    return false;
  }
  if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub) &&
      op.aux < m.sites.size()) {
    const int n = static_cast<int>(op.law);
    if (op.n_in < 2 * n || (op.n_in - 2 * n) % 2 != 0) return false;
    const int m_out = (static_cast<int>(op.n_in) - 2 * n) / 2;
    const KernelSite& s = m.sites[op.aux];
    const BackwardPrimalReads r = kernel_primal_reads(m, op, s);
    if (k >= n && k < 2 * n) return ((r.input_mask >> (k - n)) & 1u) == 0;
    if (k >= 2 * n + m_out && k < 2 * n + 2 * m_out)
      return ((r.output_mask >> (k - 2 * n - m_out)) & 1u) == 0;
  }
  return false;
}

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
};

static_assert(std::is_standard_layout<TapeArena>::value,
              "the JIT reads TapeArena by offset");
static_assert(std::is_standard_layout<IrFrame>::value,
              "the JIT reads IrFrame by offset");

// The CallKernel and Rng ops of `m`. Each has a KernelCtx of its own in
// IrFrame::ctxs, after the one per KernelSite, in op order.
size_t kernel_call_ops(const Module& m);

// ---------------------------------------------------------------------------
// Construction

class Builder {
 public:
  explicit Builder(Module& m) : m_(m) {}
  Module& module() { return m_; }

  // Starts a function and makes its body the current region.
  uint32_t begin_function(FunctionRole role);
  // A parameter. `static_var` says whether the MIR type is a var; `active`
  // whether it may receive an adjoint (see Function::param_active).
  ValueId param(Type t, bool static_var = true, bool active = true);
  void set_results(const std::vector<ValueId>& results);

  ValueId new_value(Type t);
  void mark_static_var(ValueId v) { m_.types[v.v].flags |= kStaticVar; }
  uint32_t add_site(KernelSite site);
  uint32_t add_message(std::string text);
  uint32_t add_message(const MessageSpec& spec);

  ValueId constant(double x);
  ValueId constant_i32(int32_t x);
  ValueId constant_vec(const std::vector<double>& x);
  ValueId constant_ivec(const std::vector<int32_t>& x);
  ValueId data(Type t, int64_t offset);

  ValueId unary(UnaryOp op, ValueId x);
  // Fmax/Fmin take their law from the operands' kStaticVar; Pow and Div
  // take `law` (PowZeroBaseLaw, DivLaw).
  ValueId binary(BinaryOp op, ValueId a, ValueId b, uint8_t law = 0);
  ValueId fma(ValueId a, ValueId b, ValueId c);
  ValueId cmp(CmpOp op, ValueId a, ValueId b);
  ValueId select(ValueId c, ValueId a, ValueId b);
  ValueId cast(CastOp op, ValueId x);
  ValueId copy(ValueId x);
  ValueId extract(ValueId x, const std::vector<ValueId>& idx);
  ValueId insert(ValueId x, const std::vector<ValueId>& idx, ValueId v);
  // An Insert of kInsertRun: writes v into the contiguous run starting at the
  // I32 scalar start.
  ValueId insert_run(ValueId x, ValueId start, ValueId v);
  ValueId gather(ValueId x, ValueId idx);
  // A Gather of kGatherRun: the n elements of x from the I32 start on.
  ValueId gather_run(ValueId x, ValueId start, int32_t n);
  ValueId scatter_add(ValueId base, ValueId idx, ValueId v);
  ValueId broadcast(ValueId x, Type t);
  ValueId reshape(ValueId x, Type t);
  ValueId concat(const std::vector<ValueId>& parts);
  ValueId reduce(ReduceOp op, ValueId x,
                 SumGrouping grouping = SumGrouping::InOrder,
                 int64_t phase = 0);
  // A Max or Min Reduce with law 0 or kExtremaPropagateNan.
  ValueId reduce_extremum(ReduceOp op, ValueId x, uint8_t law);
  std::vector<ValueId> call_kernel(uint32_t site,
                                   const std::vector<ValueId>& ins,
                                   const std::vector<Type>& outs);
  // A draw from the RNG kernel at `site`: a CallKernel that is an effect,
  // so it runs exactly once, in order, even when its value is unused.
  std::vector<ValueId> rng(uint32_t site, const std::vector<ValueId>& ins,
                           const std::vector<Type>& outs);
  void target_add(ValueId x);
  void reject(const std::string& msg, const std::vector<ValueId>& args = {});
  void fatal_error(const std::string& msg,
                   const std::vector<ValueId>& args = {});
  void print(const std::string& msg, const std::vector<ValueId>& args = {});
  // The same three effects with a Stan message template.
  void message(OpKind kind, const MessageSpec& spec,
               const std::vector<ValueId>& args);
  // A Reject that reports a program stanli cannot lower, not a Stan
  // error. Like CheckIndex it may throw and dead-code elimination keeps it,
  // but it is not an effect: the program need not run for it alone.
  void unsupported_check(const MessageSpec& spec);
  // Throws std::out_of_range unless 1 <= i <= extent (Stan's index rule).
  // Returns the SSA-chained checked index (scalar Elem::I32, aliased to i's
  // storage at layout time so it has zero runtime overhead). A non-empty
  // `label` is Stan Math's name for the indexing, such as "vector[uni]
  // indexing", and the message is Stan's; sub holds its message index plus one.
  ValueId check_index(ValueId i, int64_t extent, const std::string& label = {});

  using ForBody = std::function<std::vector<ValueId>(
      ValueId i, const std::vector<ValueId>& carried)>;
  // for (i in lo:hi), Stan's inclusive bounds; returns the final carried.
  std::vector<ValueId> for_loop(ValueId lo, ValueId hi,
                                const std::vector<ValueId>& init,
                                const ForBody& body);
  // before(carried) returns {condition, forwarded}; after(forwarded)
  // returns the next carried. Returns the forwarded values of the last
  // `before`, whose condition was false.
  using WhileBefore = std::function<std::pair<ValueId, std::vector<ValueId>>(
      const std::vector<ValueId>& carried)>;
  using WhileAfter = std::function<std::vector<ValueId>(
      const std::vector<ValueId>& forwarded)>;
  std::vector<ValueId> while_loop(const std::vector<ValueId>& init,
                                  const WhileBefore& before,
                                  const WhileAfter& after);
  using Branch = std::function<std::vector<ValueId>()>;
  std::vector<ValueId> if_else(ValueId c, const Branch& then_branch,
                               const Branch& else_branch);

  // Low level: appends an op to the current region.
  OpId emit(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
            const std::vector<ValueId>& outs, uint32_t aux = 0, uint8_t law = 0,
            uint8_t flags = 0, uint16_t n_regions = 0,
            RegionId first_region = {});
  ValueId emit1(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
                Type out, uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0);
  RegionId current_region() const { return region_; }
  void set_region(RegionId r) { region_ = r; }

  // A point that rollback() returns the module and this builder to: the
  // sizes of the module's tables, the current function and region, and the
  // current region's op count. Everything that the builder added since is
  // dropped. It assumes that the module grew only by the builder's
  // appends: new values, ops, regions and table entries, ops at the end
  // of the current region or of regions added since, and parameters of
  // the current function (whose whole record the mark keeps).
  struct Mark {
    size_t types = 0, ops = 0, operands = 0, regions = 0, functions = 0;
    size_t pool = 0, sites = 0, messages = 0, message_specs = 0, idata = 0;
    size_t data_pool = 0, storage_of = 0, region_ops = 0;
    uint32_t fn = kNone;
    RegionId region;
    Function function;
  };
  Mark mark() const;
  void rollback(const Mark& at);

  // The pool offset of a run of values that this builder added before, or
  // of `x` appended now. A program reads the same data container (a
  // matrix of setup rows, a table of indexes) at many sites, and a copy
  // in the pool for each would grow it far beyond the data. Its values
  // must not be changed in place.
  uint32_t pool_offset(const std::vector<double>& x);

 private:
  uint8_t static_var_of(std::initializer_list<ValueId> ins) const;
  Module& m_;
  uint32_t fn_ = kNone;
  RegionId region_;
  std::unordered_map<uint64_t, std::vector<uint32_t>> pooled_;
};

// ---------------------------------------------------------------------------
// Passes

struct AdOptions {
  bool multi_sweep = false;
  bool run_cleanup = true;
  // Contract multiplies into their adds (contract_fma).
  bool contract_fma = true;
  // Emit one joint FunctionRole::FwdBwd function instead of separate Fwd/Bwd.
  bool joint = false;
};
struct AdResult {
  uint32_t fwd_fn = kNone;
  uint32_t bwd_fn = kNone;
  uint32_t fwdbwd_fn = kNone;
};

// Sets kNeedsAdjoint on the function's values: depends on a parameter and
// reaches a TargetAdd or a result. Never changes kStaticVar.
void compute_activity(Module& m, uint32_t fn_idx);
// Copy propagation, dead-code elimination (never an op with kEffect or
// kMayThrow, nor a Yield) and removal of adjoint updates to values without
// kNeedsAdjoint. No algebraic folding: x+0, x*0, x-x and 0/x stay.
void run_cleanup_passes(Module& m, uint32_t fn_idx);
// Lets SSA versions of a container (an Insert's base and result, a
// branch's results and yields, a loop's carried values) share storage
// where the old version is dead, through Module::storage_of. Call before
// layout_values, on a function without a reverse sweep; build_reverse_ad
// does the same for the functions that it generates.
void coalesce_versions(Module& m, uint32_t fn_idx);
// Assigns IrFrame::vals offsets to every value of the module.
// STANLI_STRICT selected a numeric tier that no longer exists. When it is
// set to anything but 0, the first call says once, through emit_diagnostic,
// that it is ignored.
// Called wherever a program is finished.
void note_strict_env_ignored();
// The law of an Add or Sub that contract_fma leaves alone, so that its
// multiply operand keeps its own rounding, as in Eigen's triangular solve.
// The engines ignore the law of an Add or Sub.
inline constexpr uint8_t kNoContract = 1;
// Turns each multiply whose only use is an add or subtract (with law 0) in
// the same region into a contracted Fma (kFmaContracted). Every pipeline runs
// it once, after cleanup and before AD, version coalescing and layout, so a
// values-only forward fuses the same pairs as the gradient's.
void contract_fma(Module& m);
// Lays out the values.
void layout_values(Module& m);
// A run [begin, end) of IrFrame::adj.
struct AdjRange {
  int64_t begin = 0;
  int64_t end = 0;
};
// The adjoint cells that a run of function `fn` (a Bwd function) can read
// or write: the cells of its parameters, its results, the values that its
// ops name as inputs or outputs at any depth and its regions' arguments,
// plus the cells of `also` (the values whose cells a caller seeds or reads,
// such as the forward's parameters and results). Sorted, disjoint and
// merged. A sweep that starts with these cells at zero gives the bits it
// gives from an all-zero array, and leaves every other cell as it was.
std::vector<AdjRange> touched_adjoint_ranges(
    const Module& m, uint32_t fn, const std::vector<ValueId>& also = {});
AdResult build_reverse_ad(Module& m, uint32_t fn_idx, AdOptions opt = {});

// Runs a function of `m` on `frame`: 0, or 1 with frame.exception set.
int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept;
// Runs op `oi` alone (a control op with its regions), as function fn_idx's
// interpreter would, on `frame`: the compile-time evaluation of single ops.
// Returns 0, or 1 with frame.exception set.
int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept;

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

 private:
  std::vector<KernelCtx> ctxs_;
  std::vector<std::unique_ptr<KernelState>> states_;
  std::vector<KernelState*> state_ptrs_;
  std::vector<KernelStateStack> state_stacks_;
  ScratchArena scratch_;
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
  // log_prob<double>: the plain function, values only.
  double forward_double(const double* params, WaRng* rng = nullptr);
  void write_array(const double* params, double* out, WaRng* rng = nullptr);
  // A callback: results of the Fwd, then one vector-Jacobian product per
  // seed. Multi-sweep pairs allow any number of backward sweeps.
  void callback_forward(const double* params, double* results);
  void callback_backward(const double* seeds, double* grad);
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

  const Module& m_;
  AdResult ad_;
  uint32_t lp_fn_;
  uint32_t wa_fn_;
  std::vector<double> vals_;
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
