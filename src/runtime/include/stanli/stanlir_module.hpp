// StanLIR Module, Function, KernelSite, and adjoint-effect / primal-read
// contract helpers.
#ifndef STANLI_STANLIR_MODULE_HPP
#define STANLI_STANLIR_MODULE_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/stanlir_ops.hpp>
#include <stanli/stanlir_types.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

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

// Semantic and control effect bits derived from op_traits(op.kind), op.kind,
// op.flags, and (for CallUdf) cycle-safe transitive traversal of the callee.
// Distinct from AdjOpEffects / decode_adj_op_effects, which decode per-cell
// adjoint reads/writes and overwrite coverage.
enum OpEffectBit : uint16_t {
  kEffNone = 0,
  kEffSideEffect = 1u << 0,  // kTraitSideEffect
  kEffMayThrow = 1u << 1,    // kTraitMayThrow or (op.flags & kMayThrow)
  kEffTargetAdd = 1u << 2,   // OpKind::TargetAdd
  kEffRng = 1u << 3,         // OpKind::Rng
  kEffCustomVjp = 1u << 4,   // OpKind::CustomVjp
  kEffWritesAdj = 1u << 5,   // kTraitWritesAdj
  kEffReadsTape = 1u << 6,   // kTraitReadsTape
  kEffNonDet = 1u << 7,      // kTraitNonDet
};

struct UdfGraphSummary {
  uint16_t effects = kEffNone;
  bool has_out_of_range_callee = false;
  bool has_non_callable_udf = false;
  bool has_non_forward_call = false;
  bool has_lp_call = false;
};

UdfGraphSummary inspect_udf_graph(const Module& m, uint32_t root_fn);
uint16_t op_effects(const Module& m, OpId oi);
uint16_t callee_effects(const Module& m, uint32_t fn_id);

// Structural block-body legality options shared by mark_block_loops,
// stanlir_stdlib_inline, block_safe_fused_body, and stanlir_verify.
struct BlockBodyLegalityOpts {
  bool forbid_tape_and_save = false;
  bool forbid_non_forward_kernel = false;
  bool check_adj_zero_scalar = true;
};

struct BlockBodyViolation {
  RegionId region{};
  OpId op{};
  const char* reason = nullptr;
};

bool check_block_body_legality(const Module& m, RegionId r,
                               const BlockBodyLegalityOpts& opts = {},
                               BlockBodyViolation* out = nullptr);

inline bool is_chunk_reduce_header_valid(const Op& op) noexcept {
  return op.kind == OpKind::For && (op.law & kForBlock) != 0 &&
         (op.law & (kForReverse | kLoopPushTrip)) == 0 && op.n_out == 0;
}

// Whether operand k of `op` names a value only to identify its adjoint cell
// (never as a runtime value, and never to be remapped by CSE/copy-prop).
inline bool is_cell_operand(const Op& op, int k) {
  if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead) return k == 0;
  if (op.kind == OpKind::CallUdf &&
      (op.sub == static_cast<uint16_t>(CallUdfMode::Backward) ||
       op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)))
    return k >= 0 && k < op.n_in;
  if (op.kind == OpKind::AdjAccum) {
    return k >= 0 && k < 8 &&
           ((adj_cell_mask(static_cast<AdjMode>(op.sub), op.aux, op.law) >>
             static_cast<uint8_t>(k)) &
            1u) != 0;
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
  // True for recursive UDFs dispatched via the iterative activation trampoline
  // (OpKind::CallUdf); acyclic UDFs stay inlined with zero overhead.
  bool callable_udf = false;
  // Companion reverse-mode Function index for callable_udf forward functions.
  uint32_t udf_bwd_fn = kNone;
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
  // Set incrementally by add_op() / mutation helpers when an effectful
  // Print/Reject/FatalError is recorded, and saved/restored by Builder::Mark /
  // rollback().
  bool has_observable_effect = false;

  // Ops are encapsulated and returned by value so callers can never hold a
  // dangling `const Op&` across `add_op(...)` reallocations.
  Op op(OpId id) const { return ops_[id.v]; }
  size_t num_ops() const { return ops_.size(); }
  OpId add_op(const Op& o) {
    const OpId id{static_cast<uint32_t>(ops_.size())};
    note_observable_effect(o);
    ops_.push_back(o);
    return id;
  }
  void replace_op(OpId id, const Op& o) {
    note_observable_effect(o);
    ops_[id.v] = o;
  }
  void truncate_ops(size_t n) { ops_.resize(n); }
  void reserve_ops(size_t n) { ops_.reserve(n); }
  void shrink_ops_to_fit() { ops_.shrink_to_fit(); }
  void set_op_flags(OpId id, uint8_t flags) {
    ops_[id.v].flags = flags;
    note_observable_effect(ops_[id.v]);
  }
  void or_op_flags(OpId id, uint8_t flags) {
    ops_[id.v].flags |= flags;
    note_observable_effect(ops_[id.v]);
  }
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
  void note_observable_effect(const Op& o) {
    if ((o.flags & kEffect) &&
        (o.kind == OpKind::Print || o.kind == OpKind::Reject ||
         o.kind == OpKind::FatalError)) {
      has_observable_effect = true;
    }
  }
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
  BackwardPrimalReads r = eval_site_primal_reads(s, in_active, n_fwd_in);
  // Dynamic operands must remain live on the backward pass so each runtime
  // descriptor carries its exact shape (rank/dims/len) and payload.
  const bool is_bwd = is_backward_kernel_call(op.sub);
  for (int k = 0; k < n_fwd_in && k < op.n_in && k < 6; ++k) {
    const ValueId orig = m.in(op, k);
    if (orig.valid() && orig.v < m.types.size() && m.type(orig).is_dyn())
      r.input_mask |= static_cast<uint8_t>(1u << k);
  }
  const int n_fwd_out =
      is_bwd ? (op.n_in >= 2 * n_fwd_in ? (op.n_in - 2 * n_fwd_in) / 2 : 0)
             : static_cast<int>(op.n_out);
  for (int k = 0; k < n_fwd_out && k < 6; ++k) {
    const ValueId orig = is_bwd ? m.in(op, 2 * n_fwd_in + k) : m.out(op, k);
    if (orig.valid() && orig.v < m.types.size() && m.type(orig).is_dyn())
      r.output_mask |= static_cast<uint8_t>(1u << k);
  }
  return r;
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
      case AdjMode::DynViewPull:
      case AdjMode::DynGatherPull:
      case AdjMode::DynScatterAddPull:
        return k == 1 && !m.type(m.in(op, 0)).is_dyn();
      case AdjMode::Whole:
      case AdjMode::Assign:
      case AdjMode::Index:
      case AdjMode::Slice:
      case AdjMode::Scatter:
      case AdjMode::GatherFrom:
      case AdjMode::InsertPull:
      case AdjMode::Lp:
      case AdjMode::SelectRoute:
        return false;
      case AdjMode::DynScatterAssignPull:
        return (k == 2 && !m.type(m.in(op, 0)).is_dyn()) ||
               (k == 3 && !m.type(m.in(op, 1)).is_dyn());
      case AdjMode::DynFillPull:
      case AdjMode::DynLoadPull:
      case AdjMode::DynStorePull:
      case AdjMode::DynSkipIdx:
      case AdjMode::DynZeroSlot:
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

inline bool is_dyn_op(OpKind k) noexcept {
  return static_cast<uint16_t>(k) >= static_cast<uint16_t>(OpKind::DynAlloc) &&
         static_cast<uint16_t>(k) <=
             static_cast<uint16_t>(OpKind::DynNarrowToStatic);
}

inline bool value_is_dyn(const Module& m, ValueId v) noexcept {
  return v.v < m.types.size() && m.types[v.v].is_dyn();
}

inline bool op_has_dyn(const Module& m, const Op& op) noexcept {
  if (is_dyn_op(op.kind)) return true;
  for (int k = 0; k < op.n_in; ++k)
    if (value_is_dyn(m, m.in(op, k))) return true;
  for (int k = 0; k < op.n_out; ++k)
    if (value_is_dyn(m, m.out(op, k))) return true;
  return false;
}

inline bool region_has_dyn(const Module& m, RegionId r, bool recursive = true) {
  if (!r.valid() || r.v >= m.regions.size()) return false;
  std::vector<RegionId> stack;
  stack.push_back(r);
  while (!stack.empty()) {
    const Region& reg = m.regions[stack.back().v];
    stack.pop_back();
    for (ValueId a : reg.args)
      if (value_is_dyn(m, a)) return true;
    for (OpId oi : reg.ops) {
      const Op& op = m.op(oi);
      if (op_has_dyn(m, op)) return true;
      if (recursive) {
        for (int k = 0; k < op.n_regions; ++k) {
          const RegionId sub = op.region_id(k);
          if (sub.valid() && sub.v < m.regions.size()) stack.push_back(sub);
        }
      }
    }
  }
  return false;
}

inline std::vector<uint8_t> compute_region_has_dyn(const Module& m,
                                                   RegionId root) {
  std::vector<uint8_t> has_dyn(m.regions.size(), 0);
  if (!root.valid() || root.v >= m.regions.size()) return has_dyn;
  std::vector<RegionId> order;
  order.push_back(root);
  for (size_t i = 0; i < order.size(); ++i) {
    const Region& reg = m.regions[order[i].v];
    for (OpId oi : reg.ops) {
      const Op& op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId sub = op.region_id(k);
        if (sub.valid() && sub.v < m.regions.size()) order.push_back(sub);
      }
    }
  }
  for (size_t i = order.size(); i-- > 0;) {
    const RegionId r = order[i];
    const Region& reg = m.regions[r.v];
    uint8_t d = 0;
    for (ValueId a : reg.args) {
      if (value_is_dyn(m, a)) {
        d = 1;
        break;
      }
    }
    for (OpId oi : reg.ops) {
      if (d) break;
      const Op& op = m.op(oi);
      if (op_has_dyn(m, op)) {
        d = 1;
        break;
      }
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId sub = op.region_id(k);
        if (sub.valid() && sub.v < has_dyn.size() && has_dyn[sub.v]) {
          d = 1;
          break;
        }
      }
    }
    has_dyn[r.v] = d;
  }
  return has_dyn;
}

inline bool op_tree_has_dyn(const Module& m, const Op& op,
                            const std::vector<uint8_t>& reg_dyn) noexcept {
  if (op_has_dyn(m, op)) return true;
  for (int k = 0; k < op.n_regions; ++k) {
    const RegionId sub = op.region_id(k);
    if (sub.valid() && sub.v < reg_dyn.size() && reg_dyn[sub.v]) return true;
  }
  return false;
}

inline bool op_tree_has_dyn(const Module& m, const Op& op) {
  if (op_has_dyn(m, op)) return true;
  for (int k = 0; k < op.n_regions; ++k)
    if (region_has_dyn(m, op.region_id(k), /*recursive=*/true)) return true;
  return false;
}

inline bool has_dyn_ir(const Module& m) noexcept {
  for (const Type& t : m.types)
    if (t.is_dyn()) return true;
  for (const Region& r : m.regions)
    for (OpId oi : r.ops)
      if (is_dyn_op(m.op(oi).kind)) return true;
  return false;
}

inline bool has_dyn_types(const Module& m, uint32_t fn_idx) noexcept {
  if (fn_idx >= m.functions.size()) return false;
  const Function& f = m.functions[fn_idx];
  for (ValueId v : f.params)
    if (v.v < m.types.size() && m.types[v.v].is_dyn()) return true;
  for (ValueId v : f.results)
    if (v.v < m.types.size() && m.types[v.v].is_dyn()) return true;
  std::vector<RegionId> stack;
  if (f.body.valid() && f.body.v < m.regions.size()) stack.push_back(f.body);
  while (!stack.empty()) {
    const Region& r = m.regions[stack.back().v];
    stack.pop_back();
    for (ValueId a : r.args)
      if (a.v < m.types.size() && m.types[a.v].is_dyn()) return true;
    for (OpId oi : r.ops) {
      const Op& op = m.op(oi);
      if (is_dyn_op(op.kind)) return true;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (v.v < m.types.size() && m.types[v.v].is_dyn()) return true;
      }
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId v = m.out(op, k);
        if (v.v < m.types.size() && m.types[v.v].is_dyn()) return true;
      }
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId cr = op.region_id(k);
        if (cr.valid() && cr.v < m.regions.size()) stack.push_back(cr);
      }
    }
  }
  return false;
}

}  // namespace ir
}  // namespace stanli

#endif
