#pragma once

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "stanli/stanlir.hpp"

namespace stanli {
namespace ir {

// The lanes in one block of a kForBlock loop: the interpreter's tiles, the
// WASM emitter's block scratch and the trip count below which a reduction
// loop stays scalar (ReverseAd::plan_reduce_loops).
constexpr int64_t kBlockLanes = 64;

// A shadow write to a scalar adjoint cell outside a kForBlock loop.
struct BlockShadowWrite {
  uint32_t op_idx = 0;
  uint8_t occ = 0;
  uint32_t dst = 0;
  int64_t adj_off = 0;
  bool compensated = false;
};

// Unary ops that a block runs as one scalar call per lane, the same
// out-of-line call as the scalar path, so every engine gives the scalar bits
// (NaN signs included). The forward op uses this when it has no BLOCK_*
// callout, and a UnaryRule pullback when its slope has no callout and no
// inline SIMD form.
constexpr bool unary_lane_call_ok(UnaryOp u) {
  switch (u) {
    case UnaryOp::Sin:
    case UnaryOp::Cos:
    case UnaryOp::Tan:
    case UnaryOp::Tanh:
    case UnaryOp::Atan:
    case UnaryOp::Erf:
    case UnaryOp::Erfc:
    case UnaryOp::Expm1:
      return true;
    default:
      return false;
  }
}

// Binary ops that a block runs as one scalar call per lane, as the scalar
// path does (Cranelift's `via_runtime` value and pullback in ops.rs and
// ad.rs, the WASM BinaryValue and BinaryPullback imports): the value and,
// in a BinaryRule, the pullback. block_simd.rs lists the same ops.
constexpr bool binary_lane_call_ok(BinaryOp b) {
  switch (b) {
    case BinaryOp::Pow:
    case BinaryOp::Fmax:
    case BinaryOp::Fmin:
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog:
      return true;
    default:
      return false;
  }
}

// Verified 64-lane SIMD execution plan for one forward kForBlock loop body.
// Computed once in C++ (plan_block_loop) and shared by both the interpreter's
// JIT-parity block executor and Cranelift (via SLR1's trailing PLN1 section).
struct BlockLoopPlan {
  static constexpr uint8_t kUsesAdj = 1u << 0;
  // The body calls C++ per block: a BLOCK_* callout, or a scalar call per
  // lane (Cranelift then takes its staged path, not the register-fused one).
  static constexpr uint8_t kHasBlockCallout = 1u << 1;
  static constexpr uint8_t kHasIndirectExtract = 1u << 2;
  static constexpr uint8_t kHasCheckIndex = 1u << 3;
  static constexpr uint8_t kHasAdjIndex = 1u << 4;
  static constexpr uint8_t kHasIndirectAdjIndex = 1u << 5;
  static constexpr uint8_t kHasInBodyThrow = 1u << 6;
  static constexpr uint8_t kHasCastToI32 = 1u << 7;

  struct AffineIv {
    uint32_t val = 0;
    int32_t off = 0;
    bool wrapped = false;
  };
  struct ContigCheck {
    uint32_t base = 0;
    int32_t off = 0;
    bool wrapped = false;
  };
  struct RejectIf {
    uint32_t op_idx = 0;
    bool reject_on_true = false;
  };
  struct TargetAdd {
    uint32_t val = 0;
    bool compensated = false;
  };
  struct ConstVal {
    uint32_t val = 0;
    double value = 0.0;
  };

  uint8_t flags = 0;
  std::vector<uint32_t> val_tiles;
  std::vector<uint32_t> body_vals;
  std::vector<int64_t> cell_tiles;
  std::vector<ConstVal> const_vals;
  std::vector<AffineIv> affine_iv;
  std::vector<ContigCheck> contig_checks;
  std::vector<RejectIf> reject_ifs;
  std::vector<TargetAdd> target_adds;
  std::vector<BlockShadowWrite> shadow_writes;
  std::vector<uint32_t> proven_indirect_adj_idx;

  // Uniform-arm skipping (plan_arm_skips). A guard holds on a set of lanes
  // when `cond` is `when_true` on every one of them and each value in
  // `finite` (loop invariants) is finite. While it holds, an engine may skip
  // any op listed under it: no op that runs reads a value that a skipped op
  // defines, except as the untaken operand of a Select on `cond`. A skipped
  // op that writes a shadow (fill_mask bit k for its occurrence k) leaves
  // its shadow tile holding fill[k], the exact bits that it would have
  // written. Skipping is the engine's choice, per op, per set of lanes.
  struct ArmGuard {
    uint32_t cond = 0;
    bool when_true = false;
    std::vector<uint32_t> finite;
  };
  struct ArmSkip {
    uint32_t op_idx = 0;
    uint32_t guard = 0;
    uint8_t fill_mask = 0;
    double fill[3] = {0.0, 0.0, 0.0};
  };
  static constexpr size_t kMaxArmGuards = 16;
  std::vector<ArmGuard> arm_guards;
  std::vector<ArmSkip> arm_skips;  // by op order, then guard

  bool uses_adj() const { return (flags & kUsesAdj) != 0; }
  bool has_block_callout() const { return (flags & kHasBlockCallout) != 0; }
  bool has_indirect_extract() const {
    return (flags & kHasIndirectExtract) != 0;
  }
  bool has_check_index() const { return (flags & kHasCheckIndex) != 0; }
  bool has_adj_index() const { return (flags & kHasAdjIndex) != 0; }
  bool has_indirect_adj_index() const {
    return (flags & kHasIndirectAdjIndex) != 0;
  }
  bool has_in_body_throw() const { return (flags & kHasInBodyThrow) != 0; }
  bool has_cast_to_i32() const { return (flags & kHasCastToI32) != 0; }
};

struct BlockLoopPlanEntry {
  uint32_t fn_idx = 0;
  uint32_t op_idx = 0;
  BlockLoopPlan plan;
};

// A forward For loop whose carried values are all reductions of pure
// per-trip values (match_reduce_loop). Each carried value is one of:
//  - kTwoSumSum/kTwoSumComp: the (sum, comp) pair of the compensated Knuth
//    TwoSum step (emit_twosum_step): sum += term, comp += its error;
//  - kSum: sum = sum + term (one rounding per trip);
//  - kOr: b = b | term (an I1 value);
//  - kMap: v = Insert(v, iv, term), a vector that gets one element per trip
//    at the trip's own index.
// A block loop computes `term` per lane and adds it to a scalar cell (a
// shadow write); committed lane by lane in trip order, a TwoSum pair adds
// what the scalar loop adds (fold_add is the same TwoSum). A kMap term is
// added at the trip's index into a vector cell that holds -0.0, which gives
// the term's own bits.
struct ReduceCarry {
  enum Kind : uint8_t { kTwoSumSum, kTwoSumComp, kSum, kOr, kMap };
  Kind kind = kSum;
  ValueId term;
};
struct ReduceLoopShape {
  std::vector<ReduceCarry> carries;  // one per carried value
  std::vector<OpId> reduction_ops;   // body ops that only update the carries
};

// Whether forward For `loop` has that shape (its body is not otherwise
// checked: plan_block_loop decides whether the rewritten body runs in
// blocks). def_op (value -> defining op), if given, finds the step's
// constants outside the body.
bool match_reduce_loop(const Module& m, OpId loop, ReduceLoopShape* out,
                       const std::vector<OpId>* def_op = nullptr);

// The scalar constants of one function: the value of each Const op, by
// ValueId, and the Const values that the top of the function's body defines.
// A plan reads the constants that a body uses but does not define from here.
// A caller that plans many loops of one function builds this once and passes
// it to each plan, so that each plan costs time in the size of its body, not
// of the function.
struct FnConsts {
  std::unordered_map<uint32_t, double> vals;
  std::unordered_set<uint32_t> top_level;
};
FnConsts collect_fn_consts(const Module& m, const Function& fn);

// Whether a block runs the Unary or Binary `op` as one scalar call per lane
// (unary_lane_call_ok, binary_lane_call_ok) rather than inline SIMD or a
// BLOCK_* callout: its value (block_lane_call), as plan_block_loop asks, or
// its pullback (block_pullback_lane_call; pow's value has a BLOCK_* callout,
// its pullback does not). The loop vectorizer's choice of schedule
// (vectorize_loops) asks both.
bool block_lane_call(const Op& op);
bool block_pullback_lane_call(const Op& op);

// Analyze a single forward kForBlock body region. Returns true (and populates
// *out if non-null) iff the body is eligible for 64-lane SIMD execution.
// `consts`, if given, must be collect_fn_consts(m, fn); without it a plan
// that fills *out collects them itself.
bool plan_block_loop(const Module& m, const Function& fn, uint32_t body_reg,
                     BlockLoopPlan* out = nullptr,
                     const FnConsts* consts = nullptr);

// Fills plan->arm_guards and plan->arm_skips for an eligible body (called by
// plan_block_loop when it fills a plan).
void plan_arm_skips(const Module& m, const Function& fn, uint32_t body_reg,
                    BlockLoopPlan* plan, const FnConsts* consts = nullptr);

// Collect BlockLoopPlan entries for all eligible forward kForBlock loops in
// every function of `m` (serialized in SLR1's trailing PLN1 section).
std::vector<BlockLoopPlanEntry> plan_module_block_loops(const Module& m);

}  // namespace ir
}  // namespace stanli
