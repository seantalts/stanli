#ifndef STANLI_STANLIR_COST_MODEL_HPP
#define STANLI_STANLIR_COST_MODEL_HPP

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_ops.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stanli {
namespace ir {

// Declarative target cost parameters shared by StanLIR optimization passes.
// The defaults target a conservative 32 KiB L1I budget so both ARM64 and
// x86-64 produce the same StanLIR IR (preserving bitwise interp == JIT parity
// while avoiding L1I thrashing on cores with 32 KiB instruction caches).
struct TargetCostModel {
  // Conservative instruction-cache budget (bytes).
  int64_t l1i_bytes = 32 * 1024;
  // Maximum estimated straight-line bytes allowed when keeping a small
  // compound density loop unrolled (half of l1i_bytes leaves room for priors,
  // prologues, pullbacks, and runtime helpers).
  int64_t small_compound_unroll_bytes = 16 * 1024;
  // Maximum estimated straight-line bytes for unrolling a constant-bound inner
  // loop.
  int64_t inner_unroll_bytes = 4 * 1024;
  // Maximum estimated loop-body bytes copied by one unswitch and total per
  // function.
  int64_t unswitch_max_loop_bytes = 8 * 1024;
  int64_t unswitch_budget_bytes = 64 * 1024;
  // Maximum nested unswitch splits per loop, maximum loop-body op count, and
  // minimum savings required to unswitch a Select-only condition.
  int unswitch_max_depth = 2;
  int64_t unswitch_max_loop_ops = 256;
  int64_t unswitch_min_saved_ops = 8;
  int unswitch_min_saved_pct = 20;
  // Net-growth unswitch caps (measured after folding dead If arms and, when
  // const_fold is enabled, Select conditions).
  int64_t unswitch_max_growth_ops = 256;
  int64_t unswitch_max_growth_bytes = 8 * 1024;
  int64_t unswitch_max_select_growth_bytes = 4 * 1024;
  int64_t unswitch_max_scan_ops = 2048;
  int64_t unswitch_clone_budget_ops = 8192;
  int unswitch_max_candidates = 16;
  int unswitch_max_peel_depth = 4;
  int unswitch_max_total_copies = 8;
  int unswitch_select_min_saved_ratio_pct = 15;
  int64_t unswitch_peel_max_ops = 4;
  // Logical SIMD width in f64 lanes.
  int64_t simd_f64_lanes = 4;
  // Advisory register-file sizes.
  int32_t fp_regs = 16;
  int32_t gp_regs = 16;
  // Minimum vector length to lower inline elementwise/gather ops into kernel
  // calls.
  int64_t unary_kernel_min_len = 16;
  int64_t gather_kernel_min_len = 16;
  // Minimum constant-bound trip counts for block-SIMD / tiled execution.
  int64_t min_block_trips = 9;
  int64_t min_tile_trips = 4;
  // Strip-mine tile size (kept >= 2 * kFoldMinTerms so tile temporaries and
  // adjoints fit comfortably in L2 while preserving compensated folding).
  int64_t strip_mine_tile = 4096;
  // Small single-element compound reroll guard thresholds.
  size_t small_compound_max_lanes = 64;
  int small_compound_min_vec_ops = 3;
  // Inner-loop unroll trip cap.
  int64_t inner_unroll_max_trips = 16;
  // Minimum check-loop trip count for merging into a producer loop.
  int64_t fuse_min_check_merge_trips = 48;
};

// Binary ops backed by libm / transcendental calls (expensive enough for
// distinct-operand hoisting and parallel-work accounting).
inline constexpr bool is_costly_binary_op(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::Pow:
    case BinaryOp::Atan2:
    case BinaryOp::Hypot:
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog:
      return true;
    case BinaryOp::Add:
    case BinaryOp::Sub:
    case BinaryOp::Mul:
    case BinaryOp::Div:
    case BinaryOp::Fmax:
    case BinaryOp::Fmin:
    case BinaryOp::IAdd:
    case BinaryOp::ISub:
    case BinaryOp::IMul:
    case BinaryOp::IDiv:
    case BinaryOp::IMod:
    case BinaryOp::And:
    case BinaryOp::Or:
    case BinaryOp::TripCount:
    case BinaryOp::Lbeta:
    case BinaryOp::Count_:
      return false;
  }
  return false;
}

inline constexpr TargetCostModel default_cost_model() {
  return TargetCostModel{};
}

// Shared work-model weights used by program_work_ns / ops_work_ns and
// estimate_work: 0.3 ns per IR op, 0.8 ns per kernel element.
inline constexpr double kWorkNsPerInstruction = 0.3;
inline constexpr double kWorkNsPerElement = 0.8;

// Conservative per-call equivalent element floor for solver and expensive
// special-function kernels whose runtime is dominated by internal iterations
// rather than operand/output length.
inline constexpr double solver_kernel_work_elements(uint16_t opcode) noexcept {
  switch (opcode) {
    case OP_ODE:
    case OP_ODE_ADJOINT:
    case OP_DAE:
    case OP_LAPLACE_MARGINAL:
    case OP_LAPLACE_LATENT_SOLVE:
    case OP_LAPLACE_LATENT_RNG:
      return 125000.0;  // ~100 us conservative floor
    case OP_ALGEBRA_SOLVER:
      return 62500.0;  // ~50 us conservative floor
    case OP_QUADRATURE:
      return 50000.0;  // ~40 us conservative floor
    case OP_WIENER_LPDF:
    case OP_WIENER_PACKED_LPDF:
      return 3125.0;  // ~2.5 us (matches parfor_loop.cpp)
    default:
      return 0.0;
  }
}

inline constexpr double solver_kernel_work_ns(uint16_t opcode) noexcept {
  return solver_kernel_work_elements(opcode) * kWorkNsPerElement;
}

// Rough emitted machine-code size estimate (bytes) for one StanLIR op,
// derived from its OpKind, stanlir_ops.hpp block traits, and KernelSite
// contract. Used by unroll, reroll, and unswitch budgets.
inline int64_t estimated_op_bytes(const Module& m, const Op& op) {
  switch (op.kind) {
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Yield:
    case OpKind::Broadcast:
    case OpKind::Reshape:
      return 4;
    case OpKind::Copy:
    case OpKind::Cast:
    case OpKind::Cmp:
    case OpKind::Extract:
    case OpKind::Concat:
    case OpKind::CheckIndex:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
      return 8;
    case OpKind::Unary: {
      const uint8_t bf = unary_block_flags(static_cast<UnaryOp>(op.sub));
      if (bf & kBlockHeavy) return 64;
      return (bf & kBlockInline) ? 8 : 32;
    }
    case OpKind::Binary: {
      const uint8_t bf = binary_block_flags(static_cast<BinaryOp>(op.sub));
      if (bf & kBlockHeavy) return 64;
      return (bf & kBlockInline) ? 8 : 32;
    }
    case OpKind::Ternary:
      return static_cast<TernaryOp>(op.sub) == TernaryOp::LogMix ? 64 : 16;
    case OpKind::CallKernel: {
      if (op.aux < m.sites.size()) {
        const KernelSite& s = m.sites[op.aux];
        // Grouped integer densities (binomial, binomial_logit, beta_binomial)
        // inline heavy log1p(exp(-|eta|)) / select / domain-check sequences
        // across fwd+bwd that cannot be collapsed by scalar CSE.
        if (is_grouped_int_density(s.opcode)) return 480;
        if (s.noexcept_call && !s.may_throw) return 24;
      }
      return 40;
    }
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::DynAlloc:
    case OpKind::DynView:
    case OpKind::DynDim:
    case OpKind::DynLoad:
    case OpKind::DynStore:
    case OpKind::DynGather:
    case OpKind::DynScatterAdd:
    case OpKind::DynScatterAssign:
    case OpKind::DynMaterialize:
    case OpKind::DynNarrowToStatic:
    case OpKind::CallUdf:
    case OpKind::CustomVjp:
      return 16;
    case OpKind::Select:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::DotRun:
    case OpKind::Reduce:
    case OpKind::TargetAdd:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjAccum:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
    case OpKind::Count_:
      return 16;
  }
  return 16;
}

// Recursive estimated machine-code size (bytes) of all ops in region `r`.
inline int64_t estimated_code_bytes(const Module& m, RegionId r) {
  int64_t total = 0;
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    total += estimated_op_bytes(m, op);
    for (int k = 0; k < op.n_regions; ++k)
      total += estimated_code_bytes(m, op.region_id(k));
  }
  return total;
}

// Estimated machine-code size (bytes) of a subset of ops (plus any nested
// regions they own).
inline int64_t estimated_ops_code_bytes(const Module& m,
                                        const std::vector<OpId>& ops) {
  int64_t total = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    total += estimated_op_bytes(m, op);
    for (int k = 0; k < op.n_regions; ++k)
      total += estimated_code_bytes(m, op.region_id(k));
  }
  return total;
}

}  // namespace ir
}  // namespace stanli

#endif
