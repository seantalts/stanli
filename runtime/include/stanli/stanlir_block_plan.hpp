#pragma once

#include <cstdint>
#include <vector>

#include "stanli/stanlir.hpp"

namespace stanli {
namespace ir {

// A shadow write to a scalar adjoint cell outside a kForBlock loop.
struct BlockShadowWrite {
  uint32_t op_idx = 0;
  uint8_t occ = 0;
  uint32_t dst = 0;
  int64_t adj_off = 0;
  bool compensated = false;
};

// Verified 64-lane SIMD execution plan for one forward kForBlock loop body.
// Computed once in C++ (plan_block_loop) and shared by both the interpreter's
// JIT-parity block executor and Cranelift (via SLR1's trailing PLN1 section).
struct BlockLoopPlan {
  static constexpr uint8_t kUsesAdj = 1u << 0;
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

// Analyze a single forward kForBlock body region. Returns true (and populates
// *out if non-null) iff the body is eligible for 64-lane SIMD execution.
bool plan_block_loop(const Module& m, const Function& fn, uint32_t body_reg,
                     BlockLoopPlan* out = nullptr);

// Collect BlockLoopPlan entries for all eligible forward kForBlock loops in
// every function of `m` (serialized in SLR1's trailing PLN1 section).
std::vector<BlockLoopPlanEntry> plan_module_block_loops(const Module& m);

}  // namespace ir
}  // namespace stanli
