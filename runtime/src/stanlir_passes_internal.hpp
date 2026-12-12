// Internal bridge declarations shared between runtime/src/stanlir_passes.cpp
// and runtime/src/stanlir_stdlib_inline.cpp.
#pragma once

#include <stanli/stanlir_passes.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

void pass_detail_analyze_for_stdlib_inline(const Module& m, uint32_t fn_idx,
                                           std::vector<uint8_t>* active,
                                           std::vector<uint32_t>* uses,
                                           std::vector<OpId>* single_user);
int pass_detail_ifs_to_selects(Module& m, uint32_t fn_idx);
int pass_detail_hoist_check_loops_to_leaf_guards(Module& m, uint32_t fn_idx,
                                                 PassStats* stats);
int pass_detail_mark_block_loops(Module& m, uint32_t fn_idx);
std::pair<ValueId, ValueId> pass_detail_emit_twosum_step(Builder& b,
                                                         ValueId sum,
                                                         ValueId comp,
                                                         ValueId term);

}  // namespace ir
}  // namespace stanli
