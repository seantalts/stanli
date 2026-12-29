// First-class ablation bitmask for reproducible per-pass ROI sweeps on
// shipped Release builds (STANLI_DEBUG_SWITCHES=OFF).
//
// Checked once per pass during model compilation (zero hot-path gradient cost).
// CLI flags (--ablate-pass) work in every build; STANLI_ABLATE_PASS is read
// via debug_env() and merged with the CLI mask when debug switches are enabled.
#ifndef STANLI_ABLATE_PASS_HPP
#define STANLI_ABLATE_PASS_HPP

#include <stanli/debug_switch.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace stanli {

enum class AblatePass : uint32_t {
  LoopDataTables = 1u << 0,
  LoopDataHoist = 1u << 1,
  PartitionSelects = 1u << 2,
  FoldTargetTerms = 1u << 3,
  HoistInvDiv = 1u << 4,
  HoistUnaryGather = 1u << 5,
  VectorizeLoops = 1u << 6,
  RerollDensities = 1u << 7,
  FusedGlm = 1u << 8,
  RowPanel = 1u << 9,
  UniqueRows = 1u << 10,
  InlineStdlib = 1u << 11,
  Sroa = 1u << 12,
  SmallMatrix = 1u << 13,
  SparseMv = 1u << 14,
  Algebra = 1u << 15,
  BlockLoops = 1u << 16,
  RematTape = 1u << 17,
  Jit = 1u << 18,
  Avx2 = 1u << 19,
};

struct AblatePassEntry {
  const char* name;
  AblatePass bit;
  const char* description;
};

inline const std::vector<AblatePassEntry>& ablate_pass_table() {
  static const std::vector<AblatePassEntry> kTable = {
      {"loop_data_tables", AblatePass::LoopDataTables,
       "pass_loop_data_tables (prep-time loop tables)"},
      {"loop_data_hoist", AblatePass::LoopDataHoist,
       "pass_loop_data_hoist_and_spec (pre- and post-stdlib)"},
      {"partition_selects", AblatePass::PartitionSelects,
       "pass_partition_data_select_loops"},
      {"fold_target_terms", AblatePass::FoldTargetTerms,
       "pass_fold_loop_target_terms (pre- and post-stdlib)"},
      {"hoist_inv_div", AblatePass::HoistInvDiv, "pass_hoist_loop_inv_div"},
      {"hoist_unary_gather", AblatePass::HoistUnaryGather,
       "pass_hoist_unary_past_gather"},
      {"vectorize_loops", AblatePass::VectorizeLoops,
       "pass_vectorize_for_interp"},
      {"reroll_densities", AblatePass::RerollDensities,
       "pass_reroll_densities + pass_sum_density_runs"},
      {"fused_glm", AblatePass::FusedGlm,
       "pass_fuse_categorical_glm + pass_fuse_glm_gather"},
      {"row_panel", AblatePass::RowPanel, "pass_row_panel_tile"},
      {"unique_rows", AblatePass::UniqueRows, "pass_unique_rows"},
      {"inline_stdlib", AblatePass::InlineStdlib,
       "pass_inline_stdlib_densities (optimization stage)"},
      {"sroa", AblatePass::Sroa, "pass_sroa_small_vectors"},
      {"small_matrix", AblatePass::SmallMatrix, "pass_inline_small_matrix"},
      {"sparse_mv", AblatePass::SparseMv, "pass_sparse_data_products"},
      {"algebra", AblatePass::Algebra,
       "const_fold, licm, cse, and store_forward"},
      {"block_loops", AblatePass::BlockLoops,
       "strip kForBlock and kForChunkReduce loop flags"},
      {"remat_tape", AblatePass::RematTape,
       "reverse-AD tape rematerialization (plan_remat / plan_remat_alu)"},
      {"jit", AblatePass::Jit,
       "native veclift JIT (sets STANLI_DISABLE_JIT=1)"},
      {"avx2", AblatePass::Avx2,
       "selective runtime AVX2 dispatch (sets STANLI_DISABLE_AVX2=1)"},
  };
  return kTable;
}

inline std::vector<std::string_view> ablate_pass_names() {
  std::vector<std::string_view> out;
  const auto& table = ablate_pass_table();
  out.reserve(table.size());
  for (const auto& e : table) out.emplace_back(e.name);
  return out;
}

inline constexpr bool ablate_enabled(uint32_t mask, AblatePass pass) noexcept {
  return (mask & static_cast<uint32_t>(pass)) != 0u;
}

inline std::string ablate_valid_names_csv() {
  std::string out;
  for (const auto& e : ablate_pass_table()) {
    if (!out.empty()) out += ", ";
    out += e.name;
  }
  return out;
}

inline bool parse_ablate_passes(std::string_view spec, uint32_t* out,
                                std::string* err) {
  if (!out) return false;
  auto trim = [](std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                          s.front() == '\n' || s.front() == '\r'))
      s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                          s.back() == '\n' || s.back() == '\r'))
      s.remove_suffix(1);
    return s;
  };
  spec = trim(spec);
  if (spec.empty()) {
    if (err) *err = "empty --ablate-pass value";
    return false;
  }
  const auto& table = ablate_pass_table();
  uint32_t mask = *out;
  size_t pos = 0;
  while (pos <= spec.size()) {
    const size_t comma = spec.find(',', pos);
    const std::string_view tok =
        trim(comma == std::string_view::npos ? spec.substr(pos)
                                             : spec.substr(pos, comma - pos));
    if (tok.empty()) {
      if (err) *err = "empty entry in --ablate-pass list";
      return false;
    }
    bool found = false;
    for (const auto& e : table) {
      if (tok == e.name) {
        mask |= static_cast<uint32_t>(e.bit);
        found = true;
        break;
      }
    }
    if (!found) {
      if (err) {
        *err = "unknown --ablate-pass '" + std::string(tok) +
               "'; valid names: " + ablate_valid_names_csv();
      }
      return false;
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  *out = mask;
  return true;
}

inline void print_ablate_passes(std::FILE* stream) {
  for (const auto& e : ablate_pass_table())
    std::fprintf(stream, "  %-20s %s\n", e.name, e.description);
}

inline uint32_t ablate_passes_from_env() {
  const char* env = debug_env("STANLI_ABLATE_PASS");
  if (!env || env[0] == '\0') return 0u;
  uint32_t mask = 0u;
  std::string err;
  if (!parse_ablate_passes(env, &mask, &err))
    throw std::invalid_argument("STANLI_ABLATE_PASS: " + err);
  return mask;
}

inline void set_ablate_env_var(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  ::setenv(name, value, 1);
#endif
}

// Applies runtime-level ablation flags before model compilation/execution.
inline void apply_runtime_ablate_env(uint32_t mask) {
  if (ablate_enabled(mask, AblatePass::Jit))
    set_ablate_env_var("STANLI_DISABLE_JIT", "1");
  if (ablate_enabled(mask, AblatePass::Avx2))
    set_ablate_env_var("STANLI_DISABLE_AVX2", "1");
}

}  // namespace stanli

#endif  // STANLI_ABLATE_PASS_HPP
