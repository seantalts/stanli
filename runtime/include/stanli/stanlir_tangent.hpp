// High-stage forward-mode directional differentiation (tangent IR) for StanLIR.
//
// Clones a preserved IrStage::High function and differentiates its selected
// result with respect to the chosen active parameters, returning a new High-
// stage function in the same Module with tangent parameters appended. Composes
// cleanly with build_reverse_ad for RoF (second-order H*v and mixed partials)
// and RoFoF (third-order contractions weighted by posterior covariance A).
//
// Fails closed with an explicit diagnostic on any unlisted or opaque op.
#ifndef STANLI_STANLIR_TANGENT_HPP
#define STANLI_STANLIR_TANGENT_HPP

#include <stanli/stanlir_module.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace stanli {
namespace ir {

struct TangentOptions {
  // Parameter indices in src_fn whose directional derivatives are carried.
  std::vector<uint32_t> active_params;
  // Whether the appended tangent parameters are themselves marked active
  // (kStaticVar / param_active = 1). Leave false for RoF / RoFoF.
  bool tangent_params_active = false;
  // Index of the scalar (or container) result in src_fn.results to output.
  uint32_t result_index = 0;
  // Role assigned to the emitted tangent function.
  FunctionRole role = FunctionRole::Callback;
};

struct TangentResult {
  bool ok = false;
  uint32_t fn_idx = kNone;
  // Parameter indices appended to fn_idx, aligned with opts.active_params.
  std::vector<uint32_t> tangent_param_indices;
  // ValueIds of the appended tangent parameters inside fn_idx.
  std::vector<ValueId> tangent_param_values;
  // Directional derivative value (sole result of fn_idx).
  ValueId out_tangent;
  std::string why;
};

// Builds a non-destructive forward-mode tangent function in `m` from `src_fn`
// (which must be at IrStage::High). The original function is never mutated.
TangentResult build_tangent_ir(Module& m, uint32_t src_fn,
                               const TangentOptions& opts);

}  // namespace ir
}  // namespace stanli

#endif
