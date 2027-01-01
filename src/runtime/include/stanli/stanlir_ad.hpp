// StanLIR core pass and reverse-mode AD entry points.
#ifndef STANLI_STANLIR_AD_HPP
#define STANLI_STANLIR_AD_HPP

#include <stanli/stanlir_module.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace ir {

enum class AdMode : uint8_t {
  Joint,
  SplitSingle,
  SplitMulti,
};

struct AdOptions {
  bool multi_sweep = false;
  bool run_cleanup = true;
  // Contract multiplies into their adds (contract_fma).
  bool contract_fma = true;
  // Emit one joint FunctionRole::FwdBwd function instead of separate Fwd/Bwd.
  bool joint = false;
  // Enable reverse-AD tape rematerialization (plan_remat / plan_remat_alu).
  bool enable_remat = true;

  AdMode mode() const {
    if (joint && multi_sweep)
      throw std::logic_error(
          "StanLIR: joint FwdBwd does not support multi_sweep");
    if (joint) return AdMode::Joint;
    return multi_sweep ? AdMode::SplitMulti : AdMode::SplitSingle;
  }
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

}  // namespace ir
}  // namespace stanli

#endif
