// MLIR-style inter-pass IR verifier for StanLIR modules.
//
// Enforces structural bounds, op-table stage/arity conformance, SSA
// single-definition and lexical dominance, region/Yield well-formedness,
// literal legality, and PostAD/Core adjoint & fold-compensation contracts.
#ifndef STANLI_STANLIR_VERIFY_HPP
#define STANLI_STANLIR_VERIFY_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>
#include <string>

namespace stanli {
namespace ir {

enum class IrStage : uint8_t { High, PostAD, Core };

inline constexpr const char* ir_stage_name(IrStage stage) {
  switch (stage) {
    case IrStage::High:
      return "High";
    case IrStage::PostAD:
      return "PostAD";
    case IrStage::Core:
      return "Core";
  }
  return "?";
}

struct VerifyError {
  std::string message;
  OpId op;
  RegionId region;
  FuncId func;
};

// Returns true when inter-pass verification is enabled: by default in debug
// builds (!NDEBUG) or when the
// STANLI_VERIFY_IR environment variable is set to a truthy value. Cached once.
bool verify_ir_enabled();

// Temporarily suppresses assert_module_valid / assert_function_valid on the
// calling thread (for tests that intentionally construct malformed IR to
// verify runtime or compiler rejection).
struct ScopedVerifyIrSuppress {
  bool prev;
  ScopedVerifyIrSuppress();
  ~ScopedVerifyIrSuppress();
  ScopedVerifyIrSuppress(const ScopedVerifyIrSuppress&) = delete;
  ScopedVerifyIrSuppress& operator=(const ScopedVerifyIrSuppress&) = delete;
};

// Verifies every function in `m` against `stage` (and cross-function PostAD
// contracts such as kRequiresCompensatedAdjoint). Returns true when valid.
bool verify_module(const Module& m, IrStage stage, VerifyError* err = nullptr,
                   const char* context = nullptr);

// Verifies a single function `fn_id` in `m` against `stage`. Useful for
// pre-AD pass drivers operating on one High function when other functions in
// `m` may already be PostAD.
bool verify_function(const Module& m, FuncId fn_id, IrStage stage,
                     VerifyError* err = nullptr, const char* context = nullptr);

// When verify_ir_enabled() is true, verifies `m` (or `fn_id`) and emits a
// diagnostic and aborts loudly with the exact pass name, stage, function,
// region, and OpId on any violation.
void assert_module_valid(const Module& m, IrStage stage, const char* pass_name);
void assert_function_valid(const Module& m, FuncId fn_id, IrStage stage,
                           const char* pass_name);

}  // namespace ir
}  // namespace stanli

#endif
