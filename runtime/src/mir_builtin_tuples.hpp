// Single source of truth for Stan library functions that return tuples.
// Shared by mir_reader.cpp, mir_desugar_complex.cpp, and stanlir_lower_mir.cpp.
#ifndef STANLI_MIR_BUILTIN_TUPLES_HPP
#define STANLI_MIR_BUILTIN_TUPLES_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace stanli {
namespace mir {

struct BuiltinTupleSpec {
  std::string_view name;
  size_t result_count;
  // Bit k is set when result k is complex on the complex overload.
  uint8_t complex_output_mask;
};

inline constexpr BuiltinTupleSpec kBuiltinTuples[] = {
    {"qr", 2, 0},
    {"qr_thin", 2, 0},
    {"eigendecompose_sym", 2, 0x3},
    {"eigendecompose", 2, 0x3},
    {"complex_schur_decompose", 2, 0x3},
    {"svd", 3, 0x5},
    {"csr_extract", 3, 0},
    {"generate_laplace_options", 6, 0},
    {"laplace_latent_solve", 2, 0},
    {"laplace_latent_solve_tol", 2, 0},
};

inline constexpr const BuiltinTupleSpec* find_builtin_tuple(
    std::string_view name) noexcept {
  for (const BuiltinTupleSpec& spec : kBuiltinTuples) {
    if (spec.name == name) return &spec;
  }
  return nullptr;
}

}  // namespace mir
}  // namespace stanli

#endif  // STANLI_MIR_BUILTIN_TUPLES_HPP
