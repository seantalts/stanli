// Single source of truth for Stan library tuple signatures and complex linear
// algebra / decomposition layouts. Shared by mir_reader.cpp,
// mir_desugar_complex.cpp, and stanlir_lower_mir.cpp.
#ifndef STANLI_MIR_BUILTIN_TUPLES_HPP
#define STANLI_MIR_BUILTIN_TUPLES_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace stanli {
namespace mir {

struct BuiltinTupleSpec {
  std::string_view name;
  size_t result_count;
};

inline constexpr BuiltinTupleSpec kBuiltinTuples[] = {
    {"qr", 2},
    {"qr_thin", 2},
    {"eigendecompose_sym", 2},
    {"eigendecompose", 2},
    {"complex_schur_decompose", 2},
    {"svd", 3},
    {"csr_extract", 3},
    {"generate_laplace_options", 6},
    {"laplace_latent_solve", 2},
    {"laplace_latent_solve_tol", 2},
};

inline constexpr const BuiltinTupleSpec* find_builtin_tuple(
    std::string_view name) noexcept {
  for (const BuiltinTupleSpec& spec : kBuiltinTuples) {
    if (spec.name == name) return &spec;
  }
  return nullptr;
}

// Sub-opcodes carried in FnComplexLinalg's first integer argument.
enum class ComplexLinalgKind : int32_t {
  Fft = 0,
  MdivideRight = 1,
  Sylvester = 2,
  Schur = 3,
  Eigen = 4,
  EigenSym = 5,
  Svd = 6,
};

enum class DecompDim : uint8_t { Rows, Cols, MinRC };
enum class DecompLeaf : uint8_t { Vector, Matrix };

struct DecompOutputSlot {
  DecompLeaf leaf = DecompLeaf::Vector;
  bool complex = true;
  DecompDim rows = DecompDim::Rows;
  DecompDim cols = DecompDim::Cols;  // Matrix only.

  constexpr int64_t eval_dim(DecompDim d, int64_t r, int64_t c) const noexcept {
    if (d == DecompDim::Rows) return r;
    if (d == DecompDim::Cols) return c;
    return r < c ? r : c;
  }

  constexpr int64_t element_count(int64_t r, int64_t c) const noexcept {
    const int64_t nr = eval_dim(rows, r, c);
    return leaf == DecompLeaf::Matrix ? nr * eval_dim(cols, r, c) : nr;
  }
};

struct ComplexDecompSpec {
  std::string_view name;
  ComplexLinalgKind kind;
  uint8_t mode;  // 0 = full tuple, 1..3 = single output component
  bool accepts_real_input;
  bool requires_square;
  bool preserve_empty_dims;
  uint8_t n_slots;
  DecompOutputSlot slots[3];

  constexpr size_t flat_target_count() const noexcept {
    size_t n = 0;
    for (uint8_t i = 0; i < n_slots; ++i) n += slots[i].complex ? 2u : 1u;
    return n;
  }

  constexpr bool needs_min_dim() const noexcept {
    for (uint8_t i = 0; i < n_slots; ++i) {
      if (slots[i].rows == DecompDim::MinRC ||
          (slots[i].leaf == DecompLeaf::Matrix &&
           slots[i].cols == DecompDim::MinRC))
        return true;
    }
    return false;
  }

  constexpr int64_t packed_len(int64_t r, int64_t c) const noexcept {
    int64_t total = 0;
    for (uint8_t i = 0; i < n_slots; ++i) {
      const int64_t elems = slots[i].element_count(r, c);
      total += (slots[i].complex ? 2 : 1) * elems;
    }
    return total;
  }
};

inline constexpr DecompOutputSlot kCxMatRC{DecompLeaf::Matrix, true,
                                           DecompDim::Rows, DecompDim::Cols};
inline constexpr DecompOutputSlot kCxVecR{DecompLeaf::Vector, true,
                                          DecompDim::Rows, DecompDim::Rows};
inline constexpr DecompOutputSlot kCxMatRK{DecompLeaf::Matrix, true,
                                           DecompDim::Rows, DecompDim::MinRC};
inline constexpr DecompOutputSlot kReVecK{DecompLeaf::Vector, false,
                                          DecompDim::MinRC, DecompDim::MinRC};
inline constexpr DecompOutputSlot kCxMatCK{DecompLeaf::Matrix, true,
                                           DecompDim::Cols, DecompDim::MinRC};

inline constexpr ComplexDecompSpec kComplexDecomps[] = {
    // Full tuple decompositions (mode 0).
    {"complex_schur_decompose",
     ComplexLinalgKind::Schur,
     0,
     true,
     true,
     true,
     2,
     {kCxMatRC, kCxMatRC, {}}},
    {"eigendecompose",
     ComplexLinalgKind::Eigen,
     0,
     true,
     true,
     false,
     2,
     {kCxMatRC, kCxVecR, {}}},
    {"eigendecompose_sym",
     ComplexLinalgKind::EigenSym,
     0,
     false,
     true,
     false,
     2,
     {kCxMatRC, kCxVecR, {}}},
    {"svd",
     ComplexLinalgKind::Svd,
     0,
     false,
     false,
     false,
     3,
     {kCxMatRK, kReVecK, kCxMatCK}},
    // Single-output decompositions (modes 1..3).
    {"complex_schur_decompose_t",
     ComplexLinalgKind::Schur,
     1,
     true,
     true,
     true,
     1,
     {kCxMatRC, {}, {}}},
    {"complex_schur_decompose_u",
     ComplexLinalgKind::Schur,
     2,
     true,
     true,
     true,
     1,
     {kCxMatRC, {}, {}}},
    {"eigenvalues",
     ComplexLinalgKind::Eigen,
     1,
     true,
     true,
     false,
     1,
     {kCxVecR, {}, {}}},
    {"eigenvectors",
     ComplexLinalgKind::Eigen,
     2,
     true,
     true,
     false,
     1,
     {kCxMatRC, {}, {}}},
    {"eigenvalues_sym",
     ComplexLinalgKind::EigenSym,
     1,
     false,
     true,
     false,
     1,
     {kCxVecR, {}, {}}},
    {"eigenvectors_sym",
     ComplexLinalgKind::EigenSym,
     2,
     false,
     true,
     false,
     1,
     {kCxMatRC, {}, {}}},
    {"singular_values",
     ComplexLinalgKind::Svd,
     1,
     false,
     false,
     false,
     1,
     {kReVecK, {}, {}}},
    {"svd_U",
     ComplexLinalgKind::Svd,
     2,
     false,
     false,
     false,
     1,
     {kCxMatRK, {}, {}}},
    {"svd_V",
     ComplexLinalgKind::Svd,
     3,
     false,
     false,
     false,
     1,
     {kCxMatCK, {}, {}}},
};

inline constexpr const ComplexDecompSpec* find_complex_decomp(
    std::string_view name) noexcept {
  for (const ComplexDecompSpec& spec : kComplexDecomps) {
    if (spec.name == name) return &spec;
  }
  return nullptr;
}

inline constexpr const ComplexDecompSpec* find_complex_decomp(
    ComplexLinalgKind kind, uint8_t mode) noexcept {
  for (const ComplexDecompSpec& spec : kComplexDecomps) {
    if (spec.kind == kind && spec.mode == mode) return &spec;
  }
  return nullptr;
}

// Keep tuple result counts and mode-0 complex decomposition layouts in sync.
constexpr bool complex_decomp_tuple_counts_match() noexcept {
  for (const ComplexDecompSpec& spec : kComplexDecomps) {
    if (spec.mode != 0) continue;
    const BuiltinTupleSpec* ts = find_builtin_tuple(spec.name);
    if (!ts || ts->result_count != spec.n_slots) return false;
  }
  return true;
}
static_assert(complex_decomp_tuple_counts_match(),
              "kComplexDecomps mode-0 entries must match kBuiltinTuples");

}  // namespace mir
}  // namespace stanli

#endif  // STANLI_MIR_BUILTIN_TUPLES_HPP
