// Unified static matrix-structure lattice (MatProp) for StanLIR and matrix
// kernels. Propagated forward in a single pass over ValueIds in
// stanlir_passes.cpp so consumers (OP_CHOLESKY, OP_GEMM, OP_QUAD_FORM_SYM)
// specialize automatically without ad-hoc pairwise producer/consumer matchers.
#ifndef STANLI_STANLIR_MATPROP_HPP
#define STANLI_STANLIR_MATPROP_HPP

#include <cstdint>

namespace stanli {

// Variant bit on OP_QUAD_FORM_SYM (bits 0 and 1 are vector-B and active):
// the left operand A is statically proven bit-for-bit symmetric (kMatExactSym),
// so qfs_bwd skips the O(n^2) runtime is_exact_symmetric(A) scan.
inline constexpr uint8_t kQfsExactSym = 4;

// Additional variant bits on OP_GEMM (bit 0 is kGemmLeftLowerTri in
// optable.hpp).
inline constexpr uint8_t kGemmLeftUpperTri = 1u << 1;
inline constexpr uint8_t kGemmRightLowerTri = 1u << 2;
inline constexpr uint8_t kGemmRightUpperTri = 1u << 3;
// Set when the triangular operand came through a scaling op (e.g. s * L or
// diag_pre_multiply(v, L)) whose scale is not statically proven finite, so
// 0 * Inf = NaN could appear in the structurally zero triangle; kernels check
// all_finite on that operand before skipping the zero triangle.
inline constexpr uint8_t kGemmCheckLeftFinite = 1u << 4;
inline constexpr uint8_t kGemmCheckRightFinite = 1u << 5;
// Set when the triangular operand's structurally zero triangle might have an
// observable adjoint (so gemm_bwd must compute the full dA/dB product instead
// of masking it to the triangle).
inline constexpr uint8_t kGemmFullTriAdj = 1u << 6;

inline constexpr uint8_t kGemmTriMask =
    1u | kGemmLeftUpperTri | kGemmRightLowerTri | kGemmRightUpperTri;

namespace ir {

// Static matrix-structure bitmask propagated forward over square matrix
// ValueIds. Every structural bit is guaranteed on all finite evaluations;
// kMatExactSym additionally guarantees bitwise M(i, j) == M(j, i) so callers
// may skip symmetry checks or reuse A * B for A' * B without changing bits.
enum MatProp : uint16_t {
  kMatNone = 0,
  kMatLowerTri = 1u << 0,   // M(i, j) == 0 for all i < j
  kMatUpperTri = 1u << 1,   // M(i, j) == 0 for all i > j
  kMatSymmetric = 1u << 2,  // Mathematically symmetric (up to FP rounding)
  kMatSymPosDef = 1u << 3,  // Symmetric positive definite
  kMatDiagonal = 1u << 4,   // M(i, j) == 0 for all i != j
  kMatExactSym = 1u << 5,   // Bitwise M(i, j) == M(j, i)
  kMatTriNeedsCheck =
      1u << 6,  // Zero triangle may hold NaN if scale is Inf/NaN
  kMatDeadZeroTriAdj =
      1u << 7  // Upstream backward ignores zero-triangle adjoint
};

inline constexpr MatProp operator|(MatProp a, MatProp b) noexcept {
  return static_cast<MatProp>(static_cast<uint16_t>(a) |
                              static_cast<uint16_t>(b));
}
inline constexpr MatProp operator&(MatProp a, MatProp b) noexcept {
  return static_cast<MatProp>(static_cast<uint16_t>(a) &
                              static_cast<uint16_t>(b));
}
inline constexpr MatProp operator~(MatProp a) noexcept {
  return static_cast<MatProp>(~static_cast<uint16_t>(a));
}
inline constexpr MatProp& operator|=(MatProp& a, MatProp b) noexcept {
  a = a | b;
  return a;
}
inline constexpr bool has_mat_prop(MatProp p, MatProp flag) noexcept {
  return (static_cast<uint16_t>(p) & static_cast<uint16_t>(flag)) != 0;
}

// Meet for control-flow merges or elementwise sums/differences of two square
// matrices: structural zeros and symmetry survive only when both inputs carry
// them. kMatTriNeedsCheck is joined (OR), kMatDeadZeroTriAdj is cleared.
inline constexpr MatProp mat_prop_meet(MatProp a, MatProp b) noexcept {
  constexpr uint16_t kStructMask =
      kMatLowerTri | kMatUpperTri | kMatSymmetric | kMatDiagonal | kMatExactSym;
  const uint16_t both =
      static_cast<uint16_t>(a) & static_cast<uint16_t>(b) & kStructMask;
  const uint16_t check = (static_cast<uint16_t>(a) | static_cast<uint16_t>(b)) &
                         static_cast<uint16_t>(kMatTriNeedsCheck);
  return static_cast<MatProp>(both | check);
}

// Propagation across scalar * M (or M * scalar). Preserves triangular,
// diagonal, and symmetry bits; sets kMatTriNeedsCheck unless the scalar is
// statically proven finite (to guard 0 * Inf = NaN in the zero triangle).
// Clears kMatDeadZeroTriAdj because the scalar backward multiplies dA by M.
inline constexpr MatProp mat_prop_scale(MatProp p, bool scale_finite) noexcept {
  constexpr uint16_t kKeep = kMatLowerTri | kMatUpperTri | kMatDiagonal |
                             kMatSymmetric | kMatExactSym | kMatTriNeedsCheck;
  uint16_t out = static_cast<uint16_t>(p) & kKeep;
  if (!scale_finite && (out & (kMatLowerTri | kMatUpperTri | kMatDiagonal)))
    out |= kMatTriNeedsCheck;
  return static_cast<MatProp>(out);
}

// Propagation across diag_pre_multiply(v, M) / diag_post_multiply(M, v).
// Preserves triangular and diagonal structure (not general symmetry).
inline constexpr MatProp mat_prop_diag_scale(MatProp p,
                                             bool scale_finite) noexcept {
  constexpr uint16_t kKeep =
      kMatLowerTri | kMatUpperTri | kMatDiagonal | kMatTriNeedsCheck;
  uint16_t out = static_cast<uint16_t>(p) & kKeep;
  if (!scale_finite && out != 0) out |= kMatTriNeedsCheck;
  return static_cast<MatProp>(out);
}

// Propagation across transpose(M): swaps Lower/Upper and preserves Diagonal,
// Symmetric, SymPosDef, ExactSym, kMatTriNeedsCheck, and kMatDeadZeroTriAdj.
inline constexpr MatProp mat_prop_transpose(MatProp p) noexcept {
  constexpr uint16_t kKeep = kMatDiagonal | kMatSymmetric | kMatSymPosDef |
                             kMatExactSym | kMatTriNeedsCheck |
                             kMatDeadZeroTriAdj;
  uint16_t out = static_cast<uint16_t>(p) & kKeep;
  if (has_mat_prop(p, kMatLowerTri)) out |= kMatUpperTri;
  if (has_mat_prop(p, kMatUpperTri)) out |= kMatLowerTri;
  return static_cast<MatProp>(out);
}

}  // namespace ir
}  // namespace stanli

#endif  // STANLI_STANLIR_MATPROP_HPP
