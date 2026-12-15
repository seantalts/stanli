// Inlining of small fixed-size matrix kernels into scalar StanLIR
// (pass_inline_small_matrix, runtime/src/stanlir_small_matrix.cpp).
//
// A call of a matrix kernel whose extents are known when the program is
// lowered, and at most kSmallMatrixMaxDim, becomes the scalar ops that
// compute it: element reads (Extract), products and sums (Mul, Fma, Add),
// and one Concat that assembles the result. The reverse AD then
// differentiates those ops like any others, so every engine (the native
// JIT, the WASM JIT and the region interpreter) runs the product without a
// kernel call or a copy into kernel buffers.
//
// The ops and what they keep of Stan Math:
//
//   multiply (OP_GEMM, OP_MATVEC)    C(i,j) = sum_l A(i,l) B(l,j), in l order.
//   quad_form (OP_QUAD_FORM)         B' (A B), or a vector's b . (A b) or
//                                    (b' A) . b as the kernel's variant
//                                    associates it.
//   quad_form_sym (OP_QUAD_FORM_SYM) the same, then 0.5 * (C + C'), whose
//                                    pullback sends the result's adjoint to
//                                    C unchanged, as Stan Math's does. A call
//                                    whose A fails Stan Math's symmetry test
//                                    runs the kernel, which raises its error.
//   cholesky_decompose (OP_CHOLESKY) Eigen's unblocked LLT, column by
//                                    column. When A fails the symmetry test
//                                    or a pivot is not above kPivotMargin
//                                    times its diagonal entry (NaN and
//                                    infinity included), the kernel runs
//                                    instead: it raises Stan Math's error or
//                                    returns Stan Math's factor, with its
//                                    own pullback.
//   mdivide_left_tri_low             the reverse-mode overload's solve:
//     (OP_MDIVIDE_LEFT_TRI_LOW)      Eigen's triangular kernel, with each
//                                    update a product and then a
//                                    subtraction, and skipping no zero, so a
//                                    zero or non-finite diagonal gives the
//                                    same infinities and NaNs.
//   diag_pre_multiply and            v(i) * M(i,j) or v(j) * M(i,j), only
//   diag_post_multiply               in the pair that the lowering writes
//     (OP_DIAG_MULTIPLY, variant     for quad_form_diag(M, v) of at most
//     2 or 3)                        kSmallMatrixMaxDim rows: Stan Math's
//                                    v.asDiagonal() * M * v.asDiagonal()
//                                    multiplies var scalars and no
//                                    structural zero. A model's own call
//                                    keeps its kernel, whose pullback sums
//                                    the vector's adjoint in Stan Math's
//                                    order.
//
// Where the result can differ from Stan Math's:
//
//  - Values and gradients can differ in the last bits, because the scalar
//    ops sum in a fixed order and divide where Eigen multiplies by a
//    reciprocal.
//  - A triangular solve with a subnormal diagonal entry, |L(i,i)| below
//    about 5.6e-309, gives a finite quotient where Eigen's reciprocal
//    overflows and its product is infinite or NaN.
//  - Gradients at a point whose log density is infinite or NaN can hold an
//    infinity where Stan Math has a NaN, or the reverse, because the reverse
//    AD orders the operations differently. The sampler rejects such a point
//    without reading the gradient.
#ifndef STANLI_STANLIR_SMALL_MATRIX_HPP
#define STANLI_STANLIR_SMALL_MATRIX_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>

namespace stanli {
namespace ir {

struct PassOptions;

// The largest extent that an inlined call may have. A 6 x 6 product is 216
// multiply-adds in straight-line code.
inline constexpr int64_t kSmallMatrixMaxDim = 6;

// The most multiply-adds that one function's inlined calls may emit, each
// call counted once wherever it sits (a call in a loop body is one copy).
// It bounds the code that the JIT compiles. Measured on an M3 Ultra, an
// inlined op costs the native JIT about 5-6 us to compile: the corpus's
// largest user, ch14_m14_2 (four 4 x 4 x 4 products and a 4 x 4 Cholesky
// factor, about 330 multiply-adds), grows from 1610 to 3800 compiled ops
// and from 14 to 27 ms of compile time. 1024 bounds the cost to about 40 ms.
inline constexpr int64_t kSmallMatrixFlopBudget = 1024;

// Replaces each eligible call in function fn_idx (not a Fwd, Bwd, Jvp or
// FwdBwd function) and then folds, merges and removes what the inlined ops
// leave. Returns the number of calls replaced.
int pass_inline_small_matrix(Module& m, uint32_t fn_idx,
                             const PassOptions& opt);

}  // namespace ir
}  // namespace stanli

#endif
