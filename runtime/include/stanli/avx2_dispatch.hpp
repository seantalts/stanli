// Selective runtime AVX2 dispatch (non-FMA) for hot dense linear algebra and GP
// kernels on x86-64 GCC/Clang (Linux and Windows MinGW).
//
// Keeps the rest of the runtime 100% baseline x86-64 (SSE2) compatible for
// pre-2013 CPUs and small-matrix code. Every AVX2 instruction lives in
// runtime/kernels/avx2_dispatch_kernels.cpp inside namespace stanli::avx2.
// Non-FMA preserves IEEE mul+add rounding parity with baseline SSE2 Eigen.
// Honors STANLI_DISABLE_AVX2=1 for testing/fallback. No-op on ARM64, WASM,
// MSVC, and CRAN source builds.
#ifndef STANLI_AVX2_DISPATCH_HPP
#define STANLI_AVX2_DISPATCH_HPP

#include <cstddef>
#include <cstdint>

#if defined(STANLI_HAS_AVX2_DISPATCH) &&                                     \
    (defined(__x86_64__) || defined(_M_X64)) &&                              \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#define STANLI_AVX2_DISPATCH_ACTIVE 1
#endif

namespace stanli {
namespace avx2 {

// Defined once in runtime/kernels/matrix_factor.cpp (baseline x86-64 /
// portable on all targets) so runtime, IR, and test TUs share one ODR-safe
// definition regardless of private compile definitions.
bool available() noexcept;

// Vectorized table-driven exp matching block_math::exp_tab_vec (<= 1 ULP).
// Declared unconditionally so inline callers in block_math_prim.hpp share one
// ODR-safe definition across runtime, IR, and test TUs (stubbed when
// !STANLI_AVX2_DISPATCH_ACTIVE, unreachable since available() is false).
void exp_tab_vec(const double* in, double* out, size_t n) noexcept;

#ifdef STANLI_AVX2_DISPATCH_ACTIVE

// Pairwise squared Euclidean distance sum_{k=0}^{d-1} (a[k] - b[k])^2.
double gp_sq_dist(const double* a, const double* b, int64_t d) noexcept;

// Scales isotropic GP pair distances/d2 into exp() arguments.
// kind: 0 = exp_quad (d2 * s), 1 = exponential (dist * s),
//       2/3 = matern32/matern52 (-(s * dist)).
void gp_iso_eval_arg(int kind, size_t pairs, double s, const double* src,
                     double* arg) noexcept;

// Column-major dense GEMM: out = beta * out + alpha * op(a) * op(b).
// Caller guarantees non-overlapping output and valid dimensions.
void dgemm_into(double* out, int64_t m, int64_t n, int64_t k, const double* a,
                int64_t lda, bool trans_a, const double* b, int64_t ldb,
                bool trans_b, double alpha, double beta) noexcept;

// Column-major dense GEMV: out += alpha * op(a) * b (contiguous b, out).
void dgemv_into(double* out, int64_t m, int64_t k, const double* a, int64_t lda,
                bool trans_a, const double* b, double alpha) noexcept;

// Lower Cholesky factorization A = L * L^T in place on column-major n x n A.
// Zeroes strict upper triangle on success; returns false on non-finite or <= 0
// pivot so callers fall back cleanly to Eigen for error reporting.
bool cholesky_lower_inplace(double* a, int64_t n) noexcept;

#endif  // STANLI_AVX2_DISPATCH_ACTIVE

}  // namespace avx2
}  // namespace stanli

#endif  // STANLI_AVX2_DISPATCH_HPP
