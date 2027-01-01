#ifndef STANLI_JIT_BLAS_HPP
#define STANLI_JIT_BLAS_HPP

// Pure-double column-major BLAS/LAPACK primitives driven by a process-once
// veclift-JIT BLIS gebp register micro-kernel (runtime/src/jit_blas.cpp).
//
// Zero AOT SIMD flags, zero Eigen dependency in this header, zero thread_local
// destructors. Falls back cleanly (active() == false, functions return false
// or -1) when STANLI_DISABLE_JIT_BLAS / STANLI_NO_JIT_BLAS / STANLI_NO_JIT is
// set or when the JIT is not built (e.g. WASM or builds with
// STANLI_ENABLE_JIT=OFF).
//
// Deliberately NOT gated on STANLI_DISABLE_JIT: that switch selects the
// StanLIR bytecode interpreter vs the model JIT, and both must call the same
// matrix kernels so parity checks (check_jit_bits.py, test_wheel_jit.py) and
// mid-run interpreter->JIT handoffs remain bit-identical.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <stanli/stanli_jit.h>
#include <veclift/blas.hpp>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__) && \
    !defined(STANLI_HAS_JIT_BLAS)
#define STANLI_HAS_JIT_BLAS 1
#endif

namespace stanli {
namespace jit_blas {

using veclift::blas::buffers_overlap;
using veclift::blas::Info;
using veclift::blas::Thresholds;
using veclift::blas::thresholds;

// Returns true when the JIT micro-kernel is compiled/available and not disabled
// by STANLI_DISABLE_JIT_BLAS, STANLI_NO_JIT_BLAS, or STANLI_NO_JIT.
bool active() noexcept;

// Metadata for the installed micro-kernels (triggers lazy one-time compilation
// if not yet initialized and not disabled).
Info info() noexcept;

// Compiles the gebp micro-kernel for an explicit target name (e.g.
// "x64-avx512", "x64-avx2", "x64-sse2", "a64-neon") without installing or
// executing it. mr/nr = 0 selects the target's default tile. Used by tests to
// verify codegen and register-allocator spill counts on cross targets.
Info compile_info(const char* target_name, int mr = 0, int nr = 0) noexcept;

// Kernel dispatch predicates. Always return false when active() is false.
bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept;
bool use_gemv(int64_t m, int64_t n) noexcept;
bool use_trmm(int64_t m, int64_t n) noexcept;
bool use_cholesky(int64_t n) noexcept;
bool use_tri_solve(int64_t n, int64_t k) noexcept;
bool use_qr(int64_t m, int64_t n) noexcept;
bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept;

// ---- BLAS-2 / BLAS-3 / LAPACK entry points (column-major double) -----------
// All bool-returning routines return false if the JIT micro-kernel is
// unavailable (so callers can fall back to Eigen/C++).

// y = alpha * op(A) * x + beta * y (A is m x n; beta == 0 never reads y).
bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y);

// Canonical small-GEMV primitives matching veclift::blas::emit_small_gemv_*.
bool small_gemv_fwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* x_vec, double* out) noexcept;
bool small_gemv_bwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* d, double* adj) noexcept;
bool small_gemv_outer(int64_t rows, int64_t cols, const double* u,
                      const double* v, double* adj) noexcept;

// C = alpha * op(A) * op(B) + beta * C
// When beta == 0.0, C is not read before overwriting (NaN in C never leaks).
// Safe when C aliases A or B.
bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);

// Symmetric rank-k update (touches only the requested triangle of C):
//   trans=false: C = alpha * A * A^T + beta * C   (A is n x k)
//   trans=true:  C = alpha * A^T * A + beta * C   (A is k x n)
bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc);

// Triangular solve (in place on B, size m x n):
//   left=true:  op(A) * X = alpha * B   (A is m x m)
//   left=false: X * op(A) = alpha * B   (A is n x n)
bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);

// Convenience alias matching dense_blas.hpp for lower non-unit TRSM.
inline bool trsm_lower(bool left, bool trans, int64_t m, int64_t n,
                       double alpha, const double* l, int64_t ldl, double* b,
                       int64_t ldb) {
  return trsm(left, true, trans, false, m, n, alpha, l, ldl, b, ldb);
}

// General triangular multiply (in place on B, size m x n):
//   left=true:  B = alpha * op(A) * B   (A is m x m)
//   left=false: B = alpha * B * op(A)   (A is n x n)
bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);

// Triangular multiply (left, lower, non-unit): B = alpha * op(L) * B
inline bool trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                            const double* l, int64_t ldl, double* b,
                            int64_t ldb) {
  return trmm(true, true, trans, false, m, n, alpha, l, ldl, b, ldb);
}

// Symmetric matrix multiply (left, lower): C = alpha * S * B + beta * C
// Reads only the lower triangle of S (m x m).
bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc);

// Blocked lower Cholesky factorization A = L * L^T in place (lower triangle).
// Returns 0 on success, >0 (1-based index of failing pivot) if not positive
// definite, or -1 if the JIT micro-kernel is unavailable.
int potrf_lower(int64_t n, double* a, int64_t lda);

// Blocked Householder QR (compact WY representation) of m x n column-major A.
// On exit, R occupies the upper triangle of A, elementary Householder vectors
// occupy the strict lower triangle (unit implicit diagonal), and tau[0..min-1]
// holds the scalar reflector weights. Returns 0 on success, -1 if unavailable.
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau);

// Generates the first k columns of Q (m x k, k <= n <= m) in place in the
// first k columns of A from the output (A, tau) of geqrf.
// Returns 0 on success, -1 if unavailable.
int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau);

// Applies orthogonal Q (or Q^T) from geqrf's compact WY Householder reflectors
// to m x n matrix C in place. Returns 0 on success, -1 if unavailable.
int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc);

}  // namespace jit_blas
}  // namespace stanli

#endif  // STANLI_JIT_BLAS_HPP
