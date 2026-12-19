#ifndef STANLI_JIT_SMALL_LINALG_HPP
#define STANLI_JIT_SMALL_LINALG_HPP

// Register-resident (n = 1..4) and stack-scratch (n = 5..16) veclift-JIT
// small-matrix linear algebra micro-kernels (runtime/src/jit_small_linalg.cpp).
//
// Zero AOT SIMD flags, zero Eigen dependency in this header, zero heap scratch,
// zero std::call_once / mutexes / thread_local destructors. Process-once
// initialization uses a fork-safe atomic state machine keyed on veclift's fork
// epoch (updated by a load-time pthread_atfork handler; single atomic load on
// the hot path, zero syscall).
//
// Falls back cleanly (active() == false, functions return -1 or non-zero)
// when STANLI_DISABLE_JIT_SMALL_LINALG / STANLI_NO_JIT_SMALL_LINALG /
// STANLI_NO_JIT is set or when the JIT is not built (e.g. WASM or builds with
// STANLI_ENABLE_JIT=OFF).
//
// Deliberately NOT gated on STANLI_DISABLE_JIT so the StanLIR bytecode
// interpreter and model JIT always execute identical matrix kernels.

#include <cstddef>
#include <cstdint>

#include <stanli/stanli_jit.h>

#if !defined(STANLI_NO_JIT) && !defined(__wasm__) && \
    !defined(__EMSCRIPTEN__) && !defined(STANLI_HAS_JIT_SMALL_LINALG)
#define STANLI_HAS_JIT_SMALL_LINALG 1
#endif

namespace stanli {
namespace jit_small_linalg {

inline constexpr int64_t kMaxDim = 16;

struct Info {
  bool available = false;
  int lanes = 0;
  bool has_fma = false;
  int max_spills = -1;
  size_t total_code_bytes = 0;
  int num_kernels = 0;
  const char* target_name = "none";
};

// Returns true when the small-matrix JIT kernels are compiled/available and
// not disabled by environment variable.
bool active() noexcept;

// Metadata for the installed kernels (triggers lazy one-time compilation).
Info info() noexcept;

// Returns true when order n is supported (1 <= n <= kMaxDim) and active().
bool can_handle(int64_t n) noexcept;

// All routines use column-major storage and return:
//   0  on success
//   1  when caller should fall back to Eigen / Stan Math (e.g. non-symmetric,
//      non-positive-definite, zero/tiny pivot, non-finite, or extreme scale)
//  -1  when the JIT backend is unavailable or dimensions are out of range

// Lower Cholesky factorization A = L * L^T (n x n).
// Checks symmetry (|a(i,j) - a(j,i)| <= sym_tol), finiteness, positive pivots,
// and diagonal cancellation ratio. Zeroes the strict upper triangle of L.
// Safe when l == a.
int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol = 1e-8) noexcept;

// Unblocked Cholesky reverse pass (1 <= n <= kMaxDim):
// given lower factor L (n x n) and output adjoint out_adj (n x n), accumulates
// the input adjoint into the lower triangle of in_adj (n x n).
int chol_bwd(int64_t n, const double* l, int64_t ldl, const double* out_adj,
             int64_t ld_out, double* in_adj, int64_t ld_in) noexcept;

// SPD left solve: A * X = B, where A is n x n and B, X are n x k.
// Checks symmetry (<= sym_tol), finiteness, and positive definiteness of A.
// Rejects k <= 0 with -1. Safe when x == b.
int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol = 1e-8) noexcept;

// SPD right solve: X * A = B, where A is n x n and B, X are k x n.
// Solves directly on rows of B without transposing B or X.
// Checks symmetry (<= sym_tol), finiteness, and positive definiteness of A.
// Rejects k <= 0 with -1. Safe when x == b.
int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol = 1e-8) noexcept;

// SPD left solve backward: given A (n x n, lower triangle read), X (n x k),
// and output adjoint G (n x k), accumulates:
//   if dividend_var && adj_b: adj_b += A^{-1} G
//   if divisor_var  && adj_a: adj_a -= (A^{-1} G) X^T
int spd_solve_left_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* x, int64_t ldx, const double* g,
                       int64_t ldg, bool divisor_var, bool dividend_var,
                       double* adj_a, int64_t ld_aa, double* adj_b,
                       int64_t ld_ab) noexcept;

// SPD right solve backward: given A (n x n, lower triangle read), X (k x n),
// and output adjoint G (k x n), accumulates (without transposing):
//   if dividend_var && adj_b: adj_b += G A^{-1}
//   if divisor_var  && adj_a: adj_a -= (G A^{-1})^T X
int spd_solve_right_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* x, int64_t ldx, const double* g,
                        int64_t ldg, bool divisor_var, bool dividend_var,
                        double* adj_a, int64_t ld_aa, double* adj_b,
                        int64_t ld_ab) noexcept;

// Triangular solve in place on B:
//   left=true:  op(A) * X = B  (A is n x n, B is n x k)
//   left=false: X * op(A) = B  (A is n x n, B is k x n)
// Returns 1 (fallback) if any pivot is zero or non-finite.
int trsm(bool left, bool lower, bool trans, bool unit, int64_t n, int64_t k,
         const double* a, int64_t lda, double* b, int64_t ldb) noexcept;

// Householder QR factorization in place on m x n A (m >= n, 1 <= n <= kMaxDim).
// Standard Eigen/LAPACK compact representation: R in upper triangle, unit-
// implicit Householder vectors in strict lower triangle, tau[0..n-1] scalars.
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept;

// Generates the first n columns of Q (m x n, m >= n, 1 <= n <= kMaxDim) in
// place from (A, tau) produced by geqrf.
int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept;

// Active plain left solve forward via Householder QR: A * X = B.
// A is n x n, B and X are n x k. Optionally saves packed QR (n x n, col-major)
// to qr_out and Householder coefficients (n) to tau_out in Eigen's exact
// format (both must be non-null to save).
int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out = nullptr, double* tau_out = nullptr) noexcept;

// Active plain left solve backward via Householder QR:
//   Y = A^{-T} G,  adj_b += Y (if dividend_var),  adj_a -= Y * X^T (if
//   divisor_var).
// When qr_in and tau_in are both non-null, reuses saved factors directly.
int qr_solve_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* x, int64_t ldx, const double* g, int64_t ldg,
                 const double* qr_in, const double* tau_in, bool divisor_var,
                 bool dividend_var, double* adj_a, int64_t ld_aa, double* adj_b,
                 int64_t ld_ab) noexcept;

// Direct single-vector multi_normal_cholesky_lpdf forward + scratch partials:
// Caller must already have validated y/mu/L sizes, mu finite, and y not-NaN.
// Writes partials to scratch (layout: [d_y (n), d_mu (n), d_L (n*n)]) when
// record is true, and returns logp in *out_logp. Returns 1 to fall back on
// non-finite intermediates (so exact Stan Math Inf/NaN handling runs).
int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept;

}  // namespace jit_small_linalg
}  // namespace stanli

#endif  // STANLI_JIT_SMALL_LINALG_HPP
