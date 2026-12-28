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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <stanli/stanli_jit.h>
#include <veclift/blas.hpp>

#if !defined(STANLI_NO_JIT) && !defined(__wasm__) && \
    !defined(__EMSCRIPTEN__) && !defined(STANLI_HAS_JIT_SMALL_LINALG)
#define STANLI_HAS_JIT_SMALL_LINALG 1
#endif

namespace stanli {
namespace jit_small_linalg {

using veclift::blas::small::Info;
using veclift::blas::small::kMaxDim;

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

// Lower Cholesky factorization A = L * L^T (n x n, 1 <= n <= 4, lda == n,
// ldl == n; returns -1 otherwise).
// Checks symmetry (|a(i,j) - a(j,i)| <= sym_tol), finiteness, positive pivots,
// and diagonal cancellation ratio. Zeroes the strict upper triangle of L.
// Safe when l == a.
int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol = 1e-8) noexcept;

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

// Canonical single-vector multi_normal_cholesky_lpdf forward + scratch partials
// for 1 <= n <= 4 (returns 0 on success, 1 to fall back on subnormal/non-finite
// pivots or non-finite logp/partials without mutating scratch or *out_logp, and
// -1 when n is outside [1, 4]). Pure portable C++; does not depend on the JIT.
// Caller must already have validated y/mu/L sizes, mu finite, y not-NaN, and
// !(propto && mask == 0), and supplies the scalar log callable (e.g.
// block_math::log_scalar) so this header stays free of block_math_prim.hpp.
// Scratch layout when record is true: [d_y (n), d_mu (n), d_L (n*n)].
namespace detail {

// Matches stan::math::NEG_LOG_SQRT_TWO_PI (-std::log(root_two_pi)) bit-for-bit.
constexpr double kNegLogSqrtTwoPi = -0.91893853320467274178032973640562;

template <int N, typename LogFn>
inline int mnc_fwd_small_n(const double* __restrict y,
                           const double* __restrict mu,
                           const double* __restrict l, unsigned mask,
                           bool propto, bool record, double* __restrict scratch,
                           double* out_logp, LogFn log_fn) noexcept {
  double L[N][N];
  double h[N];
  for (int c = 0; c < N; ++c)
    for (int r = c; r < N; ++r) L[r][c] = l[r + c * N];
  for (int i = 0; i < N; ++i) {
    if (!std::isfinite(L[i][i]) || L[i][i] < 1e-300) return 1;
    h[i] = y[i] - mu[i];
  }
  for (int r = 0; r < N; ++r) {
    double acc = h[r];
    for (int c = 0; c < r; ++c) acc -= L[r][c] * h[c];
    h[r] = acc / L[r][r];
  }
  double quad = 0.0;
  for (int i = 0; i < N; ++i) quad += h[i] * h[i];
  double logp = propto ? 0.0 : kNegLogSqrtTwoPi * N;
  if (!propto || (mask & 4u)) {
    double log_det = 0.0;
    for (int i = 0; i < N; ++i) log_det += log_fn(L[i][i]);
    logp -= log_det;
  }
  logp += -0.5 * quad;
  if ((mask & 4u) && !std::isfinite(logp)) return 1;
  if (record) {
    double s[N];
    for (int i = 0; i < N; ++i) s[i] = h[i];
    for (int r = N - 1; r >= 0; --r) {
      double acc = s[r];
      for (int c = r + 1; c < N; ++c) acc -= L[c][r] * s[c];
      s[r] = acc / L[r][r];
    }
    if (mask & 4u) {
      double invL[N][N]{};
      for (int c = 0; c < N; ++c) {
        invL[c][c] = 1.0 / L[c][c];
        for (int r = c + 1; r < N; ++r) {
          double acc = 0.0;
          for (int p = c; p < r; ++p) acc += L[r][p] * invL[p][c];
          invL[r][c] = (-acc) / L[r][r];
        }
      }
      double pbuf[N * N];
      for (int c = 0; c < N; ++c)
        for (int r = 0; r < N; ++r) {
          const double pv = s[r] * h[c] - invL[c][r];
          if (!std::isfinite(pv)) return 1;
          pbuf[r + c * N] = pv;
        }
      for (int i = 0; i < N; ++i)
        if (!std::isfinite(s[i])) return 1;
      std::copy_n(pbuf, N * N, scratch + 2 * N);
    } else {
      std::fill_n(scratch + 2 * N, N * N, 0.0);
    }
    for (int i = 0; i < N; ++i) {
      scratch[i] = (mask & 1u) ? -s[i] : 0.0;
      scratch[N + i] = (mask & 2u) ? s[i] : 0.0;
    }
  }
  *out_logp = logp;
  return 0;
}

}  // namespace detail

template <typename LogFn>
inline int mnc_fwd_small(int64_t n, const double* y, const double* mu,
                         const double* l, unsigned mask, bool propto,
                         bool record, double* scratch, double* out_logp,
                         LogFn log_fn) noexcept {
  switch (n) {
    case 1:
      return detail::mnc_fwd_small_n<1>(y, mu, l, mask, propto, record, scratch,
                                        out_logp, log_fn);
    case 2:
      return detail::mnc_fwd_small_n<2>(y, mu, l, mask, propto, record, scratch,
                                        out_logp, log_fn);
    case 3:
      return detail::mnc_fwd_small_n<3>(y, mu, l, mask, propto, record, scratch,
                                        out_logp, log_fn);
    case 4:
      return detail::mnc_fwd_small_n<4>(y, mu, l, mask, propto, record, scratch,
                                        out_logp, log_fn);
    default:
      return -1;
  }
}

// Direct single-vector multi_normal_cholesky_lpdf forward + scratch partials
// (1 <= n <= 4; returns -1 for n > 4 or when disabled by env/build):
// Thin checked wrapper over mnc_fwd_small() that also handles null checks and
// propto && mask == 0.
int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept;

}  // namespace jit_small_linalg
}  // namespace stanli

#endif  // STANLI_JIT_SMALL_LINALG_HPP
