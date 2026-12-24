// Optional Layer 2: process-once veclift-JIT BLAS/LAPACK primitives and
// small-matrix (n = 1..16) linear algebra micro-kernels.
//
// Zero external dependencies beyond C++17 stdlib and veclift Layer 1/Layer 2.
// All routines use column-major double storage, fork-safe lock-free
// initialization (veclift::OnceCache), and zero thread_local destructors.
#ifndef VECLIFT_BLAS_HPP
#define VECLIFT_BLAS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace veclift {
#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                    \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
class Builder;
struct MemTag;
struct Value;
#endif
namespace blas {

struct Info {
  bool available = false;
  int mr = 0;
  int nr = 0;
  int lanes = 0;
  bool has_fma = false;
  int spills_beta0 = -1;
  int spills_betagen = -1;
  size_t code_bytes_beta0 = 0;
  size_t code_bytes_betagen = 0;
  const char* target_name = "none";
};

struct Thresholds {
  int64_t gemm_min_dim = 8;
  int64_t gemm_min_ops = 32768;  // m * n * k
  int64_t gemv_min_rows = 16;
  int64_t gemv_min_cols = 4;
  int64_t trmm_min_dim = 25;    // d > 24 (matches trmm_rec base case)
  int64_t cholesky_min_n = 65;  // n > 64 (matches potrf_lower base case)
  int64_t qr_min_dim = 48;
  int64_t ormqr_min_dim = 1;
};

inline bool buffers_overlap(const double* a, int64_t na, const double* b,
                            int64_t nb) noexcept {
  if (na <= 0 || nb <= 0 || a == nullptr || b == nullptr) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto a1 = a0 + static_cast<std::uintptr_t>(na) * sizeof(double);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  const auto b1 = b0 + static_cast<std::uintptr_t>(nb) * sizeof(double);
  return a0 < b1 && b0 < a1;
}

inline const Thresholds& thresholds() noexcept {
  static const Thresholds t{};
  return t;
}

// Pure-C++ unblocked column-major BLAS/LAPACK primitives compiled
// unconditionally with zero JIT, thread, or executable-memory dependency.
// Safe with beta == 0 (never reads destination), exact IEEE 0/0 -> NaN in
// trsm/trsv, and overflow/subnormal-safe Householder reflectors in geqrf.
namespace unblocked {

void scale_col_major(int64_t m, int64_t n, double beta, double* c,
                     int64_t ldc) noexcept;
void scale_tri(bool lower, int64_t n, double beta, double* c,
               int64_t ldc) noexcept;
int64_t mat_span(bool trans, int64_t rows, int64_t cols, int64_t ld) noexcept;

void gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);
void gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y);
void ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda);
void syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c,
          int64_t ldc) noexcept;
void trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b,
          int64_t ldb) noexcept;
void trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b,
          int64_t ldb) noexcept;
void trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) noexcept;
void trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) noexcept;
int potrf_lower(int64_t n, double* a, int64_t lda) noexcept;
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept;
int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) noexcept;

}  // namespace unblocked

bool active() noexcept;
Info info() noexcept;
Info compile_info(const char* target_name, int mr = 0, int nr = 0) noexcept;

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept;
bool use_gemv(int64_t m, int64_t n) noexcept;
bool use_trmm(int64_t m, int64_t n) noexcept;
bool use_cholesky(int64_t n) noexcept;
bool use_qr(int64_t m, int64_t n) noexcept;
bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept;

// Level 2 BLAS (column-major double).
// y = alpha * op(A) * x + beta * y (A is m x n; beta == 0 never reads y).
bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y);

// Canonical small-GEMV primitives for contiguous column-major X (rows x cols):
//   small_gemv_fwd:   out[0..rows)     = X * x[0..cols)
//   small_gemv_bwd:   adj[0..cols)    += X^T * d[0..rows)
//   small_gemv_outer: adj[0..rows*cols) += u[0..rows) * v[0..cols)^T
// Buffers must not overlap. Both these runtime entries and emit_small_gemv_*
// below emit the exact same veclift IR at full host SIMD width and FMA, so
// interpreter and model-JIT callers remain bit-identical by construction.
bool small_gemv_fwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* x_vec, double* out) noexcept;
bool small_gemv_bwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* d, double* adj) noexcept;
bool small_gemv_outer(int64_t rows, int64_t cols, const double* u,
                      const double* v, double* adj) noexcept;

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                    \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
void emit_small_gemv_fwd(Builder& b, bool has_fma, Value x_mat, MemTag tx_mat,
                         Value x_vec, MemTag tx_vec, Value out, MemTag tout,
                         int64_t rows, int64_t cols);
void emit_small_gemv_bwd(Builder& b, bool has_fma, Value x_mat, MemTag tx_mat,
                         Value d, MemTag td, Value adj, MemTag tadj,
                         int64_t rows, int64_t cols);
void emit_small_gemv_outer(Builder& b, bool has_fma, Value u, MemTag tu,
                           Value v, MemTag tv, Value adj, MemTag tadj,
                           int64_t rows, int64_t cols);
#endif

// Level 3 BLAS / LAPACK (column-major double).
bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc);

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);

// General triangular matrix-matrix multiply (in place on B, size m x n):
//   left=true:  B = alpha * op(A) * B   (A is m x m)
//   left=false: B = alpha * B * op(A)   (A is n x n)
bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc);

int potrf_lower(int64_t n, double* a, int64_t lda);
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau);
int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau);
// Applies orthogonal Q (or Q^T) from geqrf's compact WY Householder reflectors
// to m x n matrix C in place:
//   left=true,  trans=false: C := Q * C     (k <= m)
//   left=true,  trans=true:  C := Q^T * C   (k <= m)
//   left=false, trans=false: C := C * Q     (k <= n)
//   left=false, trans=true:  C := C * Q^T   (k <= n)
int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc);

// Register-resident (n = 1..4) and stack-scratch (n = 5..16) small-matrix
// pure linear algebra micro-kernels.
//
// Return codes:
//   0  success
//   1  fallback needed (non-symmetric, non-SPD, zero/tiny pivot, non-finite,
//      or extreme scale)
//  -1  backend unavailable or dimensions out of range
namespace small {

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

bool active() noexcept;
Info info() noexcept;
bool can_handle(int64_t n) noexcept;

// Register-resident (n = 1..4) Cholesky factorization; returns -1 for n > 4
// or non-contiguous lda != n || ldl != n.
int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol = 1e-8) noexcept;

int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol = 1e-8) noexcept;

int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol = 1e-8) noexcept;

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept;

int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept;

int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out = nullptr, double* tau_out = nullptr) noexcept;

}  // namespace small

}  // namespace blas
}  // namespace veclift

#endif
