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
  int64_t cholesky_min_n = 48;
  int64_t qr_min_dim = 48;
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

bool active() noexcept;
Info info() noexcept;
Info compile_info(const char* target_name, int mr = 0, int nr = 0) noexcept;
const Thresholds& thresholds() noexcept;

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept;
bool use_cholesky(int64_t n) noexcept;
bool use_qr(int64_t m, int64_t n) noexcept;

// Level 1 BLAS helpers (process-once SIMD kernels when available).
double dot(int64_t n, const double* x, const double* y) noexcept;
bool axpy(int64_t n, double alpha, const double* x, double* y) noexcept;

// Level 3 BLAS / LAPACK (column-major double).
bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc);

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);

bool trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb);

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc);

int potrf_lower(int64_t n, double* a, int64_t lda);
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau);
int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau);

// Register-resident (n = 1..4) and stack-scratch (n = 5..16) small-matrix
// linear algebra micro-kernels.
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

int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol = 1e-8) noexcept;

int chol_bwd(int64_t n, const double* l, int64_t ldl, const double* out_adj,
             int64_t ld_out, double* in_adj, int64_t ld_in) noexcept;

int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol = 1e-8) noexcept;

int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol = 1e-8) noexcept;

int spd_solve_left_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* x, int64_t ldx, const double* g,
                       int64_t ldg, bool divisor_var, bool dividend_var,
                       double* adj_a, int64_t ld_aa, double* adj_b,
                       int64_t ld_ab) noexcept;

int spd_solve_right_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* x, int64_t ldx, const double* g,
                        int64_t ldg, bool divisor_var, bool dividend_var,
                        double* adj_a, int64_t ld_aa, double* adj_b,
                        int64_t ld_ab) noexcept;

int trsm(bool left, bool lower, bool trans, bool unit, int64_t n, int64_t k,
         const double* a, int64_t lda, double* b, int64_t ldb) noexcept;

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept;

int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept;

int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out = nullptr, double* tau_out = nullptr) noexcept;

int qr_solve_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* x, int64_t ldx, const double* g, int64_t ldg,
                 const double* qr_in, const double* tau_in, bool divisor_var,
                 bool dividend_var, double* adj_a, int64_t ld_aa, double* adj_b,
                 int64_t ld_ab) noexcept;

int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept;

}  // namespace small

}  // namespace blas
}  // namespace veclift

#endif
