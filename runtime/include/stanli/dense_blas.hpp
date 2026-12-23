#ifndef STANLI_DENSE_BLAS_HPP
#define STANLI_DENSE_BLAS_HPP

// Direct calls into the system BLAS and LAPACK (Apple's Accelerate) for the
// large dense kernels, in a STANLI_ACCELERATE build. Matrices are
// column-major doubles with explicit leading dimensions. Eigen itself never
// calls BLAS: only the canonical dense kernels that reach the size thresholds
// in runtime/src/dense_blas.cpp call these functions, so every smaller op runs
// exactly the code of a build without the option.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <stanli/jit_blas.hpp>

namespace stanli {

// "accelerate" in a STANLI_ACCELERATE build, "none" otherwise.
const char* blas_provider();

// Whether this system has BLASSetThreading (macOS 15 or later).
bool blas_thread_control_available();

// Whether the accelerated kernels run on a system without
// BLASSetThreading (macOS 11 to 14). There Accelerate would choose its own
// threads for every call, and a large factorization can give different
// results from one run to the next on a busy machine, so the canonical
// kernels stay on their plain paths: no speedup, and the results of a
// build without the option. It also keeps the library from calling
// dpotri$NEWLAPACK, a weak import that macOS 11 to 13.2 lack.
inline constexpr bool kAccelerateWithoutThreadControl = false;
inline bool accelerated_kernels_enabled(bool thread_control_available) {
  return thread_control_available || kAccelerateWithoutThreadControl;
}

// Accelerate's own threads for one accelerated call: only in a program
// lowered with parallel_blas, and only while the chains that run in
// parallel leave cores free, parallel_chains * 2 <= performance_cores.
// Otherwise the call runs on the calling thread alone, and its result is the
// same in every run.
bool blas_may_thread(bool parallel_blas, int parallel_chains,
                     int performance_cores);
// Physical performance cores, read once: hw.perflevel0.physicalcpu on
// Apple; on Linux the logical CPUs of cpu_core on a hybrid Intel CPU (else
// all of them) over the threads per core; on Windows the cores of the
// highest efficiency class; else std::thread's hardware_concurrency. The
// developer switch STANLI_PERFORMANCE_CORES replaces it for tests. On
// Linux it is also at most the CPUs of the process's affinity mask and of
// its cgroup's CPU quota.
int performance_cores();

// The CPUs, rounded up, that a cgroup v2 cpu.max ("quota period", or "max
// period" for none) or a cgroup v1 cpu.cfs_quota_us and cpu.cfs_period_us
// (-1 for none) allow; 0 when they set no limit or cannot be read. Exposed
// for tests.
int cgroup_v2_cpu_limit(const char* cpu_max);
int cgroup_v1_cpu_limit(const char* quota_us, const char* period_us);
// The part of `path`, a cgroup v2 path from /proc/self/cgroup, below the
// root of the cgroup2 file system mounted at /sys/fs/cgroup, which
// `mountinfo` (the text of /proc/self/mountinfo) gives: a container
// without its own cgroup namespace may mount only its own subtree there.
// `path` itself when no such mount is found or the path is not under its
// root. Exposed for tests.
const char* cgroup_v2_below_mount_root(const char* mountinfo, const char* path);
// Reads at most len - 1 bytes of `path` into buf with open and read (no
// stdio), and ends them with a NUL. Returns the bytes read, or -1 when the
// file cannot be opened (or on Windows). Exposed for tests.
int read_small_file(const char* path, char* buf, size_t len);

// While it lives, the evaluation on this thread belongs to a program
// lowered with (or without) parallel_blas. Executor sets it around each
// forward and reverse sweep of a graph that holds an accelerated op; nested
// scopes restore the outer value.
class ParallelBlasScope {
 public:
  explicit ParallelBlasScope(bool parallel_blas);
  ~ParallelBlasScope();
  ParallelBlasScope(const ParallelBlasScope&) = delete;
  ParallelBlasScope& operator=(const ParallelBlasScope&) = delete;

 private:
  bool previous_;
};

// While it lives, this thread is one of `chains` that run in parallel. A
// thread outside a chain pool counts as one chain alone.
class ParallelChainsScope {
 public:
  // For threads that cannot tell how many others run beside them, such as a
  // reduce_sum team inside a chain: never Accelerate's threads.
  static constexpr int kUnknownParallelism = 1 << 20;
  explicit ParallelChainsScope(int chains);
  ~ParallelChainsScope();
  ParallelChainsScope(const ParallelChainsScope&) = delete;
  ParallelChainsScope& operator=(const ParallelChainsScope&) = delete;

 private:
  int previous_;
};

// Sets the calling thread's BLASSetThreading mode for one accelerated call,
// by blas_may_thread, then restores the thread's previous setting, so that a
// host such as numpy on the same thread keeps its own. Every accelerated
// BLAS and LAPACK call runs inside one. Needs BLASSetThreading; elsewhere
// it does nothing.
class BlasCallThreads {
 public:
  BlasCallThreads();
  ~BlasCallThreads();
  BlasCallThreads(const BlasCallThreads&) = delete;
  BlasCallThreads& operator=(const BlasCallThreads&) = delete;

  // Number of calls since the process started for which a BlasCallThreads
  // asked for the multi-threaded mode, for tests.
  static uint64_t threaded_count();

 private:
  [[maybe_unused]] unsigned saved_ = 0;
  [[maybe_unused]] bool restore_ = false;
};

// Whether large dense ops dispatch to Accelerate BLAS/LAPACK now: false in a
// build without STANLI_ACCELERATE, when the developer switch
// STANLI_NO_ACCELERATE is set, or when accelerated_kernels_enabled says no.
// Side-effect-free status query.
bool accelerated_kernels_active();
bool accelerated_kernels_active(bool thread_control_available);

namespace blas {

// Whether normal_id_glm_lpdf with these dimensions and operand activities
// dispatches to BLAS inside the direct kernel and should not be fused.
bool prefers_direct_normal_glm(int64_t rows, int64_t cols, bool y_active,
                               bool x_active, bool beta_active);

// The smallest sizes at which each accelerated kernel is used. See
// runtime/src/dense_blas.cpp for the measurements behind them. Available on
// all builds so callers such as sparse_product_limits share one table.
struct Thresholds {
  int64_t gemm_min_dim;  // smallest of rows, inner and columns
  // A matrix-vector product with at least these rows and columns, or at
  // least the tall pair.
  int64_t gemv_min_rows, gemv_min_cols;
  int64_t gemv_tall_min_rows, gemv_tall_min_cols;
  int64_t cholesky_min_n;     // factor and adjoint
  int64_t tri_inverse_min_n;  // multi_normal_cholesky's inverse of L
  int64_t mn_cov_min_n;       // multi_normal's covariance
  // normal_id_glm's design matrix: at least these rows and columns.
  int64_t glm_min_rows, glm_min_cols;
};
const Thresholds& thresholds();

#ifdef STANLI_ACCELERATE
// Dispatch check for hot kernels: cached when STANLI_NO_DEBUG_SWITCHES is
// set, otherwise reflects STANLI_NO_ACCELERATE dynamically.
bool active();

// Number of calls into BLAS or LAPACK since the process started, for tests.
uint64_t call_count();

// C = alpha * op(A) * op(B) + beta * C
void gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);
// y = alpha * op(A) * x + beta * y
void gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y);
// A += alpha * x * y^T
void ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda);
// Lower Cholesky factor in place; returns LAPACK's info.
int potrf_lower(int64_t n, double* a, int64_t lda);
// Inverse of a symmetric positive definite matrix from its lower Cholesky
// factor, in place, lower triangle only; returns LAPACK's info.
int potri_lower(int64_t n, double* a, int64_t lda);
// Inverse of a lower triangular matrix in place; returns LAPACK's info.
int trtri_lower(int64_t n, double* a, int64_t lda);
// B = alpha * op(L)^-1 * B (left) or alpha * B * op(L)^-1 (right), L lower.
void trsm_lower(bool left, bool trans, int64_t m, int64_t n, double alpha,
                const double* l, int64_t ldl, double* b, int64_t ldb);
// General non-unit triangular solve supporting both lower and upper triangles.
void trsm(bool left, bool lower, bool trans, int64_t m, int64_t n, double alpha,
          const double* a, int64_t lda, double* b, int64_t ldb);
// General triangular multiply (all 8 side/uplo/trans combinations + unit).
void trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb);
// B = alpha * op(L) * B, L lower, from the left.
void trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb);
// General triangular matrix-vector multiply x = op(A) * x.
void trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x);
// x = op(L) * x, L lower.
void trmv_lower(bool trans, int64_t n, const double* l, int64_t ldl, double* x);
// General triangular vector solve op(A) * x = b in place on x.
void trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x);
// Partial-pivoting LU factorization in place (P*A = L*U, 0-based piv).
// Returns LAPACK info (0 on success, >0 if U(info-1, info-1) == 0).
int getrf(int64_t m, int64_t n, double* a, int64_t lda, int64_t* piv);
// Solve A * X = B (trans=false) or A^T * X = B (trans=true) using getrf output.
void getrs(bool trans, int64_t n, int64_t nrhs, const double* a, int64_t lda,
           const int64_t* piv, double* b, int64_t ldb);
// C = alpha * S * B + beta * C, S symmetric with its lower triangle given.
void symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc);

#endif

}  // namespace blas

// Unified zero-overhead inline facade over the active dense BLAS/LAPACK backend
// (Apple Accelerate when STANLI_ACCELERATE is defined, veclift JIT BLAS when
// STANLI_HAS_JIT_BLAS is defined, or compile-time-disabled stubs otherwise).
// Preserves each backend's tuned size thresholds and thread-control behavior
// while giving runtime/kernels a single bool/int failure-returning contract.
// Callers outside stanli_runtime_objects (where STANLI_HAS_JIT_BLAS is set
// privately in CMake) should query stanli::jit_blas::* directly on
// non-Accelerate builds.
namespace dense_blas {

using blas::thresholds;
using jit_blas::buffers_overlap;

// Zero-heap portable pure-C++ fallback implementations (column-major double).
// Safe with beta == 0 (never reads destination, no NaN leak) and exact IEEE
// 0/0 -> NaN in trsm/trsv. Never allocates on the heap.
namespace portable {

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
int getrf(int64_t m, int64_t n, double* a, int64_t lda, int64_t* piv) noexcept;
void getrs(bool trans, int64_t n, int64_t nrhs, const double* a, int64_t lda,
           const int64_t* piv, double* b, int64_t ldb) noexcept;
int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept;
int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) noexcept;

}  // namespace portable

#ifdef STANLI_ACCELERATE
inline namespace accelerate_backend {

inline constexpr bool kSpdInverseNeedsWork = false;

inline bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept {
  return std::min({m, n, k}) >= blas::thresholds().gemm_min_dim &&
         blas::active();
}
inline bool use_gemv(int64_t rows, int64_t cols) noexcept {
  const blas::Thresholds& t = blas::thresholds();
  return ((rows >= t.gemv_min_rows && cols >= t.gemv_min_cols) ||
          (rows >= t.gemv_tall_min_rows && cols >= t.gemv_tall_min_cols)) &&
         blas::active();
}
inline bool use_ger(int64_t rows, int64_t cols) noexcept {
  const blas::Thresholds& t = blas::thresholds();
  return ((rows >= t.gemv_min_rows && cols >= t.gemv_min_cols) ||
          (rows >= t.gemv_tall_min_rows && cols >= t.gemv_tall_min_cols)) &&
         blas::active();
}
inline bool use_glm_gemv(int64_t rows, int64_t cols) noexcept {
  const blas::Thresholds& t = blas::thresholds();
  return rows >= t.glm_min_rows && cols >= t.glm_min_cols && blas::active();
}
inline bool use_syrk(int64_t, int64_t) noexcept { return false; }
inline bool use_cholesky(int64_t n) noexcept {
  return n >= blas::thresholds().cholesky_min_n && blas::active();
}
inline bool use_tri_solve(int64_t n, int64_t k) noexcept {
  if (n < 4 || k < 1) return false;
  return (n <= 16 || k == 1 || k == 4 || k >= 16 || (n >= 64 && k >= 12)) &&
         blas::active();
}
inline bool use_trmv(int64_t n) noexcept {
  return n >= blas::thresholds().cholesky_min_n && blas::active();
}
inline bool use_trsv(int64_t n) noexcept {
  return n >= blas::thresholds().cholesky_min_n && blas::active();
}
inline bool use_trmm(int64_t m, int64_t n) noexcept {
  return std::min(m, n) >= blas::thresholds().gemm_min_dim && blas::active();
}
inline bool use_mn_cov(int64_t n) noexcept {
  return n >= blas::thresholds().mn_cov_min_n && blas::active();
}
inline bool use_tri_inverse(int64_t n) noexcept {
  return n >= blas::thresholds().tri_inverse_min_n && blas::active();
}
inline bool use_solve(int64_t) noexcept { return false; }
inline bool use_qr(int64_t, int64_t) noexcept { return false; }
inline bool use_ormqr(int64_t, int64_t, int64_t) noexcept { return false; }

inline bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                 double alpha, const double* a, int64_t lda, const double* b,
                 int64_t ldb, double beta, double* c, int64_t ldc) {
  blas::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  return true;
}
inline bool gemv(bool trans, int64_t m, int64_t n, double alpha,
                 const double* a, int64_t lda, const double* x, double beta,
                 double* y) {
  blas::gemv(trans, m, n, alpha, a, lda, x, beta, y);
  return true;
}
inline bool ger(int64_t m, int64_t n, double alpha, const double* x,
                const double* y, double* a, int64_t lda) {
  blas::ger(m, n, alpha, x, y, a, lda);
  return true;
}
inline bool syrk(bool, bool, int64_t, int64_t, double, const double*, int64_t,
                 double, double*, int64_t) {
  return false;
}
inline bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m,
                 int64_t n, double alpha, const double* a, int64_t lda,
                 double* b, int64_t ldb) {
  if (unit) return false;
  blas::trsm(left, lower, trans, m, n, alpha, a, lda, b, ldb);
  return true;
}
inline bool trsm_lower(bool left, bool trans, int64_t m, int64_t n,
                       double alpha, const double* l, int64_t ldl, double* b,
                       int64_t ldb) {
  blas::trsm_lower(left, trans, m, n, alpha, l, ldl, b, ldb);
  return true;
}
inline bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m,
                 int64_t n, double alpha, const double* a, int64_t lda,
                 double* b, int64_t ldb) {
  blas::trmm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
  return true;
}
inline bool trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                            const double* l, int64_t ldl, double* b,
                            int64_t ldb) {
  blas::trmm_lower_left(trans, m, n, alpha, l, ldl, b, ldb);
  return true;
}
inline bool trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
                 int64_t lda, double* x) {
  blas::trmv(lower, trans, unit, n, a, lda, x);
  return true;
}
inline bool trmv_lower(bool trans, int64_t n, const double* l, int64_t ldl,
                       double* x) {
  blas::trmv_lower(trans, n, l, ldl, x);
  return true;
}
inline bool trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
                 int64_t lda, double* x) {
  blas::trsv(lower, trans, unit, n, a, lda, x);
  return true;
}
inline bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                            int64_t lds, const double* b, int64_t ldb,
                            double beta, double* c, int64_t ldc) {
  blas::symm_lower_left(m, n, alpha, s, lds, b, ldb, beta, c, ldc);
  return true;
}
inline int potrf_lower(int64_t n, double* a, int64_t lda) {
  return blas::potrf_lower(n, a, lda);
}
inline int trtri_lower(int64_t n, double* a, int64_t lda) {
  return blas::trtri_lower(n, a, lda);
}
inline int getrf(int64_t m, int64_t n, double* a, int64_t lda, int64_t* piv) {
  if (std::min(m, n) < 16 || !blas::active()) return -1;
  return blas::getrf(m, n, a, lda, piv);
}
inline bool getrs(bool trans, int64_t n, int64_t nrhs, const double* a,
                  int64_t lda, const int64_t* piv, double* b, int64_t ldb) {
  if (n < 16 || nrhs < 1 || !blas::active()) return false;
  blas::getrs(trans, n, nrhs, a, lda, piv, b, ldb);
  return true;
}
inline int geqrf(int64_t, int64_t, double*, int64_t, double*) { return -1; }
inline int orgqr(int64_t, int64_t, int64_t, double*, int64_t, const double*) {
  return -1;
}
inline int ormqr(bool, bool, int64_t, int64_t, int64_t, const double*, int64_t,
                 const double*, double*, int64_t) {
  return -1;
}
// Writes the lower triangle of (L * L^T)^-1 into `inv` (may alias `l`).
inline int spd_inverse_from_chol(int64_t n, const double* l, int64_t ldl,
                                 double* inv, int64_t ldinv, double*) {
  if (inv != l || ldinv != ldl) {
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = j; i < n; ++i) inv[i + j * ldinv] = l[i + j * ldl];
  }
  return blas::potri_lower(n, inv, ldinv);
}

}  // namespace accelerate_backend

#elif defined(STANLI_HAS_JIT_BLAS)
inline namespace jit_blas_backend {

inline constexpr bool kSpdInverseNeedsWork = true;

using jit_blas::gemm;
using jit_blas::gemv;
using jit_blas::geqrf;
using jit_blas::ger;
using jit_blas::orgqr;
using jit_blas::ormqr;
using jit_blas::potrf_lower;
using jit_blas::symm_lower_left;
using jit_blas::syrk;
using jit_blas::trmm;
using jit_blas::trmm_lower_left;
using jit_blas::trmv;
using jit_blas::trmv_lower;
using jit_blas::trsm;
using jit_blas::trsm_lower;
using jit_blas::trsv;
using jit_blas::use_cholesky;
using jit_blas::use_gemm;
using jit_blas::use_ger;
using jit_blas::use_ormqr;
using jit_blas::use_qr;
using jit_blas::use_tri_solve;
using jit_blas::use_trmm;
using jit_blas::use_trmv;
using jit_blas::use_trsv;

// Match jit_veclift_linalg.hpp::matvec_takes() so inline model-JIT keeps
// ownership of (rows <= 128 && cols < 128) for bit-exact VM/JIT parity.
inline bool use_gemv(int64_t rows, int64_t cols) noexcept {
  return (rows > 128 || cols >= 128) && jit_blas::use_gemv(rows, cols);
}

inline bool use_glm_gemv(int64_t, int64_t) noexcept { return false; }
inline bool use_syrk(int64_t n, int64_t k) noexcept {
  return jit_blas::use_gemm(n, n, k);
}
inline bool use_mn_cov(int64_t n) noexcept { return jit_blas::use_cholesky(n); }
inline bool use_tri_inverse(int64_t) noexcept { return false; }
inline bool use_solve(int64_t n) noexcept { return jit_blas::use_cholesky(n); }
inline int trtri_lower(int64_t, double*, int64_t) { return -1; }
inline int getrf(int64_t, int64_t, double*, int64_t, int64_t*) { return -1; }
inline bool getrs(bool, int64_t, int64_t, const double*, int64_t,
                  const int64_t*, double*, int64_t) {
  return false;
}
// Writes the lower triangle of (L * L^T)^-1 into `inv` (may alias `l`).
// `work` must be a caller-provided n * n buffer disjoint from `l` and `inv`.
inline int spd_inverse_from_chol(int64_t n, const double* l, int64_t ldl,
                                 double* inv, int64_t ldinv, double* work) {
  if (!work) return -1;
  for (int64_t j = 0; j < n; ++j)
    for (int64_t i = 0; i < n; ++i) work[i + j * n] = (i == j) ? 1.0 : 0.0;
  if (!jit_blas::trsm_lower(true, false, n, n, 1.0, l, ldl, work, n)) return -1;
  return jit_blas::syrk(true, true, n, n, 1.0, work, n, 0.0, inv, ldinv) ? 0
                                                                         : -1;
}

}  // namespace jit_blas_backend

#else
inline namespace disabled_backend {

inline constexpr bool kSpdInverseNeedsWork = false;

inline bool use_gemm(int64_t, int64_t, int64_t) noexcept { return false; }
inline bool use_gemv(int64_t, int64_t) noexcept { return false; }
inline bool use_ger(int64_t, int64_t) noexcept { return false; }
inline bool use_glm_gemv(int64_t, int64_t) noexcept { return false; }
inline bool use_syrk(int64_t, int64_t) noexcept { return false; }
inline bool use_cholesky(int64_t) noexcept { return false; }
inline bool use_tri_solve(int64_t, int64_t) noexcept { return false; }
inline bool use_trmv(int64_t) noexcept { return false; }
inline bool use_trsv(int64_t) noexcept { return false; }
inline bool use_trmm(int64_t, int64_t) noexcept { return false; }
inline bool use_mn_cov(int64_t) noexcept { return false; }
inline bool use_tri_inverse(int64_t) noexcept { return false; }
inline bool use_solve(int64_t) noexcept { return false; }
inline bool use_qr(int64_t, int64_t) noexcept { return false; }
inline bool use_ormqr(int64_t, int64_t, int64_t) noexcept { return false; }

inline bool gemm(bool, bool, int64_t, int64_t, int64_t, double, const double*,
                 int64_t, const double*, int64_t, double, double*, int64_t) {
  return false;
}
inline bool gemv(bool, int64_t, int64_t, double, const double*, int64_t,
                 const double*, double, double*) {
  return false;
}
inline bool ger(int64_t, int64_t, double, const double*, const double*, double*,
                int64_t) {
  return false;
}
inline bool syrk(bool, bool, int64_t, int64_t, double, const double*, int64_t,
                 double, double*, int64_t) {
  return false;
}
inline bool trsm(bool, bool, bool, bool, int64_t, int64_t, double,
                 const double*, int64_t, double*, int64_t) {
  return false;
}
inline bool trsm_lower(bool, bool, int64_t, int64_t, double, const double*,
                       int64_t, double*, int64_t) {
  return false;
}
inline bool trmm(bool, bool, bool, bool, int64_t, int64_t, double,
                 const double*, int64_t, double*, int64_t) {
  return false;
}
inline bool trmm_lower_left(bool, int64_t, int64_t, double, const double*,
                            int64_t, double*, int64_t) {
  return false;
}
inline bool trmv(bool, bool, bool, int64_t, const double*, int64_t, double*) {
  return false;
}
inline bool trmv_lower(bool, int64_t, const double*, int64_t, double*) {
  return false;
}
inline bool trsv(bool, bool, bool, int64_t, const double*, int64_t, double*) {
  return false;
}
inline bool symm_lower_left(int64_t, int64_t, double, const double*, int64_t,
                            const double*, int64_t, double, double*, int64_t) {
  return false;
}
inline int potrf_lower(int64_t, double*, int64_t) { return -1; }
inline int trtri_lower(int64_t, double*, int64_t) { return -1; }
inline int getrf(int64_t, int64_t, double*, int64_t, int64_t*) { return -1; }
inline bool getrs(bool, int64_t, int64_t, const double*, int64_t,
                  const int64_t*, double*, int64_t) {
  return false;
}
inline int geqrf(int64_t, int64_t, double*, int64_t, double*) { return -1; }
inline int orgqr(int64_t, int64_t, int64_t, double*, int64_t, const double*) {
  return -1;
}
inline int ormqr(bool, bool, int64_t, int64_t, int64_t, const double*, int64_t,
                 const double*, double*, int64_t) {
  return -1;
}
inline int spd_inverse_from_chol(int64_t, const double*, int64_t, double*,
                                 int64_t, double*) {
  return -1;
}

}  // namespace disabled_backend

#endif

// Always-succeeding helpers: dispatch to the active backend when available,
// otherwise fall back to the zero-heap portable pure-C++ implementation.
inline void gemm_or_portable(bool trans_a, bool trans_b, int64_t m, int64_t n,
                             int64_t k, double alpha, const double* a,
                             int64_t lda, const double* b, int64_t ldb,
                             double beta, double* c, int64_t ldc) {
  if (!use_gemm(m, n, k) ||
      !gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
    portable::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c,
                   ldc);
  }
}
inline void gemv_or_portable(bool trans, int64_t m, int64_t n, double alpha,
                             const double* a, int64_t lda, const double* x,
                             double beta, double* y) {
  if (!use_gemv(m, n) || !gemv(trans, m, n, alpha, a, lda, x, beta, y)) {
    portable::gemv(trans, m, n, alpha, a, lda, x, beta, y);
  }
}
inline void ger_or_portable(int64_t m, int64_t n, double alpha, const double* x,
                            const double* y, double* a, int64_t lda) {
  if (!use_ger(m, n) || !ger(m, n, alpha, x, y, a, lda)) {
    portable::ger(m, n, alpha, x, y, a, lda);
  }
}
inline void syrk_or_portable(bool lower, bool trans, int64_t n, int64_t k,
                             double alpha, const double* a, int64_t lda,
                             double beta, double* c, int64_t ldc) {
  if (!use_syrk(n, k) ||
      !syrk(lower, trans, n, k, alpha, a, lda, beta, c, ldc)) {
    portable::syrk(lower, trans, n, k, alpha, a, lda, beta, c, ldc);
  }
}
inline void trsm_or_portable(bool left, bool lower, bool trans, bool unit,
                             int64_t m, int64_t n, double alpha,
                             const double* a, int64_t lda, double* b,
                             int64_t ldb) {
  if (!unit && use_tri_solve(left ? m : n, left ? n : m) &&
      trsm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb)) {
    return;
  }
  portable::trsm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
}
inline void trmm_or_portable(bool left, bool lower, bool trans, bool unit,
                             int64_t m, int64_t n, double alpha,
                             const double* a, int64_t lda, double* b,
                             int64_t ldb) {
  if (unit || !use_trmm(left ? m : n, left ? n : m) ||
      !trmm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb)) {
    portable::trmm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
  }
}
inline void trmv_or_portable(bool lower, bool trans, bool unit, int64_t n,
                             const double* a, int64_t lda, double* x) {
  if (unit || !use_trmv(n) || !trmv(lower, trans, unit, n, a, lda, x)) {
    portable::trmv(lower, trans, unit, n, a, lda, x);
  }
}
inline void trsv_or_portable(bool lower, bool trans, bool unit, int64_t n,
                             const double* a, int64_t lda, double* x) {
  if (unit || !use_trsv(n) || !trsv(lower, trans, unit, n, a, lda, x)) {
    portable::trsv(lower, trans, unit, n, a, lda, x);
  }
}
inline int potrf_lower_or_portable(int64_t n, double* a, int64_t lda) {
  if (use_cholesky(n)) {
    const int info = potrf_lower(n, a, lda);
    if (info >= 0) return info;
  }
  return portable::potrf_lower(n, a, lda);
}
inline int getrf_or_portable(int64_t m, int64_t n, double* a, int64_t lda,
                             int64_t* piv) {
  const int info = getrf(m, n, a, lda, piv);
  if (info >= 0) return info;
  return portable::getrf(m, n, a, lda, piv);
}
inline void getrs_or_portable(bool trans, int64_t n, int64_t nrhs,
                              const double* a, int64_t lda, const int64_t* piv,
                              double* b, int64_t ldb) {
  if (!getrs(trans, n, nrhs, a, lda, piv, b, ldb)) {
    portable::getrs(trans, n, nrhs, a, lda, piv, b, ldb);
  }
}
inline int geqrf_or_portable(int64_t m, int64_t n, double* a, int64_t lda,
                             double* tau) {
  if (use_qr(m, n)) {
    const int info = geqrf(m, n, a, lda, tau);
    if (info >= 0) return info;
  }
  return portable::geqrf(m, n, a, lda, tau);
}
inline int ormqr_or_portable(bool left, bool trans, int64_t m, int64_t n,
                             int64_t k, const double* a, int64_t lda,
                             const double* tau, double* c, int64_t ldc) {
  if (use_qr(left ? m : n, k) && use_ormqr(m, n, k)) {
    const int info = ormqr(left, trans, m, n, k, a, lda, tau, c, ldc);
    if (info >= 0) return info;
  }
  return portable::ormqr(left, trans, m, n, k, a, lda, tau, c, ldc);
}

}  // namespace dense_blas

}  // namespace stanli

#endif
