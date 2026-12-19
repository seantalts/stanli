#ifndef STANLI_DENSE_BLAS_HPP
#define STANLI_DENSE_BLAS_HPP

// Direct calls into the system BLAS and LAPACK (Apple's Accelerate) for the
// large dense kernels, in a STANLI_ACCELERATE build. Matrices are
// column-major doubles with explicit leading dimensions. Eigen itself never
// calls BLAS: only the canonical dense kernels that reach the size thresholds
// in runtime/src/dense_blas.cpp call these functions, so every smaller op runs
// exactly the code of a build without the option.

#include <cstddef>
#include <cstdint>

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

#ifdef STANLI_ACCELERATE
// Dispatch check for hot kernels: cached when STANLI_NO_DEBUG_SWITCHES is
// set, otherwise reflects STANLI_NO_ACCELERATE dynamically.
bool active();

// The smallest sizes at which each accelerated kernel is used. See
// runtime/src/dense_blas.cpp for the measurements behind them.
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

// Number of calls into BLAS or LAPACK since the process started, for tests.
uint64_t call_count();

// C = alpha * op(A) * op(B) + beta * C
void gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc);
// y = alpha * op(A) * x + beta * y
void gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y);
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
// B = alpha * op(L) * B, L lower, from the left.
void trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb);
// x = op(L) * x, L lower.
void trmv_lower(bool trans, int64_t n, const double* l, int64_t ldl, double* x);
// C = alpha * S * B + beta * C, S symmetric with its lower triangle given.
void symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc);

#endif

}  // namespace blas

}  // namespace stanli

#endif
