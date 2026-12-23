// The classic Fortran BLAS and LAPACK entry points that the accelerated
// kernels call, declared here rather than through Accelerate's headers or
// Eigen's blas.h, which disagree about some prototypes. Nothing in this file
// includes Eigen.
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/kernel_types.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef STANLI_ACCELERATE
#include <atomic>
#include <stdexcept>

extern "C" {
void dgemm_(const char* transa, const char* transb, const int* m, const int* n,
            const int* k, const double* alpha, const double* a, const int* lda,
            const double* b, const int* ldb, const double* beta, double* c,
            const int* ldc);
void dgemv_(const char* trans, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, const double* x, const int* incx,
            const double* beta, double* y, const int* incy);
void dger_(const int* m, const int* n, const double* alpha, const double* x,
           const int* incx, const double* y, const int* incy, double* a,
           const int* lda);
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda,
             int* info);
void dtrtri_(const char* uplo, const char* diag, const int* n, double* a,
             const int* lda, int* info);
// dpotri from Accelerate's newer LAPACK interface (ACCELERATE_NEW_LAPACK),
// by its symbol name, with 32-bit integers. With Accelerate's own threads,
// the legacy dpotri_ (through dlauum) sometimes returns a wrong inverse; this
// one gave the right inverse in every call that we tested, though with
// threads not always the single-threaded bits. The symbol exists
// from macOS 13.3, so it is a weak import and the library still loads on
// macOS 11. Only accelerated kernel paths call it, and those paths are active
// only where BLASSetThreading exists (macOS 15 and later).
void dpotri_new(const char* uplo, const int* n, double* a, const int* lda,
                int* info) __asm("_dpotri$NEWLAPACK")
    __attribute__((weak_import));
void dtrsm_(const char* side, const char* uplo, const char* transa,
            const char* diag, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, double* b, const int* ldb);
void dtrmm_(const char* side, const char* uplo, const char* transa,
            const char* diag, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, double* b, const int* ldb);
void dtrmv_(const char* uplo, const char* trans, const char* diag, const int* n,
            const double* a, const int* lda, double* x, const int* incx);
void dtrsv_(const char* uplo, const char* trans, const char* diag, const int* n,
            const double* a, const int* lda, double* x, const int* incx);
void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv,
             int* info);
void dgetrs_(const char* trans, const int* n, const int* nrhs, const double* a,
             const int* lda, const int* ipiv, double* b, const int* ldb,
             int* info);
void dsymm_(const char* side, const char* uplo, const int* m, const int* n,
            const double* alpha, const double* a, const int* lda,
            const double* b, const int* ldb, const double* beta, double* c,
            const int* ldc);
}
#endif

namespace stanli {

namespace blas {
// The smallest sizes at which the accelerated kernel was faster than the
// plain one, forward plus backward on one thread, at every measured size and
// shape above them, with a step of margin where the sweep showed a dip
// (tools/bench_dense_blas). Cholesky and the triangular inverse start
// higher than that sweep alone suggests: inside a whole Gaussian process
// gradient, the ops around an accelerated Cholesky of n = 40 ran about 25%
// slower and the model as a whole 1.05x slower, and models gained only from
// n = 64. The product starts at 32 for the same reason: kronecker_gp's
// 30 x 30 x 30 products ran 2.2x faster with Accelerate and the gradient
// 1.012x slower. See notes/performance/2026-11-26-accelerate-thresholds.md.
// sparse_product_limits (stanlir_sparse_mv.cpp) reads directly from here.
const Thresholds& thresholds() {
  static const Thresholds t{
      /*gemm_min_dim=*/32,
      /*gemv_min_rows=*/256,
      /*gemv_min_cols=*/64,
      /*gemv_tall_min_rows=*/10000,
      /*gemv_tall_min_cols=*/10,
      /*cholesky_min_n=*/64,
      /*tri_inverse_min_n=*/64,
      /*mn_cov_min_n=*/32,
      /*glm_min_rows=*/4096,
      /*glm_min_cols=*/16,
  };
  return t;
}

#ifdef STANLI_ACCELERATE
namespace {

std::atomic<uint64_t> g_calls{0};

// The classic interface takes 32-bit integers. Kernel lengths are int64_t, and
// a dimension past INT_MAX would be truncated silently.
int dim(int64_t v) {
  if (v < 0 || v > 2147483647)
    throw std::length_error("matrix dimension exceeds the BLAS interface");
  return static_cast<int>(v);
}
// LAPACK and BLAS reject a leading dimension below 1, even for an empty
// matrix.
int ld(int64_t v) { return v < 1 ? 1 : dim(v); }
void count() { g_calls.fetch_add(1, std::memory_order_relaxed); }

// Every call below runs inside a BlasCallThreads (stanli/dense_blas.hpp).

}  // namespace

bool active() {
#ifdef STANLI_NO_DEBUG_SWITCHES
  static const bool on =
      accelerated_kernels_enabled(blas_thread_control_available());
  return on;
#else
  return accelerated_kernels_active();
#endif
}

uint64_t call_count() { return g_calls.load(std::memory_order_relaxed); }

void gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
  if (m == 0 || n == 0) return;
  const char ta = trans_a ? 'T' : 'N', tb = trans_b ? 'T' : 'N';
  const int im = dim(m), in = dim(n), ik = dim(k), ia = ld(lda), ib = ld(ldb),
            ic = ld(ldc);
  count();
  const BlasCallThreads call_threads;
  dgemm_(&ta, &tb, &im, &in, &ik, &alpha, a, &ia, b, &ib, &beta, c, &ic);
}

void gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
  if (m == 0 || n == 0) return;
  const char t = trans ? 'T' : 'N';
  const int im = dim(m), in = dim(n), ia = ld(lda), one = 1;
  count();
  const BlasCallThreads call_threads;
  dgemv_(&t, &im, &in, &alpha, a, &ia, x, &one, &beta, y, &one);
}

void ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda) {
  if (m == 0 || n == 0 || alpha == 0.0) return;
  const int im = dim(m), in = dim(n), ia = ld(lda), one = 1;
  count();
  const BlasCallThreads call_threads;
  dger_(&im, &in, &alpha, x, &one, y, &one, a, &ia);
}

int potrf_lower(int64_t n, double* a, int64_t lda) {
  if (n == 0) return 0;
  const char lo = 'L';
  const int in = dim(n), ia = ld(lda);
  int info = 0;
  count();
  const BlasCallThreads call_threads;
  dpotrf_(&lo, &in, a, &ia, &info);
  return info;
}

int potri_lower(int64_t n, double* a, int64_t lda) {
  if (n == 0) return 0;
  const char lo = 'L';
  const int in = dim(n), ia = ld(lda);
  int info = 0;
  count();
  const BlasCallThreads call_threads;
  dpotri_new(&lo, &in, a, &ia, &info);
  return info;
}

int trtri_lower(int64_t n, double* a, int64_t lda) {
  if (n == 0) return 0;
  const char lo = 'L', nonunit = 'N';
  const int in = dim(n), ia = ld(lda);
  int info = 0;
  count();
  const BlasCallThreads call_threads;
  dtrtri_(&lo, &nonunit, &in, a, &ia, &info);
  return info;
}

void trsm_lower(bool left, bool trans, int64_t m, int64_t n, double alpha,
                const double* l, int64_t ldl, double* b, int64_t ldb) {
  trsm(left, /*lower=*/true, trans, m, n, alpha, l, ldl, b, ldb);
}

void trsm(bool left, bool lower, bool trans, int64_t m, int64_t n, double alpha,
          const double* a, int64_t lda, double* b, int64_t ldb) {
  if (m == 0 || n == 0) return;
  const char side = left ? 'L' : 'R', uplo = lower ? 'L' : 'U',
             t = trans ? 'T' : 'N', nonunit = 'N';
  const int im = dim(m), in = dim(n), il = ld(lda), ib = ld(ldb);
  count();
  const BlasCallThreads call_threads;
  dtrsm_(&side, &uplo, &t, &nonunit, &im, &in, &alpha, a, &il, b, &ib);
}

void trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
  if (m == 0 || n == 0) return;
  const char side = left ? 'L' : 'R', uplo = lower ? 'L' : 'U',
             t = trans ? 'T' : 'N', diag = unit ? 'U' : 'N';
  const int im = dim(m), in = dim(n), ia = ld(lda), ib = ld(ldb);
  count();
  const BlasCallThreads call_threads;
  dtrmm_(&side, &uplo, &t, &diag, &im, &in, &alpha, a, &ia, b, &ib);
}

void trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb) {
  trmm(true, true, trans, false, m, n, alpha, l, ldl, b, ldb);
}

void trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
  if (n == 0) return;
  const char uplo = lower ? 'L' : 'U', t = trans ? 'T' : 'N',
             diag = unit ? 'U' : 'N';
  const int in = dim(n), ia = ld(lda), one = 1;
  count();
  const BlasCallThreads call_threads;
  dtrmv_(&uplo, &t, &diag, &in, a, &ia, x, &one);
}

void trmv_lower(bool trans, int64_t n, const double* l, int64_t ldl,
                double* x) {
  trmv(true, trans, false, n, l, ldl, x);
}

void trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
  if (n == 0) return;
  // Use portable::trsv to preserve exact IEEE 0/0 -> NaN (BLAS dtrsv_ may skip
  // zero entries on some platforms).
  dense_blas::portable::trsv(lower, trans, unit, n, a, lda, x);
}

int getrf(int64_t m, int64_t n, double* a, int64_t lda, int64_t* piv) {
  const int64_t p = std::min(m, n);
  if (p <= 0) return 0;
  constexpr int64_t kStack = 256;
  int stack_ipiv[kStack];
  std::vector<int> heap_ipiv;
  int* ipiv = stack_ipiv;
  if (p > kStack) {
    heap_ipiv.resize(static_cast<size_t>(p));
    ipiv = heap_ipiv.data();
  }
  const int im = dim(m), in = dim(n), ia = ld(lda);
  int info = 0;
  count();
  {
    const BlasCallThreads call_threads;
    dgetrf_(&im, &in, a, &ia, ipiv, &info);
  }
  for (int64_t k = 0; k < p; ++k) piv[k] = static_cast<int64_t>(ipiv[k]) - 1;
  return info;
}

void getrs(bool trans, int64_t n, int64_t nrhs, const double* a, int64_t lda,
           const int64_t* piv, double* b, int64_t ldb) {
  if (n <= 0 || nrhs <= 0) return;
  constexpr int64_t kStack = 256;
  int stack_ipiv[kStack];
  std::vector<int> heap_ipiv;
  int* ipiv = stack_ipiv;
  if (n > kStack) {
    heap_ipiv.resize(static_cast<size_t>(n));
    ipiv = heap_ipiv.data();
  }
  for (int64_t k = 0; k < n; ++k) ipiv[k] = static_cast<int>(piv[k] + 1);
  const char t = trans ? 'T' : 'N';
  const int in = dim(n), inrhs = dim(nrhs), ia = ld(lda), ib = ld(ldb);
  int info = 0;
  count();
  const BlasCallThreads call_threads;
  dgetrs_(&t, &in, &inrhs, a, &ia, ipiv, b, &ib, &info);
}

void symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc) {
  if (m == 0 || n == 0) return;
  const char side = 'L', lo = 'L';
  const int im = dim(m), in = dim(n), is = ld(lds), ib = ld(ldb), ic = ld(ldc);
  count();
  const BlasCallThreads call_threads;
  dsymm_(&side, &lo, &im, &in, &alpha, s, &is, b, &ib, &beta, c, &ic);
}

#endif

bool prefers_direct_normal_glm(int64_t rows, int64_t cols, bool y_active,
                               bool x_active, bool beta_active) {
#ifdef STANLI_ACCELERATE
  if (y_active || x_active || !beta_active) return false;
  const Thresholds& t = thresholds();
  return rows >= t.glm_min_rows && cols >= t.glm_min_cols &&
         accelerated_kernels_active();
#else
  (void)rows;
  (void)cols;
  (void)y_active;
  (void)x_active;
  (void)beta_active;
  return false;
#endif
}

}  // namespace blas

namespace dense_blas {
namespace portable {

namespace {

inline void scale_col_major(int64_t m, int64_t n, double beta, double* c,
                            int64_t ldc) noexcept {
  if (beta == 0.0) {
    for (int64_t j = 0; j < n; ++j)
      std::memset(c + j * ldc, 0, static_cast<size_t>(m) * sizeof(double));
  } else if (beta != 1.0) {
    for (int64_t j = 0; j < n; ++j) {
      double* col = c + j * ldc;
      for (int64_t i = 0; i < m; ++i) col[i] *= beta;
    }
  }
}

inline void scale_tri(bool lower, int64_t n, double beta, double* c,
                      int64_t ldc) noexcept {
  if (beta == 1.0) return;
  if (beta == 0.0) {
    for (int64_t j = 0; j < n; ++j) {
      if (lower) {
        std::memset(c + j + j * ldc, 0,
                    static_cast<size_t>(n - j) * sizeof(double));
      } else {
        std::memset(c + j * ldc, 0,
                    static_cast<size_t>(j + 1) * sizeof(double));
      }
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      const int64_t r0 = lower ? j : 0;
      const int64_t r1 = lower ? n : j + 1;
      double* col = c + j * ldc;
      for (int64_t i = r0; i < r1; ++i) col[i] *= beta;
    }
  }
}

}  // namespace

namespace {

inline int64_t mat_span(bool trans, int64_t rows, int64_t cols,
                        int64_t ld) noexcept {
  const int64_t rr = trans ? cols : rows;
  const int64_t rc = trans ? rows : cols;
  if (rr <= 0 || rc <= 0) return 0;
  return (rc - 1) * ld + rr;
}

void gemm_noalias(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                  double alpha, const double* a, int64_t lda, const double* b,
                  int64_t ldb, double beta, double* c, int64_t ldc) noexcept {
  if (!trans_a && !trans_b) {
    for (int64_t j = 0; j < n; ++j) {
      double* cj = c + j * ldc;
      if (beta == 0.0) {
        std::memset(cj, 0, static_cast<size_t>(m) * sizeof(double));
      } else if (beta != 1.0) {
        for (int64_t i = 0; i < m; ++i) cj[i] *= beta;
      }
      const double* bj = b + j * ldb;
      for (int64_t p = 0; p < k; ++p) {
        const double bp = alpha * bj[p];
        const double* ap = a + p * lda;
        for (int64_t i = 0; i < m; ++i) cj[i] += bp * ap[i];
      }
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      double* cj = c + j * ldc;
      for (int64_t i = 0; i < m; ++i) {
        double s = 0.0;
        for (int64_t p = 0; p < k; ++p) {
          const double av = trans_a ? a[p + i * lda] : a[i + p * lda];
          const double bv = trans_b ? b[j + p * ldb] : b[p + j * ldb];
          s += av * bv;
        }
        cj[i] = (beta == 0.0) ? (alpha * s) : (alpha * s + beta * cj[i]);
      }
    }
  }
}

void gemv_noalias(bool trans, int64_t m, int64_t n, double alpha,
                  const double* a, int64_t lda, const double* x, double beta,
                  double* y) {
  const int64_t x_len = trans ? m : n;
  double x_stack[256];
  std::vector<double> x_heap;
  const double* x_eff = x;
  double post_alpha = 1.0;
  if (alpha != 1.0) {
    double* xs = x_stack;
    if (x_len > 256) {
      x_heap.resize(static_cast<size_t>(x_len));
      xs = x_heap.data();
    }
    bool all_normal = true;
    for (int64_t j = 0; j < x_len; ++j) {
      const double xj = x[j];
      const double sx = alpha * xj;
      xs[j] = sx;
      if (xj != 0.0 && !std::isnormal(sx)) {
        all_normal = false;
        break;
      }
    }
    if (all_normal) {
      x_eff = xs;
    } else {
      post_alpha = alpha;
    }
  }
  if (!trans) {
    if (post_alpha == 1.0) {
      if (beta == 0.0) {
        std::memset(y, 0, static_cast<size_t>(m) * sizeof(double));
      } else if (beta != 1.0) {
        for (int64_t i = 0; i < m; ++i) y[i] *= beta;
      }
      for (int64_t j = 0; j < n; ++j) {
        const double xj = x_eff[j];
        const double* aj = a + j * lda;
        for (int64_t i = 0; i < m; ++i) y[i] += xj * aj[i];
      }
    } else {
      for (int64_t i = 0; i < m; ++i) {
        double s = 0.0;
        for (int64_t j = 0; j < n; ++j) s += a[i + j * lda] * x_eff[j];
        y[i] =
            (beta == 0.0) ? (post_alpha * s) : (post_alpha * s + beta * y[i]);
      }
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      const double* aj = a + j * lda;
      double s = 0.0;
      for (int64_t i = 0; i < m; ++i) s += aj[i] * x_eff[i];
      y[j] = (beta == 0.0) ? (post_alpha * s) : (post_alpha * s + beta * y[j]);
    }
  }
}

}  // namespace

void gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    scale_col_major(m, n, beta, c, ldc);
    return;
  }
  const int64_t c_span = (n - 1) * ldc + m;
  const int64_t a_span = mat_span(trans_a, m, k, lda);
  const int64_t b_span = mat_span(trans_b, k, n, ldb);
  if (buffers_overlap(c, c_span, a, a_span) ||
      buffers_overlap(c, c_span, b, b_span)) {
    std::vector<double> tmp(static_cast<size_t>(m * n));
    if (beta != 0.0) {
      for (int64_t j = 0; j < n; ++j)
        std::memcpy(tmp.data() + j * m, c + j * ldc,
                    static_cast<size_t>(m) * sizeof(double));
    }
    gemm_noalias(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
                 tmp.data(), m);
    for (int64_t j = 0; j < n; ++j)
      std::memcpy(c + j * ldc, tmp.data() + j * m,
                  static_cast<size_t>(m) * sizeof(double));
    return;
  }
  gemm_noalias(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) scale_col_major(y_len, 1, beta, y, 1);
    return;
  }
  const int64_t y_len = trans ? n : m;
  if (alpha == 0.0) {
    scale_col_major(y_len, 1, beta, y, 1);
    return;
  }
  const int64_t x_len = trans ? m : n;
  const int64_t a_span = (n - 1) * lda + m;
  if (buffers_overlap(y, y_len, x, x_len) ||
      buffers_overlap(y, y_len, a, a_span)) {
    std::vector<double> tmp(static_cast<size_t>(y_len));
    if (beta != 0.0) {
      std::memcpy(tmp.data(), y, static_cast<size_t>(y_len) * sizeof(double));
    }
    gemv_noalias(trans, m, n, alpha, a, lda, x, beta, tmp.data());
    std::memcpy(y, tmp.data(), static_cast<size_t>(y_len) * sizeof(double));
    return;
  }
  gemv_noalias(trans, m, n, alpha, a, lda, x, beta, y);
}

void ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda) {
  if (m <= 0 || n <= 0 || alpha == 0.0) return;
  const int64_t a_span = (n - 1) * lda + m;
  const bool ox = buffers_overlap(a, a_span, x, m);
  const bool oy = buffers_overlap(a, a_span, y, n);
  std::vector<double> xb, yb;
  const double* xp = x;
  const double* yp = y;
  if (ox) {
    xb.assign(x, x + m);
    xp = xb.data();
  }
  if (oy) {
    yb.assign(y, y + n);
    yp = yb.data();
  }
  for (int64_t j = 0; j < n; ++j) {
    const double sy = alpha * yp[j];
    double* aj = a + j * lda;
    for (int64_t i = 0; i < m; ++i) aj[i] += sy * xp[i];
  }
}

void syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c,
          int64_t ldc) noexcept {
  if (n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    scale_tri(lower, n, beta, c, ldc);
    return;
  }
  for (int64_t j = 0; j < n; ++j) {
    const int64_t r0 = lower ? j : 0;
    const int64_t r1 = lower ? n : j + 1;
    for (int64_t i = r0; i < r1; ++i) {
      double s = 0.0;
      for (int64_t p = 0; p < k; ++p) {
        const double ai = trans ? a[p + i * lda] : a[i + p * lda];
        const double aj = trans ? a[p + j * lda] : a[j + p * lda];
        s += ai * aj;
      }
      double& dst = c[i + j * ldc];
      dst = (beta == 0.0) ? (alpha * s) : (alpha * s + beta * dst);
    }
  }
}

void trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b,
          int64_t ldb) noexcept {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_col_major(m, n, 0.0, b, ldb);
    return;
  }
  if (alpha != 1.0) {
    for (int64_t j = 0; j < n; ++j) {
      double* bj = b + j * ldb;
      for (int64_t i = 0; i < m; ++i) bj[i] *= alpha;
    }
  }
  if (left) {
    for (int64_t j = 0; j < n; ++j)
      trsv(lower, trans, unit, m, a, lda, b + j * ldb);
  } else {
    if (!trans) {
      if (lower) {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          if (!unit) {
            const double d = a[j + j * lda];
            for (int64_t i = 0; i < m; ++i) bj[i] /= d;
          }
          for (int64_t k = 0; k < j; ++k) {
            const double akj = a[j + k * lda];
            double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bk[i] -= akj * bj[i];
          }
        }
      } else {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          if (!unit) {
            const double d = a[j + j * lda];
            for (int64_t i = 0; i < m; ++i) bj[i] /= d;
          }
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = a[j + k * lda];
            double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bk[i] -= ajk * bj[i];
          }
        }
      }
    } else {
      if (lower) {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          for (int64_t k = 0; k < j; ++k) {
            const double ajk = a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] -= ajk * bk[i];
          }
          if (!unit) {
            const double d = a[j + j * lda];
            for (int64_t i = 0; i < m; ++i) bj[i] /= d;
          }
        }
      } else {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] -= ajk * bk[i];
          }
          if (!unit) {
            const double d = a[j + j * lda];
            for (int64_t i = 0; i < m; ++i) bj[i] /= d;
          }
        }
      }
    }
  }
}

void trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b,
          int64_t ldb) noexcept {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_col_major(m, n, 0.0, b, ldb);
    return;
  }
  if (left) {
    for (int64_t j = 0; j < n; ++j) {
      double* bj = b + j * ldb;
      trmv(lower, trans, unit, m, a, lda, bj);
      if (alpha != 1.0) {
        for (int64_t i = 0; i < m; ++i) bj[i] *= alpha;
      }
    }
  } else {
    if (!trans) {
      if (lower) {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = j + 1; k < n; ++k) {
            const double akj = alpha * a[k + j * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += akj * bk[i];
          }
        }
      } else {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = 0; k < j; ++k) {
            const double akj = alpha * a[k + j * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += akj * bk[i];
          }
        }
      }
    } else {
      if (lower) {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = 0; k < j; ++k) {
            const double ajk = alpha * a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += ajk * bk[i];
          }
        }
      } else {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = alpha * a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += ajk * bk[i];
          }
        }
      }
    }
  }
}

void trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) noexcept {
  if (n <= 0) return;
  if (!trans) {
    if (lower) {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double xj = x[j];
        const double* aj = a + j * lda;
        for (int64_t i = j + 1; i < n; ++i) x[i] += aj[i] * xj;
        if (!unit) x[j] = aj[j] * xj;
      }
    } else {
      for (int64_t j = 0; j < n; ++j) {
        const double xj = x[j];
        const double* aj = a + j * lda;
        for (int64_t i = 0; i < j; ++i) x[i] += aj[i] * xj;
        if (!unit) x[j] = aj[j] * xj;
      }
    }
  } else {
    if (lower) {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        double s = unit ? x[j] : (aj[j] * x[j]);
        for (int64_t i = j + 1; i < n; ++i) s += aj[i] * x[i];
        x[j] = s;
      }
    } else {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double s = unit ? x[j] : (aj[j] * x[j]);
        for (int64_t i = 0; i < j; ++i) s += aj[i] * x[i];
        x[j] = s;
      }
    }
  }
}

void trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) noexcept {
  if (n <= 0) return;
  if (!trans) {
    if (lower) {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : (x[j] / aj[j]);
        x[j] = xj;
        for (int64_t i = j + 1; i < n; ++i) x[i] -= aj[i] * xj;
      }
    } else {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : (x[j] / aj[j]);
        x[j] = xj;
        for (int64_t i = 0; i < j; ++i) x[i] -= aj[i] * xj;
      }
    }
  } else {
    if (lower) {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double s = x[j];
        for (int64_t i = j + 1; i < n; ++i) s -= aj[i] * x[i];
        x[j] = unit ? s : (s / aj[j]);
      }
    } else {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        double s = x[j];
        for (int64_t i = 0; i < j; ++i) s -= aj[i] * x[i];
        x[j] = unit ? s : (s / aj[j]);
      }
    }
  }
}

int potrf_lower(int64_t n, double* a, int64_t lda) noexcept {
  for (int64_t j = 0; j < n; ++j) {
    double s = a[j + j * lda];
    for (int64_t k = 0; k < j; ++k) {
      const double ljk = a[j + k * lda];
      s -= ljk * ljk;
    }
    if (!(s > 0.0)) return static_cast<int>(j + 1);
    const double d = std::sqrt(s);
    a[j + j * lda] = d;
    for (int64_t i = j + 1; i < n; ++i) {
      double t = a[i + j * lda];
      for (int64_t k = 0; k < j; ++k) t -= a[i + k * lda] * a[j + k * lda];
      a[i + j * lda] = t / d;
    }
  }
  return 0;
}

int getrf(int64_t m, int64_t n, double* a, int64_t lda, int64_t* piv) noexcept {
  const int64_t p = std::min(m, n);
  if (p <= 0) return 0;
  int info = 0;
  for (int64_t k = 0; k < p; ++k) {
    int64_t max_row = k;
    double max_val = std::abs(a[k + k * lda]);
    for (int64_t i = k + 1; i < m; ++i) {
      const double v = std::abs(a[i + k * lda]);
      if (v > max_val) {
        max_val = v;
        max_row = i;
      }
    }
    piv[k] = max_row;
    if (max_row != k) {
      for (int64_t j = 0; j < n; ++j)
        std::swap(a[k + j * lda], a[max_row + j * lda]);
    }
    const double d = a[k + k * lda];
    double* col = a + k * lda;
    if (d != 0.0) {
      for (int64_t i = k + 1; i < m; ++i) col[i] /= d;
    } else if (info == 0) {
      info = static_cast<int>(k + 1);
    }
    // Always apply the trailing rank-1 update without zero-skipping so IEEE
    // 0 * inf / 0 * NaN propagation matches Eigen's PartialPivLU.
    for (int64_t j = k + 1; j < n; ++j) {
      double* aj = a + j * lda;
      const double akj = aj[k];
      for (int64_t i = k + 1; i < m; ++i) aj[i] -= col[i] * akj;
    }
  }
  return info;
}

void getrs(bool trans, int64_t n, int64_t nrhs, const double* a, int64_t lda,
           const int64_t* piv, double* b, int64_t ldb) noexcept {
  if (n <= 0 || nrhs <= 0) return;
  if (!trans) {
    for (int64_t k = 0; k < n; ++k) {
      const int64_t p = piv[k];
      if (p != k) {
        for (int64_t j = 0; j < nrhs; ++j)
          std::swap(b[k + j * ldb], b[p + j * ldb]);
      }
    }
    trsm(true, true, false, true, n, nrhs, 1.0, a, lda, b, ldb);
    trsm(true, false, false, false, n, nrhs, 1.0, a, lda, b, ldb);
  } else {
    trsm(true, false, true, false, n, nrhs, 1.0, a, lda, b, ldb);
    trsm(true, true, true, true, n, nrhs, 1.0, a, lda, b, ldb);
    for (int64_t k = n - 1; k >= 0; --k) {
      const int64_t p = piv[k];
      if (p != k) {
        for (int64_t j = 0; j < nrhs; ++j)
          std::swap(b[k + j * ldb], b[p + j * ldb]);
      }
    }
  }
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
  const int64_t p = std::min(m, n);
  if (p <= 0) return 0;
  for (int64_t k = 0; k < p; ++k) {
    const int64_t r = m - k;
    double* col = a + k + k * lda;
    const double c0 = col[0];
    double tail_sq = 0.0;
    for (int64_t i = 1; i < r; ++i) tail_sq += col[i] * col[i];
    if (tail_sq <= std::numeric_limits<double>::min()) {
      tau[k] = 0.0;
      col[0] = c0;
      for (int64_t i = 1; i < r; ++i) col[i] = 0.0;
    } else {
      double beta = std::sqrt(c0 * c0 + tail_sq);
      if (c0 >= 0.0) beta = -beta;
      const double denom = c0 - beta;
      for (int64_t i = 1; i < r; ++i) col[i] /= denom;
      tau[k] = (beta - c0) / beta;
      col[0] = beta;
    }
    const double tk = tau[k];
    if (n - k - 1 > 0 && tk != 0.0) {
      for (int64_t j = k + 1; j < n; ++j) {
        double* bj = a + k + j * lda;
        double dot = bj[0];
        for (int64_t i = 1; i < r; ++i) dot += col[i] * bj[i];
        bj[0] -= tk * dot;
        for (int64_t i = 1; i < r; ++i) bj[i] -= (tk * col[i]) * dot;
      }
    }
  }
  return 0;
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) noexcept {
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  const int64_t nq = left ? m : n;
  if (k > nq) return -1;
  // Unblocked zero-heap application of elementary Householder reflectors:
  //   left  && !trans (Q * C):   i = k-1 .. 0
  //   left  &&  trans (Q^T * C): i = 0 .. k-1
  //  !left  && !trans (C * Q):   i = 0 .. k-1
  //  !left  &&  trans (C * Q^T): i = k-1 .. 0
  const bool forward = (left == trans);
  const int64_t start = forward ? 0 : (k - 1);
  const int64_t end = forward ? k : -1;
  const int64_t step = forward ? 1 : -1;
  for (int64_t i = start; i != end; i += step) {
    const double t = tau[i];
    if (t == 0.0) continue;
    const double* v = a + (i + 1) + i * lda;
    const int64_t vlen = nq - i - 1;
    if (left) {
      for (int64_t col = 0; col < n; ++col) {
        double* cc = c + i + col * ldc;
        double dot = cc[0];  // implicit 1 at v[0]
        for (int64_t r = 0; r < vlen; ++r) dot += v[r] * cc[r + 1];
        cc[0] -= t * dot;
        for (int64_t r = 0; r < vlen; ++r) cc[r + 1] -= (t * v[r]) * dot;
      }
    } else {
      for (int64_t row = 0; row < m; ++row) {
        double dot = c[row + i * ldc];  // implicit 1 at v[0]
        for (int64_t r = 0; r < vlen; ++r)
          dot += c[row + (i + 1 + r) * ldc] * v[r];
        c[row + i * ldc] -= t * dot;
        for (int64_t r = 0; r < vlen; ++r)
          c[row + (i + 1 + r) * ldc] -= (t * v[r]) * dot;
      }
    }
  }
  return 0;
}

}  // namespace portable
}  // namespace dense_blas

bool accelerated_kernels_active() {
#ifdef STANLI_ACCELERATE
  static const bool has_thread_control = blas_thread_control_available();
  return accelerated_kernels_active(has_thread_control);
#else
  return false;
#endif
}

bool accelerated_kernels_active(bool thread_control_available) {
#ifdef STANLI_ACCELERATE
  return debug_env("STANLI_NO_ACCELERATE") == nullptr &&
         accelerated_kernels_enabled(thread_control_available);
#else
  (void)thread_control_available;
  return false;
#endif
}

}  // namespace stanli
