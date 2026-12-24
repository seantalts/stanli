// Process-once veclift-JIT BLIS gebp register micro-kernel and pure-double
// cache-blocked GEMM / SYRK / TRSM / TRMM / SYMM / Cholesky / Householder QR,
// plus unconditional zero-JIT unblocked column-major BLAS/LAPACK routines.
//
// Zero external dependencies, zero thread_local destructors.
#include "veclift/blas.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                     \
    ((defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
      defined(_M_X64)))
#define VECLIFT_BLAS_BACKEND 1
#include "veclift/cache.hpp"
#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"
#include "veclift/ir.hpp"
#include "veclift/target.hpp"
#endif

namespace veclift {
namespace blas {

namespace {

// Helper for 64-byte aligned temporary buffer (stack if small, heap if large).
template <size_t StackCount>
class AlignedScratch {
 public:
  explicit AlignedScratch(size_t n = 0) { ensure(n); }
  double* ensure(size_t n) {
    if (n <= cap_) return ptr_;
    cap_ = n;
    if (n <= StackCount) {
      ptr_ = stack_;
    } else {
      heap_.resize(n + 8);
      const auto addr = reinterpret_cast<std::uintptr_t>(heap_.data());
      const auto aligned = (addr + 63u) & ~static_cast<std::uintptr_t>(63u);
      ptr_ = reinterpret_cast<double*>(aligned);
    }
    return ptr_;
  }
  double* get() noexcept { return ptr_; }
  const double* get() const noexcept { return ptr_; }

 private:
  size_t cap_ = StackCount;
  double* ptr_ = stack_;
  alignas(64) double stack_[StackCount];
  std::vector<double> heap_;
};

inline bool safe_reciprocal(double d, double* inv_out) noexcept {
  const double ad = std::abs(d);
  if (ad >= 1e-150 && ad <= 1e150) {
    *inv_out = 1.0 / d;
    return true;
  }
  *inv_out = 0.0;
  return false;
}

inline double div_with_reciprocal(double v, double d, double inv_d) noexcept {
  const double q = v * inv_d;
  const double aq = std::abs(q);
  if (v != 0.0 && !(aq >= 1e-300 && aq <= 1e300)) return v / d;
  return q;
}

inline void div_col_by_diag(int64_t m, double diag, double* col) noexcept {
  double inv_d = 0.0;
  if (safe_reciprocal(diag, &inv_d)) {
    for (int64_t i = 0; i < m; ++i)
      col[i] = div_with_reciprocal(col[i], diag, inv_d);
  } else {
    for (int64_t i = 0; i < m; ++i) col[i] /= diag;
  }
}

#ifdef VECLIFT_BLAS_BACKEND
bool has_nonzero_tau(const double* tau, int64_t count,
                     int64_t stride = 1) noexcept {
  for (int64_t i = 0; i < count; ++i) {
    if (tau[i * stride] != 0.0) return true;
  }
  return false;
}
#endif

// Applies H = I - t * v * v^T from the left to C (rows x cols), where v has an
// implicit leading 1.0 and tail v_tail[0..rows-2]. Read-only on v_tail.
void apply_reflector_left(int64_t rows, int64_t cols, double t,
                          const double* v_tail, double* c,
                          int64_t ldc) noexcept {
  if (t == 0.0 || rows <= 0 || cols <= 0) return;
  const int64_t vlen = rows - 1;
  for (int64_t col = 0; col < cols; ++col) {
    double* cc = c + col * ldc;
    double dot = cc[0];  // implicit leading 1
    for (int64_t r = 0; r < vlen; ++r) dot += v_tail[r] * cc[r + 1];
    const double s = t * dot;
    cc[0] -= s;
    for (int64_t r = 0; r < vlen; ++r) cc[r + 1] -= s * v_tail[r];
  }
}

// Apply reflectors in [j0, j0 + jb) individually, skipping tau[i] == 0.0 so a
// mixed zero/nonzero block never multiplies an Inf in C by 0 to produce NaN.
void orm2r_block(bool left, bool trans, int64_t nq, int64_t m, int64_t n,
                 int64_t j0, int64_t jb, const double* a, int64_t lda,
                 const double* tau, double* c, int64_t ldc) noexcept {
  const bool forward = (left == trans);
  const int64_t start = forward ? j0 : (j0 + jb - 1);
  const int64_t end = forward ? (j0 + jb) : (j0 - 1);
  const int64_t step = forward ? 1 : -1;
  for (int64_t i = start; i != end; i += step) {
    const double t = tau[i];
    if (t == 0.0) continue;
    const double* v = a + (i + 1) + i * lda;
    if (left) {
      apply_reflector_left(nq - i, n, t, v, c + i, ldc);
    } else {
      const int64_t vlen = nq - i - 1;
      for (int64_t row = 0; row < m; ++row) {
        double dot = c[row + i * ldc];  // implicit leading 1
        for (int64_t r = 0; r < vlen; ++r)
          dot += c[row + (i + 1 + r) * ldc] * v[r];
        const double s = t * dot;
        c[row + i * ldc] -= s;
        for (int64_t r = 0; r < vlen; ++r)
          c[row + (i + 1 + r) * ldc] -= s * v[r];
      }
    }
  }
}

void larfg(int64_t n, double* alpha, double* x, int64_t incx,
           double* tau) noexcept {
  if (n <= 1) {
    *tau = 0.0;
    return;
  }
  double x_max = 0.0;
  bool nonfinite = false;
  for (int64_t i = 0; i < n - 1; ++i) {
    const double ax = std::abs(x[i * incx]);
    if (!std::isfinite(ax)) nonfinite = true;
    if (ax > x_max) x_max = ax;
  }
  if (!nonfinite && x_max == 0.0) {
    *tau = 0.0;
    return;
  }
  const double a0 = *alpha;
  const double scale = std::max(std::abs(a0), x_max);
  if (nonfinite || !std::isfinite(scale) || scale == 0.0) {
    double xnorm_sq = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
      const double xi = x[i * incx];
      xnorm_sq += xi * xi;
    }
    const double beta = -std::copysign(std::hypot(a0, std::sqrt(xnorm_sq)), a0);
    *tau = (beta - a0) / beta;
    const double denom = a0 - beta;
    for (int64_t i = 0; i < n - 1; ++i) x[i * incx] /= denom;
    *alpha = beta;
    return;
  }
  // Divide directly by scale (not * 1/scale) so subnormals like 1e-315 work
  // without reciprocal overflow, and huge inputs like 1e200 never overflow.
  const double sa = a0 / scale;
  double ssq = 0.0;
  for (int64_t i = 0; i < n - 1; ++i) {
    const double t = x[i * incx] / scale;
    ssq += t * t;
  }
  if (ssq == 0.0 && x_max > 0.0) {
    // Extreme dynamic range (|a0| >> x_max): rescale x by x_max, then keep
    // beta, tau, and denom scaled by `scale` so large |a0| (e.g. 1e308) cannot
    // overflow beta - a0 or a0 - beta.
    double xssq = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
      const double t = x[i * incx] / x_max;
      xssq += t * t;
    }
    const double sxnorm = (std::sqrt(xssq) * x_max) / scale;
    const double sbeta = -std::copysign(std::hypot(sa, sxnorm), a0);
    *tau = (sbeta - sa) / sbeta;
    const double sdenom = sa - sbeta;
    for (int64_t i = 0; i < n - 1; ++i) {
      x[i * incx] = (x[i * incx] / scale) / sdenom;
    }
    *alpha = sbeta * scale;
    return;
  }
  const double sbeta = -std::copysign(std::sqrt(sa * sa + ssq), a0);
  *tau = (sbeta - sa) / sbeta;
  const double sdenom = sa - sbeta;
  for (int64_t i = 0; i < n - 1; ++i) {
    x[i * incx] = (x[i * incx] / scale) / sdenom;
  }
  *alpha = sbeta * scale;
}

void geqr2(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
  const int64_t k = std::min(m, n);
  for (int64_t i = 0; i < k; ++i) {
    double* aii = a + i + i * lda;
    double* v = (i + 1 < m) ? (aii + 1) : aii;
    larfg(m - i, aii, v, 1, &tau[i]);
    if (i + 1 < n && tau[i] != 0.0) {
      apply_reflector_left(m - i, n - i - 1, tau[i], v, aii + lda, lda);
    }
  }
}

#ifdef VECLIFT_BLAS_BACKEND
void org2r(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
           const double* tau) noexcept {
  for (int64_t j = k; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
    if (j < m) a[j + j * lda] = 1.0;
  }
  for (int64_t i = k - 1; i >= 0; --i) {
    if (i < n - 1 && tau[i] != 0.0) {
      double* aii = a + i + i * lda;
      apply_reflector_left(m - i, n - i - 1, tau[i], aii + 1, aii + lda, lda);
    }
    if (i < m - 1) {
      for (int64_t r = i + 1; r < m; ++r) a[r + i * lda] *= -tau[i];
    }
    a[i + i * lda] = 1.0 - tau[i];
    for (int64_t r = 0; r < i; ++r) a[r + i * lda] = 0.0;
  }
}
#endif

template <bool Lower, bool Trans, bool Unit, int TileJ>
void trsm_left_tile(int64_t m, const double* a, int64_t lda, double* b,
                    int64_t ldb, const double* inv) noexcept {
  auto divk = [&](double x, int64_t k) noexcept -> double {
    if constexpr (Unit) {
      return x;
    } else {
      const double id = inv[k];
      if (id != 0.0) return div_with_reciprocal(x, a[k + k * lda], id);
      return x / a[k + k * lda];
    }
  };
  double* bp[TileJ];
  for (int t = 0; t < TileJ; ++t) bp[t] = b + t * ldb;

  if constexpr (!Trans && Lower) {
    for (int64_t k = 0; k < m; ++k) {
      double x[TileJ];
      for (int t = 0; t < TileJ; ++t) {
        x[t] = divk(bp[t][k], k);
        bp[t][k] = x[t];
      }
      const double* ak = a + k * lda;
      for (int64_t i = k + 1; i < m; ++i) {
        const double aik = ak[i];
        for (int t = 0; t < TileJ; ++t) bp[t][i] -= aik * x[t];
      }
    }
  } else if constexpr (Trans && Lower) {
    for (int64_t i = m - 1; i >= 0; --i) {
      double s[TileJ];
      for (int t = 0; t < TileJ; ++t) s[t] = bp[t][i];
      const double* ai = a + i * lda;
      for (int64_t k = i + 1; k < m; ++k) {
        const double aki = ai[k];
        for (int t = 0; t < TileJ; ++t) s[t] -= aki * bp[t][k];
      }
      for (int t = 0; t < TileJ; ++t) bp[t][i] = divk(s[t], i);
    }
  } else if constexpr (!Trans && !Lower) {
    for (int64_t k = m - 1; k >= 0; --k) {
      double x[TileJ];
      for (int t = 0; t < TileJ; ++t) {
        x[t] = divk(bp[t][k], k);
        bp[t][k] = x[t];
      }
      const double* ak = a + k * lda;
      for (int64_t i = 0; i < k; ++i) {
        const double aik = ak[i];
        for (int t = 0; t < TileJ; ++t) bp[t][i] -= aik * x[t];
      }
    }
  } else {
    for (int64_t i = 0; i < m; ++i) {
      double s[TileJ];
      for (int t = 0; t < TileJ; ++t) s[t] = bp[t][i];
      const double* ai = a + i * lda;
      for (int64_t k = 0; k < i; ++k) {
        const double aki = ai[k];
        for (int t = 0; t < TileJ; ++t) s[t] -= aki * bp[t][k];
      }
      for (int t = 0; t < TileJ; ++t) bp[t][i] = divk(s[t], i);
    }
  }
}

template <bool Lower, bool Trans, bool Unit>
void trsm_left_dispatch(int64_t m, int64_t n, const double* a, int64_t lda,
                        double* b, int64_t ldb) noexcept {
  double inv_stack[64];
  std::vector<double> inv_heap;
  double* inv = inv_stack;
  if constexpr (!Unit) {
    if (m > 64) {
      inv_heap.resize(static_cast<size_t>(m));
      inv = inv_heap.data();
    }
    for (int64_t k = 0; k < m; ++k) safe_reciprocal(a[k + k * lda], &inv[k]);
  }
  int64_t j = 0;
  for (; j + 7 < n; j += 8)
    trsm_left_tile<Lower, Trans, Unit, 8>(m, a, lda, b + j * ldb, ldb, inv);
  for (; j + 3 < n; j += 4)
    trsm_left_tile<Lower, Trans, Unit, 4>(m, a, lda, b + j * ldb, ldb, inv);
  for (; j < n; ++j)
    trsm_left_tile<Lower, Trans, Unit, 1>(m, a, lda, b + j * ldb, ldb, inv);
}

template <int64_t N>
void trmm_left_thin(bool lower, bool trans, bool unit, int64_t m, double alpha,
                    const double* a, int64_t lda, double* b,
                    int64_t ldb) noexcept {
  double* bcol[N];
  for (int64_t c = 0; c < N; ++c) bcol[c] = b + c * ldb;
  if (!trans) {
    if (lower) {
      for (int64_t j = m - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double bj[N];
        for (int64_t c = 0; c < N; ++c) bj[c] = bcol[c][j];
        const double d = unit ? 1.0 : aj[j];
        for (int64_t c = 0; c < N; ++c) bcol[c][j] = bj[c] * d;
        for (int64_t i = j + 1; i < m; ++i) {
          const double aij = aj[i];
          for (int64_t c = 0; c < N; ++c) bcol[c][i] += aij * bj[c];
        }
      }
    } else {
      for (int64_t j = 0; j < m; ++j) {
        const double* aj = a + j * lda;
        double bj[N];
        for (int64_t c = 0; c < N; ++c) bj[c] = bcol[c][j];
        for (int64_t i = 0; i < j; ++i) {
          const double aij = aj[i];
          for (int64_t c = 0; c < N; ++c) bcol[c][i] += aij * bj[c];
        }
        const double d = unit ? 1.0 : aj[j];
        for (int64_t c = 0; c < N; ++c) bcol[c][j] = bj[c] * d;
      }
    }
    if (alpha != 1.0) {
      for (int64_t c = 0; c < N; ++c)
        for (int64_t i = 0; i < m; ++i) bcol[c][i] *= alpha;
    }
  } else {
    const int64_t start = lower ? 0 : (m - 1);
    const int64_t end = lower ? m : -1;
    const int64_t step = lower ? 1 : -1;
    for (int64_t i = start; i != end; i += step) {
      const double* ai = a + i * lda;
      double s0[N], s1[N];
      const double d = unit ? 1.0 : ai[i];
      for (int64_t c = 0; c < N; ++c) {
        s0[c] = d * bcol[c][i];
        s1[c] = 0.0;
      }
      int64_t k = lower ? (i + 1) : 0;
      const int64_t k_end = lower ? m : i;
      for (; k + 1 < k_end; k += 2) {
        const double a0 = ai[k], a1 = ai[k + 1];
        for (int64_t c = 0; c < N; ++c) {
          s0[c] += a0 * bcol[c][k];
          s1[c] += a1 * bcol[c][k + 1];
        }
      }
      for (; k < k_end; ++k) {
        const double ak = ai[k];
        for (int64_t c = 0; c < N; ++c) s0[c] += ak * bcol[c][k];
      }
      for (int64_t c = 0; c < N; ++c) {
        const double v = s0[c] + s1[c];
        bcol[c][i] = (alpha != 1.0) ? alpha * v : v;
      }
    }
  }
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

namespace unblocked {

void scale_col_major(int64_t m, int64_t n, double beta, double* c,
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

void scale_tri(bool lower, int64_t n, double beta, double* c,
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

int64_t mat_span(bool trans, int64_t rows, int64_t cols, int64_t ld) noexcept {
  const int64_t rr = trans ? cols : rows;
  const int64_t rc = trans ? rows : cols;
  if (rr <= 0 || rc <= 0) return 0;
  return (rc - 1) * ld + rr;
}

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
  auto div_exact = [](double num, double diag) noexcept -> double {
    double inv_d = 0.0;
    if (safe_reciprocal(diag, &inv_d))
      return div_with_reciprocal(num, diag, inv_d);
    return num / diag;  // preserves exact IEEE 0/0 -> NaN & Inf
  };
  if (!trans) {
    if (lower) {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : div_exact(x[j], aj[j]);
        x[j] = xj;
        for (int64_t i = j + 1; i < n; ++i) x[i] -= aj[i] * xj;
      }
    } else {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : div_exact(x[j], aj[j]);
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
        x[j] = unit ? s : div_exact(s, aj[j]);
      }
    } else {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        double s = x[j];
        for (int64_t i = 0; i < j; ++i) s -= aj[i] * x[i];
        x[j] = unit ? s : div_exact(s, aj[j]);
      }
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
    const int mode = (lower ? 4 : 0) | (trans ? 2 : 0) | (unit ? 1 : 0);
    switch (mode) {
      case 0:
        trsm_left_dispatch<false, false, false>(m, n, a, lda, b, ldb);
        return;
      case 1:
        trsm_left_dispatch<false, false, true>(m, n, a, lda, b, ldb);
        return;
      case 2:
        trsm_left_dispatch<false, true, false>(m, n, a, lda, b, ldb);
        return;
      case 3:
        trsm_left_dispatch<false, true, true>(m, n, a, lda, b, ldb);
        return;
      case 4:
        trsm_left_dispatch<true, false, false>(m, n, a, lda, b, ldb);
        return;
      case 5:
        trsm_left_dispatch<true, false, true>(m, n, a, lda, b, ldb);
        return;
      case 6:
        trsm_left_dispatch<true, true, false>(m, n, a, lda, b, ldb);
        return;
      default:
        trsm_left_dispatch<true, true, true>(m, n, a, lda, b, ldb);
        return;
    }
  }
  if (!trans) {
    const int64_t j_start = lower ? (n - 1) : 0;
    const int64_t j_end = lower ? -1 : n;
    const int64_t j_step = lower ? -1 : 1;
    for (int64_t j = j_start; j != j_end; j += j_step) {
      double* bj = b + j * ldb;
      if (!unit) div_col_by_diag(m, a[j + j * lda], bj);
      const int64_t k_start = lower ? 0 : (j + 1);
      const int64_t k_end = lower ? j : n;
      for (int64_t k = k_start; k < k_end; ++k) {
        const double ak = a[j + k * lda];
        double* bk = b + k * ldb;
        for (int64_t i = 0; i < m; ++i) bk[i] -= ak * bj[i];
      }
    }
  } else {
    const int64_t j_start = lower ? 0 : (n - 1);
    const int64_t j_end = lower ? n : -1;
    const int64_t j_step = lower ? 1 : -1;
    for (int64_t j = j_start; j != j_end; j += j_step) {
      double* bj = b + j * ldb;
      const int64_t k_start = lower ? 0 : (j + 1);
      const int64_t k_end = lower ? j : n;
      for (int64_t k = k_start; k < k_end; ++k) {
        const double ajk = a[j + k * lda];
        const double* bk = b + k * ldb;
        for (int64_t i = 0; i < m; ++i) bj[i] -= ajk * bk[i];
      }
      if (!unit) div_col_by_diag(m, a[j + j * lda], bj);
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
    if (n == 2) {
      trmm_left_thin<2>(lower, trans, unit, m, alpha, a, lda, b, ldb);
      return;
    }
    if (n == 3) {
      trmm_left_thin<3>(lower, trans, unit, m, alpha, a, lda, b, ldb);
      return;
    }
    for (int64_t j = 0; j < n; ++j) {
      double* bj = b + j * ldb;
      trmv(lower, trans, unit, m, a, lda, bj);
      if (alpha != 1.0) {
        for (int64_t i = 0; i < m; ++i) bj[i] *= alpha;
      }
    }
    return;
  }
  const bool forward = (lower != trans);
  const int64_t j_start = forward ? 0 : (n - 1);
  const int64_t j_end = forward ? n : -1;
  const int64_t j_step = forward ? 1 : -1;
  for (int64_t j = j_start; j != j_end; j += j_step) {
    double* bj = b + j * ldb;
    if (!unit || alpha != 1.0) {
      const double d = unit ? alpha : (alpha * a[j + j * lda]);
      for (int64_t i = 0; i < m; ++i) bj[i] *= d;
    }
    const int64_t k_start = forward ? (j + 1) : 0;
    const int64_t k_end = forward ? n : j;
    for (int64_t k = k_start; k < k_end; ++k) {
      const double akj = alpha * (trans ? a[j + k * lda] : a[k + j * lda]);
      const double* bk = b + k * ldb;
      for (int64_t i = 0; i < m; ++i) bj[i] += akj * bk[i];
    }
  }
}

int potrf_lower(int64_t n, double* a, int64_t lda) noexcept {
  if (n < 16) {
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
        a[i + j * lda] = t;
      }
      if (j + 1 < n) div_col_by_diag(n - j - 1, d, a + (j + 1) + j * lda);
    }
    return 0;
  }
  // Left-looking unit-stride k-outer/i-inner update with 4-way k unrolling so
  // column-major panels stream sequentially instead of doing strided dots.
  for (int64_t j = 0; j < n; ++j) {
    double s = a[j + j * lda];
    for (int64_t k = 0; k < j; ++k) {
      const double ljk = a[j + k * lda];
      s -= ljk * ljk;
    }
    if (!(s > 0.0)) return static_cast<int>(j + 1);
    const double d = std::sqrt(s);
    a[j + j * lda] = d;
    if (j + 1 >= n) continue;
    double* col_j = a + j * lda;
    int64_t k = 0;
    for (; k + 3 < j; k += 4) {
      const double l0 = a[j + (k + 0) * lda];
      const double l1 = a[j + (k + 1) * lda];
      const double l2 = a[j + (k + 2) * lda];
      const double l3 = a[j + (k + 3) * lda];
      const double* c0 = a + (k + 0) * lda;
      const double* c1 = a + (k + 1) * lda;
      const double* c2 = a + (k + 2) * lda;
      const double* c3 = a + (k + 3) * lda;
      for (int64_t i = j + 1; i < n; ++i)
        col_j[i] -= (c0[i] * l0 + c1[i] * l1) + (c2[i] * l2 + c3[i] * l3);
    }
    for (; k < j; ++k) {
      const double ljk = a[j + k * lda];
      const double* col_k = a + k * lda;
      for (int64_t i = j + 1; i < n; ++i) col_j[i] -= col_k[i] * ljk;
    }
    div_col_by_diag(n - j - 1, d, col_j + j + 1);
  }
  return 0;
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
  if (std::min(m, n) <= 0) return 0;
  geqr2(m, n, a, lda, tau);
  return 0;
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) noexcept {
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  const int64_t nq = left ? m : n;
  if (k > nq) return -1;
  orm2r_block(left, trans, nq, m, n, 0, k, a, lda, tau, c, ldc);
  return 0;
}

}  // namespace unblocked

namespace {

#ifdef VECLIFT_BLAS_BACKEND

namespace mj = ::veclift;

// Register micro-kernel tile limits (shared by cross-target compile_info()).
constexpr int64_t kMaxMr = 16;
constexpr int64_t kMaxNr = 6;
constexpr int64_t kNr = 4;

// Cache-blocking parameters (single-core L1/L2/L3 friendly).
constexpr int64_t kKc = 256;
constexpr int64_t kMc = 96;    // multiple of 16, 8, and 4
constexpr int64_t kNc = 1008;  // multiple of 6 and 4

// Bounded stack scratch per workspace buffer (12 KB each -> 24 KB total) so
// every nested LAPACK frame stays well below 48 KB while avoiding per-panel
// heap churn.
constexpr size_t kStackPackDoubles = 1536;
constexpr size_t kStackQrWorkDoubles = 1024;
constexpr size_t kStackSymmDoubles = 1024;

struct GemmWorkspace {
  AlignedScratch<kStackPackDoubles> a_buf;
  AlignedScratch<kStackPackDoubles> b_buf;
  GemmWorkspace(size_t a_cap = 0, size_t b_cap = 0)
      : a_buf(a_cap), b_buf(b_cap) {}
};

bool build_gebp_kernel(const mj::Target& target, int mr, int nr, bool beta_zero,
                       mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  const int nvec = mr / lanes;
  const int nacc = nvec * nr;

  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b101110};
  mj::Builder b(fn, lanes, sig);

  const mj::Value k_in = b.arg(0);
  const mj::Value a_in = b.arg(1);
  const mj::Value b_in = b.arg(2);
  const mj::Value c_in = b.arg(3);
  const mj::Value ldc_in = b.arg(4);
  const mj::Value ab_ptr = b.arg(5);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_b{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_c{/*alias=*/3, /*readonly=*/false, /*movable=*/false};
  const mj::MemTag tag_ab{/*alias=*/4, /*readonly=*/true, /*movable=*/false};

  auto emit_k_step = [&](mj::Value a_ptr, mj::Value b_ptr, int unroll_idx,
                         std::vector<mj::Value>& acc) {
    const int32_t a_base = unroll_idx * mr * 8;
    const int32_t b_base = unroll_idx * nr * 8;
    mj::Value a_regs[kMaxMr / 2];  // max nvec = 4 (A64 W=2 MR=8)
    for (int v = 0; v < nvec; ++v) {
      a_regs[v] = b.load(mj::Type::F64V, a_ptr, a_base + v * lanes * 8, tag_a);
    }
    for (int j = 0; j < nr; ++j) {
      const mj::Value bs = b.load(mj::Type::F64, b_ptr, b_base + j * 8, tag_b);
      const mj::Value bv = b.splat(bs);
      for (int v = 0; v < nvec; ++v) {
        mj::Value& dst = acc[static_cast<size_t>(j * nvec + v)];
        if (target.has_fma) {
          dst = b.fma(a_regs[v], bv, dst, mj::FmaKind::MulAdd);
        } else {
          dst = b.add(b.mul(a_regs[v], bv), dst);
        }
      }
    }
  };

  std::vector<mj::Type> loop_params;
  loop_params.reserve(3 + static_cast<size_t>(nacc));
  loop_params.push_back(mj::Type::I64);  // k_rem
  loop_params.push_back(mj::Type::I64);  // a_ptr
  loop_params.push_back(mj::Type::I64);  // b_ptr
  for (int i = 0; i < nacc; ++i) loop_params.push_back(mj::Type::F64V);

  std::vector<mj::Type> epi_params(static_cast<size_t>(nacc), mj::Type::F64V);

  const mj::Block hdr4 = b.block(loop_params);
  const mj::Block body4 = b.block();
  const mj::Block hdr1 = b.block(loop_params);
  const mj::Block body1 = b.block();
  const mj::Block epi = b.block(epi_params);

  std::vector<mj::Value> init_args;
  init_args.reserve(3 + static_cast<size_t>(nacc));
  init_args.push_back(k_in);
  init_args.push_back(a_in);
  init_args.push_back(b_in);
  const mj::Value zero_v = b.splat(b.cf64(0.0));
  for (int i = 0; i < nacc; ++i) init_args.push_back(zero_v);
  b.br(hdr4, init_args);

  b.set_block(hdr4);
  const mj::Value k4 = b.param(hdr4, 0);
  const mj::Value a4 = b.param(hdr4, 1);
  const mj::Value b4 = b.param(hdr4, 2);
  std::vector<mj::Value> acc4(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc4[static_cast<size_t>(i)] = b.param(hdr4, 3 + i);

  std::vector<mj::Value> pass4;
  pass4.reserve(3 + static_cast<size_t>(nacc));
  pass4.push_back(k4);
  pass4.push_back(a4);
  pass4.push_back(b4);
  for (int i = 0; i < nacc; ++i) pass4.push_back(acc4[static_cast<size_t>(i)]);
  b.br_cond(b.cmp(mj::Cond::Ge, k4, b.ci64(4)), body4, {}, hdr1, pass4);

  b.set_block(body4);
  for (int u = 0; u < 4; ++u) emit_k_step(a4, b4, u, acc4);
  std::vector<mj::Value> next4;
  next4.reserve(3 + static_cast<size_t>(nacc));
  next4.push_back(b.sub(k4, b.ci64(4)));
  next4.push_back(b.add(a4, b.ci64(4 * mr * 8)));
  next4.push_back(b.add(b4, b.ci64(4 * nr * 8)));
  for (int i = 0; i < nacc; ++i) next4.push_back(acc4[static_cast<size_t>(i)]);
  b.br(hdr4, next4);

  b.set_block(hdr1);
  const mj::Value k1 = b.param(hdr1, 0);
  const mj::Value a1 = b.param(hdr1, 1);
  const mj::Value b1 = b.param(hdr1, 2);
  std::vector<mj::Value> acc1(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc1[static_cast<size_t>(i)] = b.param(hdr1, 3 + i);
  b.br_cond(b.cmp(mj::Cond::Gt, k1, b.ci64(0)), body1, {}, epi, acc1);

  b.set_block(body1);
  emit_k_step(a1, b1, 0, acc1);
  std::vector<mj::Value> next1;
  next1.reserve(3 + static_cast<size_t>(nacc));
  next1.push_back(b.sub(k1, b.ci64(1)));
  next1.push_back(b.add(a1, b.ci64(mr * 8)));
  next1.push_back(b.add(b1, b.ci64(nr * 8)));
  for (int i = 0; i < nacc; ++i) next1.push_back(acc1[static_cast<size_t>(i)]);
  b.br(hdr1, next1);

  b.set_block(epi);
  std::vector<mj::Value> acc_f(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc_f[static_cast<size_t>(i)] = b.param(epi, i);
  const mj::Value alpha_v = b.splat(b.load(mj::Type::F64, ab_ptr, 0, tag_ab));
  mj::Value beta_v;
  if (!beta_zero) {
    beta_v = b.splat(b.load(mj::Type::F64, ab_ptr, 8, tag_ab));
  }
  const mj::Value ldc_bytes = b.shl(ldc_in, b.ci64(3));
  mj::Value col_ptr = c_in;
  for (int j = 0; j < nr; ++j) {
    if (j > 0) col_ptr = b.add(col_ptr, ldc_bytes);
    for (int v = 0; v < nvec; ++v) {
      const int32_t disp = v * lanes * 8;
      const mj::Value acc_vj = acc_f[static_cast<size_t>(j * nvec + v)];
      mj::Value res;
      if (beta_zero) {
        res = b.mul(alpha_v, acc_vj);
      } else {
        const mj::Value c_old = b.load(mj::Type::F64V, col_ptr, disp, tag_c);
        const mj::Value scaled_c = b.mul(beta_v, c_old);
        if (target.has_fma) {
          res = b.fma(alpha_v, acc_vj, scaled_c, mj::FmaKind::MulAdd);
        } else {
          res = b.add(b.mul(alpha_v, acc_vj), scaled_c);
        }
      }
      b.store(res, col_ptr, disp, tag_c);
    }
  }
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

void default_tile(const mj::Target& target, int* mr, int* nr) noexcept {
  if (target.avx512) {
    *mr = 16;
    *nr = 6;
  } else if (target.isa == mj::Isa::A64 || target.f64_lanes() == 4) {
    *mr = 8;
    *nr = static_cast<int>(kNr);
  } else {
    *mr = 4;
    *nr = static_cast<int>(kNr);
  }
}

mj::Value emit_fma(mj::Builder& b, bool has_fma, mj::Value a, mj::Value x,
                   mj::Value acc) {
  return has_fma ? b.fma(a, x, acc, mj::FmaKind::MulAdd)
                 : b.add(b.mul(a, x), acc);
}

// Shared 2x-vector / 1x-vector / scalar-tail striped loop over 4 columns of A
// plus one vector pointer (y for GEMV-N, x for GEMV-T). Callbacks receive the
// 5 current pointers, byte displacement, and optional accumulator slice.
template <typename VecBody, typename ScalarBody>
void emit_col4_striped_loop(mj::Builder& b, int lanes, mj::Value m_in,
                            mj::Value a0_in, mj::Value lda_in, mj::Value vec_in,
                            bool has_vec_acc, VecBody&& vec_body,
                            ScalarBody&& scalar_body,
                            std::vector<mj::Value>* final_scalar_acc = nullptr,
                            std::vector<mj::Value>* final_ptrs = nullptr) {
  const mj::Value lda_b = b.shl(lda_in, b.ci64(3));
  const mj::Value a1_in = b.add(a0_in, lda_b);
  const mj::Value a2_in = b.add(a1_in, lda_b);
  const mj::Value a3_in = b.add(a2_in, lda_b);

  auto ptr_types = std::vector<mj::Type>(6, mj::Type::I64);
  std::vector<mj::Type> lp2 = ptr_types, lp1 = ptr_types, lps = ptr_types;
  if (has_vec_acc) {
    for (int i = 0; i < 8; ++i) lp2.push_back(mj::Type::F64V);
    for (int i = 0; i < 4; ++i) lp1.push_back(mj::Type::F64V);
    for (int i = 0; i < 4; ++i) lps.push_back(mj::Type::F64);
  }
  const mj::Block hdr2 = b.block(lp2);
  const mj::Block body2 = b.block();
  const mj::Block merge2 = has_vec_acc ? b.block(lp2) : mj::Block{};
  const mj::Block hdr_v = b.block(lp1);
  const mj::Block body_v = b.block();
  const mj::Block reduce_blk =
      has_vec_acc ? b.block(std::vector<mj::Type>(4, mj::Type::F64V))
                  : mj::Block{};
  const mj::Block hdr_s = b.block(lps);
  const mj::Block body_s = b.block();
  const mj::Block done = has_vec_acc
                             ? b.block(std::vector<mj::Type>(4, mj::Type::F64))
                             : b.block();

  std::vector<mj::Value> init2 = {m_in, a0_in, a1_in, a2_in, a3_in, vec_in};
  if (has_vec_acc) {
    const mj::Value zero_v = b.splat(b.cf64(0.0));
    for (int i = 0; i < 8; ++i) init2.push_back(zero_v);
  }
  b.br(hdr2, init2);

  b.set_block(hdr2);
  mj::Value p2[6];
  for (int i = 0; i < 6; ++i) p2[i] = b.param(hdr2, i);
  std::vector<mj::Value> acc2a(has_vec_acc ? 4 : 0), acc2b(has_vec_acc ? 4 : 0);
  if (has_vec_acc) {
    for (int i = 0; i < 4; ++i) {
      acc2a[static_cast<size_t>(i)] = b.param(hdr2, 6 + i);
      acc2b[static_cast<size_t>(i)] = b.param(hdr2, 10 + i);
    }
  }
  std::vector<mj::Value> pass2(p2, p2 + 6);
  if (has_vec_acc) {
    pass2.insert(pass2.end(), acc2a.begin(), acc2a.end());
    pass2.insert(pass2.end(), acc2b.begin(), acc2b.end());
  }
  const mj::Value step2 = b.ci64(2 * lanes);
  const mj::Value step2_b = b.ci64(2 * lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, p2[0], step2), body2, {},
            has_vec_acc ? merge2 : hdr_v, pass2);

  b.set_block(body2);
  vec_body(p2 + 1, p2[5], 0, acc2a);
  vec_body(p2 + 1, p2[5], lanes * 8, acc2b);
  std::vector<mj::Value> next2 = {b.sub(p2[0], step2)};
  for (int i = 1; i < 6; ++i) next2.push_back(b.add(p2[i], step2_b));
  if (has_vec_acc) {
    next2.insert(next2.end(), acc2a.begin(), acc2a.end());
    next2.insert(next2.end(), acc2b.begin(), acc2b.end());
  }
  b.br(hdr2, next2);

  if (has_vec_acc) {
    b.set_block(merge2);
    std::vector<mj::Value> margs;
    for (int i = 0; i < 6; ++i) margs.push_back(b.param(merge2, i));
    for (int i = 0; i < 4; ++i)
      margs.push_back(b.add(b.param(merge2, 6 + i), b.param(merge2, 10 + i)));
    b.br(hdr_v, margs);
  }

  b.set_block(hdr_v);
  mj::Value pv[6];
  for (int i = 0; i < 6; ++i) pv[i] = b.param(hdr_v, i);
  std::vector<mj::Value> accv(has_vec_acc ? 4 : 0);
  if (has_vec_acc) {
    for (int i = 0; i < 4; ++i)
      accv[static_cast<size_t>(i)] = b.param(hdr_v, 6 + i);
  }
  const mj::Value step_v = b.ci64(lanes);
  const mj::Value step_vb = b.ci64(lanes * 8);
  if (has_vec_acc) {
    b.br_cond(b.cmp(mj::Cond::Ge, pv[0], step_v), body_v, {}, reduce_blk, accv);
  } else {
    b.br_cond(b.cmp(mj::Cond::Ge, pv[0], step_v), body_v, {}, hdr_s,
              std::vector<mj::Value>(pv, pv + 6));
  }

  b.set_block(body_v);
  vec_body(pv + 1, pv[5], 0, accv);
  std::vector<mj::Value> nextv = {b.sub(pv[0], step_v)};
  for (int i = 1; i < 6; ++i) nextv.push_back(b.add(pv[i], step_vb));
  nextv.insert(nextv.end(), accv.begin(), accv.end());
  b.br(hdr_v, nextv);

  if (has_vec_acc) {
    b.set_block(reduce_blk);
    std::vector<mj::Value> sargs(pv, pv + 6);
    for (int i = 0; i < 4; ++i) sargs.push_back(b.hadd(b.param(reduce_blk, i)));
    b.br(hdr_s, sargs);
  }

  b.set_block(hdr_s);
  mj::Value ps[6];
  for (int i = 0; i < 6; ++i) ps[i] = b.param(hdr_s, i);
  std::vector<mj::Value> accs(has_vec_acc ? 4 : 0);
  if (has_vec_acc) {
    for (int i = 0; i < 4; ++i)
      accs[static_cast<size_t>(i)] = b.param(hdr_s, 6 + i);
  }
  b.br_cond(b.cmp(mj::Cond::Gt, ps[0], b.ci64(0)), body_s, {}, done,
            has_vec_acc ? accs : std::vector<mj::Value>{});

  b.set_block(body_s);
  scalar_body(ps + 1, ps[5], accs);
  std::vector<mj::Value> nexts = {b.sub(ps[0], b.ci64(1))};
  for (int i = 1; i < 6; ++i) nexts.push_back(b.add(ps[i], b.ci64(8)));
  nexts.insert(nexts.end(), accs.begin(), accs.end());
  b.br(hdr_s, nexts);

  b.set_block(done);
  if (final_scalar_acc) {
    final_scalar_acc->resize(4);
    for (int i = 0; i < 4; ++i)
      (*final_scalar_acc)[static_cast<size_t>(i)] = b.param(done, i);
  }
  if (final_ptrs) final_ptrs->assign(ps, ps + 6);
}

bool build_gemv_n4_kernel(const mj::Target& target, bool beta_zero,
                          mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b111010};
  mj::Builder b(fn, lanes, sig);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_x{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_y{/*alias=*/3, /*readonly=*/false, /*movable=*/false};
  const mj::MemTag tag_ab{/*alias=*/4, /*readonly=*/true, /*movable=*/false};

  mj::Value xs[4], xv[4];
  for (int c = 0; c < 4; ++c) {
    xs[c] = b.load(mj::Type::F64, b.arg(3), c * 8, tag_x);
    xv[c] = b.splat(xs[c]);
  }
  mj::Value beta_s, beta_v;
  if (!beta_zero) {
    beta_s = b.load(mj::Type::F64, b.arg(5), 8, tag_ab);
    beta_v = b.splat(beta_s);
  }

  emit_col4_striped_loop(
      b, lanes, b.arg(0), b.arg(1), b.arg(2), b.arg(4), /*has_vec_acc=*/false,
      [&](const mj::Value* ap, mj::Value yp, int disp,
          std::vector<mj::Value>&) {
        mj::Value acc;
        const mj::Value v0 = b.load(mj::Type::F64V, ap[0], disp, tag_a);
        if (beta_zero) {
          acc = b.mul(xv[0], v0);
        } else {
          acc = b.mul(beta_v, b.load(mj::Type::F64V, yp, disp, tag_y));
          acc = emit_fma(b, target.has_fma, xv[0], v0, acc);
        }
        for (int c = 1; c < 4; ++c)
          acc = emit_fma(b, target.has_fma, xv[c],
                         b.load(mj::Type::F64V, ap[c], disp, tag_a), acc);
        b.store(acc, yp, disp, tag_y);
      },
      [&](const mj::Value* ap, mj::Value yp, std::vector<mj::Value>&) {
        mj::Value acc;
        const mj::Value s0 = b.load(mj::Type::F64, ap[0], 0, tag_a);
        if (beta_zero) {
          acc = b.mul(xs[0], s0);
        } else {
          acc = b.mul(beta_s, b.load(mj::Type::F64, yp, 0, tag_y));
          acc = emit_fma(b, target.has_fma, xs[0], s0, acc);
        }
        for (int c = 1; c < 4; ++c)
          acc = emit_fma(b, target.has_fma, xs[c],
                         b.load(mj::Type::F64, ap[c], 0, tag_a), acc);
        b.store(acc, yp, 0, tag_y);
      });
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

bool build_gemv_t_dot4_kernel(const mj::Target& target, mj::Code& code,
                              std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11010};
  mj::Builder b(fn, lanes, sig);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_x{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_o{/*alias=*/3, /*readonly=*/false, /*movable=*/false};

  std::vector<mj::Value> final_acc;
  emit_col4_striped_loop(
      b, lanes, b.arg(0), b.arg(1), b.arg(2), b.arg(3), /*has_vec_acc=*/true,
      [&](const mj::Value* ap, mj::Value xp, int disp,
          std::vector<mj::Value>& acc) {
        const mj::Value xv = b.load(mj::Type::F64V, xp, disp, tag_x);
        for (int c = 0; c < 4; ++c)
          acc[static_cast<size_t>(c)] = emit_fma(
              b, target.has_fma, b.load(mj::Type::F64V, ap[c], disp, tag_a), xv,
              acc[static_cast<size_t>(c)]);
      },
      [&](const mj::Value* ap, mj::Value xp, std::vector<mj::Value>& acc) {
        const mj::Value xs = b.load(mj::Type::F64, xp, 0, tag_x);
        for (int c = 0; c < 4; ++c)
          acc[static_cast<size_t>(c)] = emit_fma(
              b, target.has_fma, b.load(mj::Type::F64, ap[c], 0, tag_a), xs,
              acc[static_cast<size_t>(c)]);
      },
      &final_acc);
  for (int c = 0; c < 4; ++c)
    b.store(final_acc[static_cast<size_t>(c)], b.arg(4), c * 8, tag_o);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

using GebpFn = void (*)(int64_t k, const double* a_pack, const double* b_pack,
                        double* c, int64_t ldc, const double* alpha_beta);
using GemvN4Fn = void (*)(int64_t m, const double* a, int64_t lda,
                          const double* x4, double* y,
                          const double* alpha_beta);
using GemvT4Fn = void (*)(int64_t m, const double* a, int64_t lda,
                          const double* x, double* out4);

struct MicroKernels {
  mj::OwnedExecSlab slab;
  GebpFn beta0 = nullptr;
  GebpFn betagen = nullptr;
  GemvN4Fn gemv_n4_b0 = nullptr;
  GemvN4Fn gemv_n4_bgen = nullptr;
  GemvT4Fn gemv_t_dot4 = nullptr;
  Info info{};
};

mj::OnceCache<MicroKernels> g_cache;

const MicroKernels* get_kernels() noexcept {
  return g_cache.get_or_init([](uint64_t, MicroKernels& mk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;
    const int lanes = target.f64_lanes();
    int mr = 0, nr = 0;
    default_tile(target, &mr, &nr);

    mj::Code codes[5];
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, codes[0], &err) ||
        !build_gebp_kernel(target, mr, nr, false, codes[1], &err) ||
        !build_gemv_n4_kernel(target, true, codes[2], &err) ||
        !build_gemv_n4_kernel(target, false, codes[3], &err) ||
        !build_gemv_t_dot4_kernel(target, codes[4], &err)) {
      return false;
    }
    if (!mk.slab.install(codes, 5, &err)) return false;
    mk.beta0 = mk.slab.entry_as<GebpFn>(0);
    mk.betagen = mk.slab.entry_as<GebpFn>(1);
    mk.gemv_n4_b0 = mk.slab.entry_as<GemvN4Fn>(2);
    mk.gemv_n4_bgen = mk.slab.entry_as<GemvN4Fn>(3);
    mk.gemv_t_dot4 = mk.slab.entry_as<GemvT4Fn>(4);
    mk.info.available = true;
    mk.info.mr = mr;
    mk.info.nr = nr;
    mk.info.lanes = lanes;
    mk.info.has_fma = target.has_fma;
    mk.info.spills_beta0 = codes[0].spills;
    mk.info.spills_betagen = codes[1].spills;
    mk.info.code_bytes_beta0 = codes[0].bytes.size();
    mk.info.code_bytes_betagen = codes[1].bytes.size();
    mk.info.target_name = target.name();
    return true;
  });
}

void pack_panel(bool col_contiguous, int64_t dim, int64_t k, const double* src,
                int64_t ld, int64_t panel, double* dst) {
  for (int64_t i = 0; i < dim; i += panel) {
    const int64_t ib = std::min(panel, dim - i);
    double* out = dst + i * k;
    if (col_contiguous) {
      if (ib == panel) {
        for (int64_t p = 0; p < k; ++p) {
          std::memcpy(out, src + i + p * ld,
                      static_cast<size_t>(panel) * sizeof(double));
          out += panel;
        }
      } else {
        for (int64_t p = 0; p < k; ++p) {
          std::memcpy(out, src + i + p * ld,
                      static_cast<size_t>(ib) * sizeof(double));
          std::memset(out + ib, 0,
                      static_cast<size_t>(panel - ib) * sizeof(double));
          out += panel;
        }
      }
    } else {
      for (int64_t r = 0; r < ib; ++r) {
        const double* col = src + (i + r) * ld;
        double* dst_r = out + r;
        for (int64_t p = 0; p < k; ++p) dst_r[p * panel] = col[p];
      }
      if (ib < panel) {
        for (int64_t p = 0; p < k; ++p) {
          std::memset(out + p * panel + ib, 0,
                      static_cast<size_t>(panel - ib) * sizeof(double));
        }
      }
    }
  }
}

bool has_any_zero_tau(const double* tau, int64_t count) noexcept {
  for (int64_t i = 0; i < count; ++i) {
    if (tau[i] == 0.0) return true;
  }
  return false;
}

void gemm_impl(const MicroKernels* mk, bool trans_a, bool trans_b, int64_t m,
               int64_t n, int64_t k, double alpha, const double* a, int64_t lda,
               const double* b, int64_t ldb, double beta, double* c,
               int64_t ldc, GemmWorkspace* ws) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    unblocked::scale_col_major(m, n, beta, c, ldc);
    return;
  }
  const int64_t mr = mk->info.mr;
  const int64_t nr = mk->info.nr;
  const int64_t kc_max = std::min(kKc, k);
  const int64_t mc_max = std::min(kMc, ((m + mr - 1) / mr) * mr);
  const int64_t nc_max = std::min(kNc, ((n + nr - 1) / nr) * nr);

  double* a_pack = ws->a_buf.ensure(static_cast<size_t>(mc_max * kc_max));
  double* b_pack = ws->b_buf.ensure(static_cast<size_t>(kc_max * nc_max));
  alignas(64) double c_tmp[kMaxMr * kMaxNr];
  const double ab_one[2] = {alpha, 0.0};

  for (int64_t jc = 0; jc < n; jc += nc_max) {
    const int64_t nc = std::min(nc_max, n - jc);
    for (int64_t pc = 0; pc < k; pc += kc_max) {
      const int64_t kc = std::min(kc_max, k - pc);
      const double beta_p = (pc == 0) ? beta : 1.0;
      const bool b_zero = (beta_p == 0.0);
      const double ab[2] = {alpha, beta_p};
      const GebpFn micro = b_zero ? mk->beta0 : mk->betagen;

      const double* b_ptr = trans_b ? (b + jc + pc * ldb) : (b + pc + jc * ldb);
      pack_panel(trans_b, nc, kc, b_ptr, ldb, nr, b_pack);

      for (int64_t ic = 0; ic < m; ic += mc_max) {
        const int64_t mc = std::min(mc_max, m - ic);
        const double* a_ptr =
            trans_a ? (a + pc + ic * lda) : (a + ic + pc * lda);
        pack_panel(!trans_a, mc, kc, a_ptr, lda, mr, a_pack);

        for (int64_t jr = 0; jr < nc; jr += nr) {
          const int64_t jb = std::min(nr, nc - jr);
          const double* bp = b_pack + jr * kc;
          for (int64_t ir = 0; ir < mc; ir += mr) {
            const int64_t ib = std::min(mr, mc - ir);
            const double* ap = a_pack + ir * kc;
            double* cp = c + (ic + ir) + (jc + jr) * ldc;
            if (ib == mr && jb == nr) {
              call_entry(micro, kc, ap, bp, cp, ldc, ab);
            } else {
              call_entry(mk->beta0, kc, ap, bp, c_tmp, mr, ab_one);
              if (b_zero) {
                for (int64_t jj = 0; jj < jb; ++jj)
                  for (int64_t ii = 0; ii < ib; ++ii)
                    cp[ii + jj * ldc] = c_tmp[ii + jj * mr];
              } else {
                for (int64_t jj = 0; jj < jb; ++jj)
                  for (int64_t ii = 0; ii < ib; ++ii)
                    cp[ii + jj * ldc] =
                        c_tmp[ii + jj * mr] + beta_p * cp[ii + jj * ldc];
              }
            }
          }
        }
      }
    }
  }
}

void trsm_rec(const MicroKernels* mk, bool left, bool lower, bool trans,
              bool unit, int64_t m, int64_t n, double alpha, const double* a,
              int64_t lda, double* b, int64_t ldb, GemmWorkspace* ws) {
  constexpr int64_t kBase = 16;
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    unblocked::scale_col_major(m, n, 0.0, b, ldb);
    return;
  }
  const int64_t d = left ? m : n;
  const int64_t other = left ? n : m;
  if (d <= kBase || other <= 4) {
    unblocked::trsm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return;
  }
  const int64_t k = ((d / 2) + 7) & ~int64_t{7};
  const int64_t k1 = (k >= d) ? (d / 2) : k;
  const int64_t k2 = d - k1;
  const double* a00 = a;
  const double* a10 = a + k1;
  const double* a01 = a + k1 * lda;
  const double* a11 = a + k1 + k1 * lda;

  if (left) {
    double* b0 = b;
    double* b1 = b + k1;
    if (!trans && lower) {
      trsm_rec(mk, true, true, false, unit, k1, n, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, false, k2, n, k1, -1.0, a10, lda, b0, ldb, alpha, b1,
                ldb, ws);
      trsm_rec(mk, true, true, false, unit, k2, n, 1.0, a11, lda, b1, ldb, ws);
    } else if (trans && lower) {
      trsm_rec(mk, true, true, true, unit, k2, n, alpha, a11, lda, b1, ldb, ws);
      gemm_impl(mk, true, false, k1, n, k2, -1.0, a10, lda, b1, ldb, alpha, b0,
                ldb, ws);
      trsm_rec(mk, true, true, true, unit, k1, n, 1.0, a00, lda, b0, ldb, ws);
    } else if (!trans && !lower) {
      trsm_rec(mk, true, false, false, unit, k2, n, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, false, k1, n, k2, -1.0, a01, lda, b1, ldb, alpha, b0,
                ldb, ws);
      trsm_rec(mk, true, false, false, unit, k1, n, 1.0, a00, lda, b0, ldb, ws);
    } else {
      trsm_rec(mk, true, false, true, unit, k1, n, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, true, false, k2, n, k1, -1.0, a01, lda, b0, ldb, alpha, b1,
                ldb, ws);
      trsm_rec(mk, true, false, true, unit, k2, n, 1.0, a11, lda, b1, ldb, ws);
    }
  } else {
    double* b0 = b;
    double* b1 = b + k1 * ldb;
    if (!trans && lower) {
      trsm_rec(mk, false, true, false, unit, m, k2, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, false, m, k1, k2, -1.0, b1, ldb, a10, lda, alpha, b0,
                ldb, ws);
      trsm_rec(mk, false, true, false, unit, m, k1, 1.0, a00, lda, b0, ldb, ws);
    } else if (trans && lower) {
      trsm_rec(mk, false, true, true, unit, m, k1, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, true, m, k2, k1, -1.0, b0, ldb, a10, lda, alpha, b1,
                ldb, ws);
      trsm_rec(mk, false, true, true, unit, m, k2, 1.0, a11, lda, b1, ldb, ws);
    } else if (!trans && !lower) {
      trsm_rec(mk, false, false, false, unit, m, k1, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, false, m, k2, k1, -1.0, b0, ldb, a01, lda, alpha, b1,
                ldb, ws);
      trsm_rec(mk, false, false, false, unit, m, k2, 1.0, a11, lda, b1, ldb,
               ws);
    } else {
      trsm_rec(mk, false, false, true, unit, m, k2, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, true, m, k1, k2, -1.0, b1, ldb, a01, lda, alpha, b0,
                ldb, ws);
      trsm_rec(mk, false, false, true, unit, m, k1, 1.0, a00, lda, b0, ldb, ws);
    }
  }
}

void gemv_impl(const MicroKernels* mk, bool trans, int64_t m, int64_t n,
               double alpha, const double* a, int64_t lda, const double* x,
               double beta, double* y) {
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) unblocked::scale_col_major(y_len, 1, beta, y, 1);
    return;
  }
  const int64_t x_len = trans ? m : n;
  const int64_t y_len = trans ? n : m;
  if (alpha == 0.0) {
    unblocked::scale_col_major(y_len, 1, beta, y, 1);
    return;
  }
  AlignedScratch<256> x_scaled(static_cast<size_t>(alpha != 1.0 ? x_len : 1));
  const double* x_eff = x;
  double post_alpha = 1.0;
  if (alpha != 1.0) {
    double* xs = x_scaled.get();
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
    constexpr int64_t kRowStrip = 1024;
    const double ab_zero[2] = {1.0, 0.0};
    const double ab_init[2] = {1.0, beta};
    const double ab_acc[2] = {1.0, 1.0};
    alignas(64) double acc_buf[kRowStrip];
    const bool scale_post = (post_alpha != 1.0);
    for (int64_t i0 = 0; i0 < m; i0 += kRowStrip) {
      const int64_t ib = std::min(kRowStrip, m - i0);
      double* yi = y + i0;
      double* dst = scale_post ? acc_buf : yi;
      int64_t j = 0;
      if (j + 3 < n) {
        if (scale_post || beta == 0.0) {
          call_entry(mk->gemv_n4_b0, ib, a + i0 + j * lda, lda, x_eff + j, dst,
                     ab_zero);
        } else {
          call_entry(mk->gemv_n4_bgen, ib, a + i0 + j * lda, lda, x_eff + j,
                     dst, ab_init);
        }
        j += 4;
        for (; j + 3 < n; j += 4) {
          call_entry(mk->gemv_n4_bgen, ib, a + i0 + j * lda, lda, x_eff + j,
                     dst, ab_acc);
        }
      } else {
        unblocked::scale_col_major(ib, 1, scale_post ? 0.0 : beta, dst, 1);
      }
      for (; j < n; ++j) {
        const double xj = x_eff[j];
        const double* col = a + i0 + j * lda;
        for (int64_t i = 0; i < ib; ++i) dst[i] += xj * col[i];
      }
      if (scale_post) {
        if (beta == 0.0) {
          for (int64_t i = 0; i < ib; ++i) yi[i] = post_alpha * acc_buf[i];
        } else {
          for (int64_t i = 0; i < ib; ++i)
            yi[i] = post_alpha * acc_buf[i] + beta * yi[i];
        }
      }
    }
  } else {
    int64_t j = 0;
    alignas(32) double out4[4];
    for (; j + 3 < n; j += 4) {
      call_entry(mk->gemv_t_dot4, m, a + j * lda, lda, x_eff, out4);
      if (beta == 0.0) {
        for (int c = 0; c < 4; ++c) y[j + c] = post_alpha * out4[c];
      } else {
        for (int c = 0; c < 4; ++c)
          y[j + c] = post_alpha * out4[c] + beta * y[j + c];
      }
    }
    for (; j < n; ++j) {
      const double* col = a + j * lda;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      int64_t i = 0;
      for (; i + 3 < m; i += 4) {
        s0 += col[i + 0] * x_eff[i + 0];
        s1 += col[i + 1] * x_eff[i + 1];
        s2 += col[i + 2] * x_eff[i + 2];
        s3 += col[i + 3] * x_eff[i + 3];
      }
      double s = (s0 + s1) + (s2 + s3);
      for (; i < m; ++i) s += col[i] * x_eff[i];
      y[j] = (beta == 0.0) ? (post_alpha * s) : (post_alpha * s + beta * y[j]);
    }
  }
}

void trmm_rec(const MicroKernels* mk, bool left, bool lower, bool trans,
              bool unit, int64_t m, int64_t n, double alpha, const double* a,
              int64_t lda, double* b, int64_t ldb, GemmWorkspace* ws) {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    unblocked::scale_col_major(m, n, 0.0, b, ldb);
    return;
  }
  const int64_t d = left ? m : n;
  const int64_t other = left ? n : m;
  if (d < thresholds().trmm_min_dim || other < 4) {
    unblocked::trmm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return;
  }
  const int64_t k1 = ((d / 2) + 7) & ~int64_t{7};
  const int64_t d1 = (k1 >= d) ? (d / 2) : k1;
  const int64_t d2 = d - d1;
  const double* a00 = a;
  const double* a10 = a + d1;
  const double* a01 = a + d1 * lda;
  const double* a11 = a + d1 + d1 * lda;
  if (left) {
    double* b0 = b;
    double* b1 = b + d1;
    if (!trans && lower) {
      trmm_rec(mk, true, true, false, unit, d2, n, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, false, d2, n, d1, alpha, a10, lda, b0, ldb, 1.0, b1,
                ldb, ws);
      trmm_rec(mk, true, true, false, unit, d1, n, alpha, a00, lda, b0, ldb,
               ws);
    } else if (trans && lower) {
      trmm_rec(mk, true, true, true, unit, d1, n, alpha, a00, lda, b0, ldb, ws);
      gemm_impl(mk, true, false, d1, n, d2, alpha, a10, lda, b1, ldb, 1.0, b0,
                ldb, ws);
      trmm_rec(mk, true, true, true, unit, d2, n, alpha, a11, lda, b1, ldb, ws);
    } else if (!trans && !lower) {
      trmm_rec(mk, true, false, false, unit, d1, n, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, false, d1, n, d2, alpha, a01, lda, b1, ldb, 1.0, b0,
                ldb, ws);
      trmm_rec(mk, true, false, false, unit, d2, n, alpha, a11, lda, b1, ldb,
               ws);
    } else {
      trmm_rec(mk, true, false, true, unit, d2, n, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, true, false, d2, n, d1, alpha, a01, lda, b0, ldb, 1.0, b1,
                ldb, ws);
      trmm_rec(mk, true, false, true, unit, d1, n, alpha, a00, lda, b0, ldb,
               ws);
    }
  } else {
    double* b0 = b;
    double* b1 = b + d1 * ldb;
    if (!trans && lower) {
      trmm_rec(mk, false, true, false, unit, m, d1, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, false, m, d1, d2, alpha, b1, ldb, a10, lda, 1.0, b0,
                ldb, ws);
      trmm_rec(mk, false, true, false, unit, m, d2, alpha, a11, lda, b1, ldb,
               ws);
    } else if (trans && lower) {
      trmm_rec(mk, false, true, true, unit, m, d2, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, true, m, d2, d1, alpha, b0, ldb, a10, lda, 1.0, b1,
                ldb, ws);
      trmm_rec(mk, false, true, true, unit, m, d1, alpha, a00, lda, b0, ldb,
               ws);
    } else if (!trans && !lower) {
      trmm_rec(mk, false, false, false, unit, m, d2, alpha, a11, lda, b1, ldb,
               ws);
      gemm_impl(mk, false, false, m, d2, d1, alpha, b0, ldb, a01, lda, 1.0, b1,
                ldb, ws);
      trmm_rec(mk, false, false, false, unit, m, d1, alpha, a00, lda, b0, ldb,
               ws);
    } else {
      trmm_rec(mk, false, false, true, unit, m, d1, alpha, a00, lda, b0, ldb,
               ws);
      gemm_impl(mk, false, true, m, d1, d2, alpha, b1, ldb, a01, lda, 1.0, b0,
                ldb, ws);
      trmm_rec(mk, false, false, true, unit, m, d2, alpha, a11, lda, b1, ldb,
               ws);
    }
  }
}

void syrk_impl(const MicroKernels* mk, bool lower, bool trans, int64_t n,
               int64_t k, double alpha, const double* a, int64_t lda,
               double beta, double* c, int64_t ldc, GemmWorkspace* ws) {
  if (n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    unblocked::scale_tri(lower, n, beta, c, ldc);
    return;
  }
  const int64_t mr = mk->info.mr;
  const int64_t nr = mk->info.nr;
  const int64_t kc_max = std::min(kKc, k);
  const int64_t mc_max = std::min(kMc, ((n + mr - 1) / mr) * mr);

  double* a_pack = ws->a_buf.ensure(static_cast<size_t>(mc_max * kc_max));
  double* b_pack =
      ws->b_buf.ensure(static_cast<size_t>(kc_max * ((n + nr - 1) / nr) * nr));
  alignas(64) double c_tmp[kMaxMr * kMaxNr];

  const bool trans_a = trans;
  const bool trans_b = !trans;
  const double ab_one[2] = {alpha, 0.0};

  for (int64_t pc = 0; pc < k; pc += kc_max) {
    const int64_t kc = std::min(kc_max, k - pc);
    const double beta_p = (pc == 0) ? beta : 1.0;
    const bool b_zero = (beta_p == 0.0);
    const double ab[2] = {alpha, beta_p};
    const GebpFn micro = b_zero ? mk->beta0 : mk->betagen;

    const double* b_ptr = trans_b ? (a + pc * lda) : (a + pc);
    pack_panel(trans_b, n, kc, b_ptr, lda, nr, b_pack);

    for (int64_t ic = 0; ic < n; ic += mc_max) {
      const int64_t mc = std::min(mc_max, n - ic);
      const double* a_ptr = trans_a ? (a + pc + ic * lda) : (a + ic + pc * lda);
      pack_panel(!trans_a, mc, kc, a_ptr, lda, mr, a_pack);

      for (int64_t jr = 0; jr < n; jr += nr) {
        const int64_t jb = std::min(nr, n - jr);
        if (lower && jr >= ic + mc) continue;
        if (!lower && jr + jb <= ic) continue;
        const double* bp = b_pack + jr * kc;
        for (int64_t ir = 0; ir < mc; ir += mr) {
          const int64_t row0 = ic + ir;
          const int64_t ib = std::min(mr, mc - ir);
          if (lower && row0 + ib <= jr) continue;
          if (!lower && row0 >= jr + jb) continue;

          const double* ap = a_pack + ir * kc;
          double* cp = c + row0 + jr * ldc;
          const bool strictly_in =
              lower ? (row0 >= jr + jb - 1) : (row0 + ib - 1 <= jr);
          if (ib == mr && jb == nr && strictly_in) {
            call_entry(micro, kc, ap, bp, cp, ldc, ab);
          } else {
            call_entry(mk->beta0, kc, ap, bp, c_tmp, mr, ab_one);
            for (int64_t jj = 0; jj < jb; ++jj) {
              const int64_t col = jr + jj;
              for (int64_t ii = 0; ii < ib; ++ii) {
                const int64_t row = row0 + ii;
                if (lower ? (row >= col) : (row <= col)) {
                  const double v = c_tmp[ii + jj * mr];
                  cp[ii + jj * ldc] =
                      b_zero ? v : (v + beta_p * cp[ii + jj * ldc]);
                }
              }
            }
          }
        }
      }
    }
  }
}

void larft_forward(int64_t m, int64_t jb, const double* v, int64_t ldv,
                   const double* tau, double* t, int64_t ldt) noexcept {
  for (int64_t j = 0; j < jb; ++j) {
    double* tj = t + j * ldt;
    for (int64_t i = 0; i < jb; ++i) tj[i] = 0.0;
    if (tau[j] == 0.0) continue;
    for (int64_t i = 0; i < j; ++i) {
      double dot = v[j + i * ldv];  // implicit 1 at v_j[j]
      for (int64_t r = j + 1; r < m; ++r)
        dot += v[r + i * ldv] * v[r + j * ldv];
      tj[i] = -tau[j] * dot;
    }
    for (int64_t i = 0; i < j; ++i) {
      const double zi = tj[i];
      double s = t[i + i * ldt] * zi;
      for (int64_t c = i + 1; c < j; ++c) s += t[i + c * ldt] * tj[c];
      tj[i] = s;
    }
    tj[j] = tau[j];
  }
}

// Unified compact WY block reflector application:
//   left=true:  op(H) * C  (work is rn x jb)
//   left=false: C * op(H)  (work is rm x jb)
// Delegates Steps 2 (W <- W * V1), 4 (W <- W * op(T)), and 6 (W <- W * V1^T)
// to unblocked::trmm.
void larfb(const MicroKernels* mk, bool left, bool trans, int64_t rm,
           int64_t rn, int64_t jb, const double* v, int64_t ldv,
           const double* t, int64_t ldt, double* c, int64_t ldc, double* work,
           GemmWorkspace* ws) {
  if (rm <= 0 || rn <= 0 || jb <= 0) return;
  if (!has_nonzero_tau(t, jb, ldt + 1)) return;
  const int64_t w_rows = left ? rn : rm;
  const int64_t r_dim = left ? rm : rn;

  // Step 1: W = C1^T (left) or W = C1 (right).
  if (left) {
    for (int64_t col = 0; col < jb; ++col) {
      double* wc = work + col * w_rows;
      for (int64_t r = 0; r < w_rows; ++r) wc[r] = c[col + r * ldc];
    }
  } else {
    for (int64_t col = 0; col < jb; ++col) {
      std::memcpy(work + col * w_rows, c + col * ldc,
                  static_cast<size_t>(w_rows) * sizeof(double));
    }
  }
  // Step 2: W <- W * V1 (V1 is jb x jb unit lower).
  unblocked::trmm(false, true, false, true, w_rows, jb, 1.0, v, ldv, work,
                  w_rows);
  // Step 3: W += C2^T * V2 (left) or W += C2 * V2 (right).
  if (r_dim > jb) {
    if (left) {
      gemm_impl(mk, true, false, rn, jb, rm - jb, 1.0, c + jb, ldc, v + jb, ldv,
                1.0, work, w_rows, ws);
    } else {
      gemm_impl(mk, false, false, rm, jb, rn - jb, 1.0, c + jb * ldc, ldc,
                v + jb, ldv, 1.0, work, w_rows, ws);
    }
  }
  // Step 4: W <- W * op(T) (upper triangular).
  unblocked::trmm(false, false, left != trans, false, w_rows, jb, 1.0, t, ldt,
                  work, w_rows);
  // Step 5: C2 -= V2 * W^T (left) or C2 -= W * V2^T (right).
  if (r_dim > jb) {
    if (left) {
      gemm_impl(mk, false, true, rm - jb, rn, jb, -1.0, v + jb, ldv, work,
                w_rows, 1.0, c + jb, ldc, ws);
    } else {
      gemm_impl(mk, false, true, rm, rn - jb, jb, -1.0, work, w_rows, v + jb,
                ldv, 1.0, c + jb * ldc, ldc, ws);
    }
  }
  // Step 6: W <- W * V1^T (V1 is jb x jb unit lower).
  unblocked::trmm(false, true, true, true, w_rows, jb, 1.0, v, ldv, work,
                  w_rows);
  // Step 7: C1 -= W^T (left) or C1 -= W (right).
  if (left) {
    for (int64_t col = 0; col < jb; ++col) {
      const double* wc = work + col * w_rows;
      for (int64_t r = 0; r < w_rows; ++r) c[col + r * ldc] -= wc[r];
    }
  } else {
    for (int64_t col = 0; col < jb; ++col) {
      const double* wc = work + col * w_rows;
      double* cc = c + col * ldc;
      for (int64_t r = 0; r < w_rows; ++r) cc[r] -= wc[r];
    }
  }
}

#endif  // VECLIFT_BLAS_BACKEND

}  // namespace

bool active() noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return get_kernels() != nullptr;
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return Info{};
  return mk->info;
#else
  return Info{};
#endif
}

Info compile_info(const char* target_name, int mr, int nr) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  try {
    mj::Target target;
    if (!mj::Target::from_name(target_name, target) ||
        target.isa == mj::Isa::Wasm)
      return Info{};
    if (mr <= 0 || nr <= 0) default_tile(target, &mr, &nr);
    if (mr <= 0 || nr <= 0 || (mr % target.f64_lanes()) != 0 || mr > kMaxMr ||
        nr > kMaxNr)
      return Info{};
    mj::Code c0, cg;
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, c0, &err) ||
        !build_gebp_kernel(target, mr, nr, false, cg, &err)) {
      return Info{};
    }
    Info out{};
    out.available = true;
    out.mr = mr;
    out.nr = nr;
    out.lanes = target.f64_lanes();
    out.has_fma = target.has_fma;
    out.spills_beta0 = c0.spills;
    out.spills_betagen = cg.spills;
    out.code_bytes_beta0 = c0.bytes.size();
    out.code_bytes_betagen = cg.bytes.size();
    out.target_name = target.name();
    return out;
  } catch (...) {
    return Info{};
  }
#else
  (void)target_name, (void)mr, (void)nr;
  return Info{};
#endif
}

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const Thresholds& t = thresholds();
  if (m < t.gemm_min_dim || n < t.gemm_min_dim || k < t.gemm_min_dim)
    return false;
  if (m >= t.gemm_min_ops || n >= t.gemm_min_ops || k >= t.gemm_min_ops)
    return active();
  const int64_t mn = (n > t.gemm_min_ops / m) ? t.gemm_min_ops : (m * n);
  if (mn < t.gemm_min_ops && k < t.gemm_min_ops / mn) return false;
  return active();
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool use_gemv(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const Thresholds& t = thresholds();
  return m >= t.gemv_min_rows && n >= t.gemv_min_cols && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_trmm(int64_t d, int64_t other) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return d >= thresholds().trmm_min_dim && other >= 4 && active();
#else
  (void)d, (void)other;
  return false;
#endif
}

bool use_cholesky(int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return n >= thresholds().cholesky_min_n && active();
#else
  (void)n;
  return false;
#endif
}

bool use_qr(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return std::min(m, n) >= thresholds().qr_min_dim && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const int64_t d = thresholds().ormqr_min_dim;
  return m >= d && n >= d && k >= d && active();
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) unblocked::scale_col_major(y_len, 1, beta, y, 1);
    return true;
  }
  const int64_t x_len = trans ? m : n;
  const int64_t y_len = trans ? n : m;
  const int64_t a_span = (n - 1) * lda + m;
  if (buffers_overlap(y, y_len, x, x_len) ||
      buffers_overlap(y, y_len, a, a_span)) {
    AlignedScratch<256> tmp(static_cast<size_t>(y_len));
    if (beta != 0.0) {
      std::memcpy(tmp.get(), y, static_cast<size_t>(y_len) * sizeof(double));
    }
    gemv_impl(mk, trans, m, n, alpha, a, lda, x, beta, tmp.get());
    std::memcpy(y, tmp.get(), static_cast<size_t>(y_len) * sizeof(double));
    return true;
  }
  gemv_impl(mk, trans, m, n, alpha, a, lda, x, beta, y);
  return true;
#else
  (void)trans, (void)m, (void)n, (void)alpha, (void)a, (void)lda, (void)x;
  (void)beta, (void)y;
  return false;
#endif
}

bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) return true;
  if (k <= 0 || alpha == 0.0) {
    unblocked::scale_col_major(m, n, beta, c, ldc);
    return true;
  }
  GemmWorkspace ws;
  const int64_t c_span = (n - 1) * ldc + m;
  const int64_t a_span = unblocked::mat_span(trans_a, m, k, lda);
  const int64_t b_span = unblocked::mat_span(trans_b, k, n, ldb);
  if (buffers_overlap(c, c_span, a, a_span) ||
      buffers_overlap(c, c_span, b, b_span)) {
    std::vector<double> tmp(static_cast<size_t>(m * n));
    if (beta != 0.0) {
      for (int64_t j = 0; j < n; ++j)
        std::memcpy(tmp.data() + j * m, c + j * ldc,
                    static_cast<size_t>(m) * sizeof(double));
    }
    gemm_impl(mk, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
              tmp.data(), m, &ws);
    for (int64_t j = 0; j < n; ++j)
      std::memcpy(c + j * ldc, tmp.data() + j * m,
                  static_cast<size_t>(m) * sizeof(double));
    return true;
  }
  gemm_impl(mk, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            &ws);
  return true;
#else
  (void)trans_a, (void)trans_b, (void)m, (void)n, (void)k, (void)alpha;
  (void)a, (void)lda, (void)b, (void)ldb, (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (n <= 0) return true;
  GemmWorkspace ws;
  syrk_impl(mk, lower, trans, n, k, alpha, a, lda, beta, c, ldc, &ws);
  return true;
#else
  (void)lower, (void)trans, (void)n, (void)k, (void)alpha, (void)a, (void)lda;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef VECLIFT_BLAS_BACKEND
  const int64_t d = left ? m : n;
  const int64_t other = left ? n : m;
  if (d <= 16 || other <= 4) {
    unblocked::trsm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return true;
  }
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  GemmWorkspace ws;
  trsm_rec(mk, left, lower, trans, unit, m, n, alpha, a, lda, b, ldb, &ws);
  return true;
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef VECLIFT_BLAS_BACKEND
  const int64_t d = left ? m : n;
  const int64_t other = left ? n : m;
  if (d < thresholds().trmm_min_dim || other < 4) {
    unblocked::trmm(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return true;
  }
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  GemmWorkspace ws;
  trmm_rec(mk, left, lower, trans, unit, m, n, alpha, a, lda, b, ldb, &ws);
  return true;
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) return true;
  if (alpha == 0.0) {
    unblocked::scale_col_major(m, n, beta, c, ldc);
    return true;
  }
  AlignedScratch<kStackSymmDoubles> full_buf(static_cast<size_t>(m * m));
  double* sf = full_buf.get();
  for (int64_t j = 0; j < m; ++j) {
    sf[j + j * m] = s[j + j * lds];
    for (int64_t i = j + 1; i < m; ++i) {
      const double v = s[i + j * lds];
      sf[i + j * m] = v;
      sf[j + i * m] = v;
    }
  }
  GemmWorkspace ws;
  gemm_impl(mk, false, false, m, n, m, alpha, sf, m, b, ldb, beta, c, ldc, &ws);
  return true;
#else
  (void)m, (void)n, (void)alpha, (void)s, (void)lds, (void)b, (void)ldb;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

int potrf_lower(int64_t n, double* a, int64_t lda) {
#ifdef VECLIFT_BLAS_BACKEND
  if (n <= 0) return 0;
  if (n < thresholds().cholesky_min_n) return unblocked::potrf_lower(n, a, lda);
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  constexpr int64_t kNb = 32;
  GemmWorkspace ws;
  for (int64_t j = 0; j < n; j += kNb) {
    const int64_t jb = std::min(kNb, n - j);
    const int info = unblocked::potrf_lower(jb, a + j + j * lda, lda);
    if (info != 0) return static_cast<int>(j) + info;
    if (j + jb < n) {
      const int64_t rem = n - (j + jb);
      trsm_rec(mk, /*left=*/false, /*lower=*/true, /*trans=*/true,
               /*unit=*/false, rem, jb, 1.0, a + j + j * lda, lda,
               a + (j + jb) + j * lda, lda, &ws);
      syrk_impl(mk, /*lower=*/true, /*trans=*/false, rem, jb, -1.0,
                a + (j + jb) + j * lda, lda, 1.0, a + (j + jb) + (j + jb) * lda,
                lda, &ws);
    }
  }
  return 0;
#else
  (void)n, (void)a, (void)lda;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) {
#ifdef VECLIFT_BLAS_BACKEND
  const int64_t k_min = std::min(m, n);
  if (k_min <= 0) return 0;
  constexpr int64_t kNb = 32;
  if (k_min <= kNb) {
    geqr2(m, n, a, lda, tau);
    return 0;
  }
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackQrWorkDoubles> w_buf(static_cast<size_t>(n * kNb));
  GemmWorkspace ws;
  double* t_mat = t_buf.get();
  double* work = w_buf.get();
  for (int64_t j = 0; j < k_min; j += kNb) {
    const int64_t jb = std::min(kNb, k_min - j);
    geqr2(m - j, jb, a + j + j * lda, lda, tau + j);
    if (j + jb < n && has_nonzero_tau(tau + j, jb)) {
      larft_forward(m - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      larfb(mk, /*left=*/true, /*trans=*/true, m - j, n - (j + jb), jb,
            a + j + j * lda, lda, t_mat, jb, a + j + (j + jb) * lda, lda, work,
            &ws);
    }
  }
  return 0;
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau) {
#ifdef VECLIFT_BLAS_BACKEND
  if (n <= 0 || m <= 0) return 0;
  if (k <= 0) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
      if (j < m) a[j + j * lda] = 1.0;
    }
    return 0;
  }
  constexpr int64_t kNb = 32;
  if (k <= kNb) {
    org2r(m, n, k, a, lda, tau);
    return 0;
  }
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  for (int64_t j = k; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
    if (j < m) a[j + j * lda] = 1.0;
  }
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackQrWorkDoubles> w_buf(static_cast<size_t>(n * kNb));
  GemmWorkspace ws;
  double* t_mat = t_buf.get();
  double* work = w_buf.get();

  const int64_t last_j = ((k - 1) / kNb) * kNb;
  for (int64_t j = last_j; j >= 0; j -= kNb) {
    const int64_t jb = std::min(kNb, k - j);
    if (j + jb < n && has_nonzero_tau(tau + j, jb)) {
      larft_forward(m - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      larfb(mk, /*left=*/true, /*trans=*/false, m - j, n - (j + jb), jb,
            a + j + j * lda, lda, t_mat, jb, a + j + (j + jb) * lda, lda, work,
            &ws);
    }
    org2r(m - j, jb, jb, a + j + j * lda, lda, tau + j);
    for (int64_t col = j; col < j + jb; ++col) {
      for (int64_t row = 0; row < j; ++row) a[row + col * lda] = 0.0;
    }
  }
  return 0;
#else
  (void)m, (void)n, (void)k, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  const int64_t nq = left ? m : n;
  if (k > nq) return -1;
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  constexpr int64_t kNb = 32;
  const int64_t work_rows = left ? n : m;
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackQrWorkDoubles> w_buf(
      static_cast<size_t>(work_rows * kNb));
  GemmWorkspace ws;
  double* t_mat = t_buf.get();
  double* work = w_buf.get();

  const bool forward = (left == trans);
  const int64_t last_j = ((k - 1) / kNb) * kNb;
  const int64_t start = forward ? 0 : last_j;
  const int64_t end = forward ? k : -1;
  const int64_t step = forward ? kNb : -kNb;
  for (int64_t j = start; forward ? (j < end) : (j > end); j += step) {
    const int64_t jb = std::min(kNb, k - j);
    if (!has_nonzero_tau(tau + j, jb)) continue;
    if (has_any_zero_tau(tau + j, jb)) {
      orm2r_block(left, trans, nq, m, n, j, jb, a, lda, tau, c, ldc);
      continue;
    }
    larft_forward(nq - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
    larfb(mk, left, trans, left ? (m - j) : m, left ? n : (n - j), jb,
          a + j + j * lda, lda, t_mat, jb, left ? (c + j) : (c + j * ldc), ldc,
          work, &ws);
  }
  return 0;
#else
  (void)left, (void)trans, (void)m, (void)n, (void)k, (void)a, (void)lda;
  (void)tau, (void)c, (void)ldc;
  return -1;
#endif
}

}  // namespace blas
}  // namespace veclift
