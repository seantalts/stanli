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
#include <limits>
#include <string>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VECLIFT_TRSM_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <immintrin.h>
#define VECLIFT_TRSM_SSE2 1
#endif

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

// For normal diagonals in [2^-1020, 2^1020], 1.0 / diag is finite and normal
// so multiplying a column/tile by the reciprocal replaces serial divisions.
// Outside that range (0, subnormal, extreme, inf, NaN) callers fall back to
// exact per-element division (preserving 0/0 -> NaN and tiny/tiny -> 1.0).
inline bool safe_inv_diag(double diag, double& inv) noexcept {
  const double ad = std::fabs(diag);
  if (ad >= 0x1.0p-1020 && ad <= 0x1.0p1020) {
    inv = 1.0 / diag;
    return true;
  }
  return false;
}

// True iff r = x * inv is guaranteed to match x / diag in finite/non-finite
// and normal/subnormal classification (normal magnitude in [2^-1020, 2^1022],
// exact zero input, or non-finite input).
inline bool inv_result_safe(double x, double r) noexcept {
  const double ar = std::fabs(r);
  return (ar >= 0x1.0p-1020 && ar <= 0x1.0p1022) || x == 0.0 ||
         !std::isfinite(x);
}

inline double mul_inv_safe(double x, double diag, double inv) noexcept {
  const double r = x * inv;
  if (inv_result_safe(x, r)) [[likely]]
    return r;
  return x / diag;
}

inline void div_col_by_diag(int64_t m, double diag, double* col) noexcept {
  double inv;
  if (safe_inv_diag(diag, inv)) {
    for (int64_t i = 0; i < m; ++i) col[i] = mul_inv_safe(col[i], diag, inv);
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

void larfg(int64_t n, double* alpha, double* x, int64_t incx, double* tau,
           bool allow_unscaled = false) noexcept {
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
  if (allow_unscaled && !nonfinite && scale >= 1e-120 && scale <= 1e120) {
    // Unscaled Householder reflector for <=4x4 matrices in the safe normal
    // range matches small-linalg JIT QR and Eigen HouseholderQR bit-for-bit
    // when the JIT is disabled.
    double tail_sq = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
      const double xi = x[i * incx];
      tail_sq += xi * xi;
    }
    if (tail_sq <= std::numeric_limits<double>::min()) {
      *tau = 0.0;
      *alpha = a0;
      for (int64_t i = 0; i < n - 1; ++i) x[i * incx] = 0.0;
      return;
    }
    double beta = std::sqrt(a0 * a0 + tail_sq);
    if (a0 >= 0.0) beta = -beta;
    const double denom = a0 - beta;
    for (int64_t i = 0; i < n - 1; ++i) x[i * incx] /= denom;
    *tau = (beta - a0) / beta;
    *alpha = beta;
    return;
  }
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
  // Match small-linalg JIT QR (kMaxDim = 4) unscaled rounding on <=4x4
  // matrices when JIT is disabled, while keeping scaled larfg for larger
  // matrices.
  const bool allow_unscaled = (m <= 4 && n <= 4);
  for (int64_t i = 0; i < k; ++i) {
    double* aii = a + i + i * lda;
    double* v = (i + 1 < m) ? (aii + 1) : aii;
    larfg(m - i, aii, v, 1, &tau[i], allow_unscaled);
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

// Column-major rank-1 tile update (generic fallback when columns may alias).
template <int TileJ>
void trsm_axpy_tile_scalar(int64_t len, const double* ak,
                           double* const (&bp)[TileJ], int64_t i0,
                           const double (&x)[TileJ]) noexcept {
  for (int64_t i = 0; i < len; ++i) {
    const double aik = ak[i];
    for (int t = 0; t < TileJ; ++t) bp[t][i0 + i] -= aik * x[t];
  }
}

inline void trsm_axpy_1(int64_t len, const double* ak, double* bcol,
                        double x) noexcept {
  int64_t i = 0;
#if defined(VECLIFT_TRSM_NEON)
  const float64x2_t xv = vdupq_n_f64(x);
  for (; i + 2 <= len; i += 2) {
    const float64x2_t av = vld1q_f64(ak + i);
    const float64x2_t bv = vld1q_f64(bcol + i);
    vst1q_f64(bcol + i, vsubq_f64(bv, vmulq_f64(av, xv)));
  }
#elif defined(VECLIFT_TRSM_SSE2)
#if defined(__AVX2__)
  const __m256d xv256 = _mm256_set1_pd(x);
  for (; i + 4 <= len; i += 4) {
    const __m256d av = _mm256_loadu_pd(ak + i);
    const __m256d bv = _mm256_loadu_pd(bcol + i);
    _mm256_storeu_pd(bcol + i, _mm256_sub_pd(bv, _mm256_mul_pd(av, xv256)));
  }
#endif
  const __m128d xv128 = _mm_set1_pd(x);
  for (; i + 2 <= len; i += 2) {
    const __m128d av = _mm_loadu_pd(ak + i);
    const __m128d bv = _mm_loadu_pd(bcol + i);
    _mm_storeu_pd(bcol + i, _mm_sub_pd(bv, _mm_mul_pd(av, xv128)));
  }
#endif
  for (; i < len; ++i) bcol[i] -= ak[i] * x;
}

// Register-resident 4-column solve for L * X = B with m == 8, lower, !trans.
// When `inv` is non-null it holds precomputed 1.0 / a[k + k * lda] for all
// normal diagonals in [2^-1020, 2^1020]; when null the diagonal is treated as
// unit (1.0). Keeps all 8x4 = 32 doubles in 16 128-bit lanes across the entire
// forward substitution and updates only element k+1 on even k so 0.0 * inf
// cannot corrupt already-solved even lanes. Returns false (leaving `b`
// untouched) if any scaled finite nonzero entry lands outside [2^-1020, 2^1022]
// so the caller falls back to exact per-element division.
#if defined(VECLIFT_TRSM_NEON)
inline bool trsm_left_ll_m8_n4_fast(const double* a, int64_t lda, double* b,
                                    int64_t ldb, const double* inv) noexcept {
  double* c0 = b;
  double* c1 = b + ldb;
  double* c2 = b + 2 * ldb;
  double* c3 = b + 3 * ldb;
  float64x2_t r00 = vld1q_f64(c0 + 0), r10 = vld1q_f64(c0 + 2);
  float64x2_t r20 = vld1q_f64(c0 + 4), r30 = vld1q_f64(c0 + 6);
  float64x2_t r01 = vld1q_f64(c1 + 0), r11 = vld1q_f64(c1 + 2);
  float64x2_t r21 = vld1q_f64(c1 + 4), r31 = vld1q_f64(c1 + 6);
  float64x2_t r02 = vld1q_f64(c2 + 0), r12 = vld1q_f64(c2 + 2);
  float64x2_t r22 = vld1q_f64(c2 + 4), r32 = vld1q_f64(c2 + 6);
  float64x2_t r03 = vld1q_f64(c3 + 0), r13 = vld1q_f64(c3 + 2);
  float64x2_t r23 = vld1q_f64(c3 + 4), r33 = vld1q_f64(c3 + 6);
  const float64x2_t kLo = vdupq_n_f64(0x1.0p-1020);
  const float64x2_t kHi = vdupq_n_f64(0x1.0p1022);
  const float64x2_t kInf = vdupq_n_f64(std::numeric_limits<double>::infinity());
  const float64x2_t kZero = vdupq_n_f64(0.0);
  uint64x2_t bad_acc = vdupq_n_u64(0);
  auto check_pair = [&](float64x2_t xv, float64x2_t rv) {
    const float64x2_t ar = vabsq_f64(rv);
    const uint64x2_t ar_bad = vorrq_u64(vcltq_f64(ar, kLo), vcgtq_f64(ar, kHi));
    const uint64x2_t x_nz = vreinterpretq_u64_u32(
        vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(xv, kZero))));
    const uint64x2_t x_fin = vcltq_f64(vabsq_f64(xv), kInf);
    bad_acc = vorrq_u64(bad_acc, vandq_u64(ar_bad, vandq_u64(x_nz, x_fin)));
  };
  auto scale_k = [&](int k, float64x2_t& s0, float64x2_t& s1, float64x2_t& s2,
                     float64x2_t& s3, double& x0, double& x1, double& x2,
                     double& x3) {
    if (k & 1) {
      x0 = vgetq_lane_f64(s0, 1);
      x1 = vgetq_lane_f64(s1, 1);
      x2 = vgetq_lane_f64(s2, 1);
      x3 = vgetq_lane_f64(s3, 1);
    } else {
      x0 = vgetq_lane_f64(s0, 0);
      x1 = vgetq_lane_f64(s1, 0);
      x2 = vgetq_lane_f64(s2, 0);
      x3 = vgetq_lane_f64(s3, 0);
    }
    if (inv) {
      const float64x2_t iv = vdupq_n_f64(inv[k]);
      const float64x2_t x01 = vsetq_lane_f64(x1, vdupq_n_f64(x0), 1);
      const float64x2_t x23 = vsetq_lane_f64(x3, vdupq_n_f64(x2), 1);
      const float64x2_t r01 = vmulq_f64(x01, iv);
      const float64x2_t r23 = vmulq_f64(x23, iv);
      check_pair(x01, r01);
      check_pair(x23, r23);
      x0 = vgetq_lane_f64(r01, 0);
      x1 = vgetq_lane_f64(r01, 1);
      x2 = vgetq_lane_f64(r23, 0);
      x3 = vgetq_lane_f64(r23, 1);
      if (k & 1) {
        s0 = vsetq_lane_f64(x0, s0, 1);
        s1 = vsetq_lane_f64(x1, s1, 1);
        s2 = vsetq_lane_f64(x2, s2, 1);
        s3 = vsetq_lane_f64(x3, s3, 1);
      } else {
        s0 = vsetq_lane_f64(x0, s0, 0);
        s1 = vsetq_lane_f64(x1, s1, 0);
        s2 = vsetq_lane_f64(x2, s2, 0);
        s3 = vsetq_lane_f64(x3, s3, 0);
      }
    }
  };
  auto update_pair = [](float64x2_t av, float64x2_t& t0, float64x2_t& t1,
                        float64x2_t& t2, float64x2_t& t3, float64x2_t xv0,
                        float64x2_t xv1, float64x2_t xv2, float64x2_t xv3) {
    t0 = vsubq_f64(t0, vmulq_f64(av, xv0));
    t1 = vsubq_f64(t1, vmulq_f64(av, xv1));
    t2 = vsubq_f64(t2, vmulq_f64(av, xv2));
    t3 = vsubq_f64(t3, vmulq_f64(av, xv3));
  };
  auto update_hi = [](double a1, float64x2_t& t0, float64x2_t& t1,
                      float64x2_t& t2, float64x2_t& t3, double x0, double x1,
                      double x2, double x3) {
    t0 = vsetq_lane_f64(vgetq_lane_f64(t0, 1) - a1 * x0, t0, 1);
    t1 = vsetq_lane_f64(vgetq_lane_f64(t1, 1) - a1 * x1, t1, 1);
    t2 = vsetq_lane_f64(vgetq_lane_f64(t2, 1) - a1 * x2, t2, 1);
    t3 = vsetq_lane_f64(vgetq_lane_f64(t3, 1) - a1 * x3, t3, 1);
  };
  auto step = [&](int k, float64x2_t& s0, float64x2_t& s1, float64x2_t& s2,
                  float64x2_t& s3) {
    double x0, x1, x2, x3;
    scale_k(k, s0, s1, s2, s3, x0, x1, x2, x3);
    const double* ak = a + k * lda;
    if ((k & 1) == 0) update_hi(ak[k + 1], s0, s1, s2, s3, x0, x1, x2, x3);
    if (k < 6) {
      const float64x2_t xv0 = vdupq_n_f64(x0);
      const float64x2_t xv1 = vdupq_n_f64(x1);
      const float64x2_t xv2 = vdupq_n_f64(x2);
      const float64x2_t xv3 = vdupq_n_f64(x3);
      if (k < 2)
        update_pair(vld1q_f64(ak + 2), r10, r11, r12, r13, xv0, xv1, xv2, xv3);
      if (k < 4)
        update_pair(vld1q_f64(ak + 4), r20, r21, r22, r23, xv0, xv1, xv2, xv3);
      update_pair(vld1q_f64(ak + 6), r30, r31, r32, r33, xv0, xv1, xv2, xv3);
    }
  };
  step(0, r00, r01, r02, r03);
  step(1, r00, r01, r02, r03);
  step(2, r10, r11, r12, r13);
  step(3, r10, r11, r12, r13);
  step(4, r20, r21, r22, r23);
  step(5, r20, r21, r22, r23);
  step(6, r30, r31, r32, r33);
  step(7, r30, r31, r32, r33);
  if ((vgetq_lane_u64(bad_acc, 0) | vgetq_lane_u64(bad_acc, 1)) != 0)
      [[unlikely]] {
    return false;
  }
  vst1q_f64(c0 + 0, r00);
  vst1q_f64(c0 + 2, r10);
  vst1q_f64(c0 + 4, r20);
  vst1q_f64(c0 + 6, r30);
  vst1q_f64(c1 + 0, r01);
  vst1q_f64(c1 + 2, r11);
  vst1q_f64(c1 + 4, r21);
  vst1q_f64(c1 + 6, r31);
  vst1q_f64(c2 + 0, r02);
  vst1q_f64(c2 + 2, r12);
  vst1q_f64(c2 + 4, r22);
  vst1q_f64(c2 + 6, r32);
  vst1q_f64(c3 + 0, r03);
  vst1q_f64(c3 + 2, r13);
  vst1q_f64(c3 + 4, r23);
  vst1q_f64(c3 + 6, r33);
  return true;
}
#elif defined(VECLIFT_TRSM_SSE2)
inline bool trsm_left_ll_m8_n4_fast(const double* a, int64_t lda, double* b,
                                    int64_t ldb, const double* inv) noexcept {
  double* c0 = b;
  double* c1 = b + ldb;
  double* c2 = b + 2 * ldb;
  double* c3 = b + 3 * ldb;
  __m128d r00 = _mm_loadu_pd(c0 + 0), r10 = _mm_loadu_pd(c0 + 2);
  __m128d r20 = _mm_loadu_pd(c0 + 4), r30 = _mm_loadu_pd(c0 + 6);
  __m128d r01 = _mm_loadu_pd(c1 + 0), r11 = _mm_loadu_pd(c1 + 2);
  __m128d r21 = _mm_loadu_pd(c1 + 4), r31 = _mm_loadu_pd(c1 + 6);
  __m128d r02 = _mm_loadu_pd(c2 + 0), r12 = _mm_loadu_pd(c2 + 2);
  __m128d r22 = _mm_loadu_pd(c2 + 4), r32 = _mm_loadu_pd(c2 + 6);
  __m128d r03 = _mm_loadu_pd(c3 + 0), r13 = _mm_loadu_pd(c3 + 2);
  __m128d r23 = _mm_loadu_pd(c3 + 4), r33 = _mm_loadu_pd(c3 + 6);
  const __m128d kAbsMask =
      _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffLL));
  const __m128d kLo = _mm_set1_pd(0x1.0p-1020);
  const __m128d kHi = _mm_set1_pd(0x1.0p1022);
  const __m128d kInf = _mm_set1_pd(std::numeric_limits<double>::infinity());
  const __m128d kZero = _mm_setzero_pd();
  __m128d bad_acc = _mm_setzero_pd();
  auto check_pair = [&](__m128d xv, __m128d rv) {
    const __m128d ar = _mm_and_pd(rv, kAbsMask);
    const __m128d ax = _mm_and_pd(xv, kAbsMask);
    const __m128d ar_bad =
        _mm_or_pd(_mm_cmplt_pd(ar, kLo), _mm_cmpgt_pd(ar, kHi));
    const __m128d x_nz = _mm_cmpneq_pd(xv, kZero);
    const __m128d x_fin = _mm_cmplt_pd(ax, kInf);
    bad_acc = _mm_or_pd(bad_acc, _mm_and_pd(ar_bad, _mm_and_pd(x_nz, x_fin)));
  };
  auto update_pair = [](__m128d av, __m128d& t0, __m128d& t1, __m128d& t2,
                        __m128d& t3, __m128d xv0, __m128d xv1, __m128d xv2,
                        __m128d xv3) {
    t0 = _mm_sub_pd(t0, _mm_mul_pd(av, xv0));
    t1 = _mm_sub_pd(t1, _mm_mul_pd(av, xv1));
    t2 = _mm_sub_pd(t2, _mm_mul_pd(av, xv2));
    t3 = _mm_sub_pd(t3, _mm_mul_pd(av, xv3));
  };
  auto get_lane = [](__m128d v, int hi) {
    return hi ? _mm_cvtsd_f64(_mm_unpackhi_pd(v, v)) : _mm_cvtsd_f64(v);
  };
  auto set_lane = [](__m128d v, int hi, double x) {
    return hi ? _mm_move_sd(_mm_set1_pd(x), v) : _mm_move_sd(v, _mm_set_sd(x));
  };
  auto step = [&](int k, __m128d& s0, __m128d& s1, __m128d& s2, __m128d& s3) {
    const int hi = k & 1;
    double x0 = get_lane(s0, hi), x1 = get_lane(s1, hi);
    double x2 = get_lane(s2, hi), x3 = get_lane(s3, hi);
    if (inv) {
      const __m128d iv = _mm_set1_pd(inv[k]);
      const __m128d x01 = _mm_set_pd(x1, x0);
      const __m128d x23 = _mm_set_pd(x3, x2);
      const __m128d r01 = _mm_mul_pd(x01, iv);
      const __m128d r23 = _mm_mul_pd(x23, iv);
      check_pair(x01, r01);
      check_pair(x23, r23);
      x0 = _mm_cvtsd_f64(r01);
      x1 = _mm_cvtsd_f64(_mm_unpackhi_pd(r01, r01));
      x2 = _mm_cvtsd_f64(r23);
      x3 = _mm_cvtsd_f64(_mm_unpackhi_pd(r23, r23));
      s0 = set_lane(s0, hi, x0);
      s1 = set_lane(s1, hi, x1);
      s2 = set_lane(s2, hi, x2);
      s3 = set_lane(s3, hi, x3);
    }
    const double* ak = a + k * lda;
    if (!hi) {
      const double a1 = ak[k + 1];
      s0 = set_lane(s0, 1, get_lane(s0, 1) - a1 * x0);
      s1 = set_lane(s1, 1, get_lane(s1, 1) - a1 * x1);
      s2 = set_lane(s2, 1, get_lane(s2, 1) - a1 * x2);
      s3 = set_lane(s3, 1, get_lane(s3, 1) - a1 * x3);
    }
    if (k < 6) {
      const __m128d xv0 = _mm_set1_pd(x0);
      const __m128d xv1 = _mm_set1_pd(x1);
      const __m128d xv2 = _mm_set1_pd(x2);
      const __m128d xv3 = _mm_set1_pd(x3);
      if (k < 2)
        update_pair(_mm_loadu_pd(ak + 2), r10, r11, r12, r13, xv0, xv1, xv2,
                    xv3);
      if (k < 4)
        update_pair(_mm_loadu_pd(ak + 4), r20, r21, r22, r23, xv0, xv1, xv2,
                    xv3);
      update_pair(_mm_loadu_pd(ak + 6), r30, r31, r32, r33, xv0, xv1, xv2, xv3);
    }
  };
  step(0, r00, r01, r02, r03);
  step(1, r00, r01, r02, r03);
  step(2, r10, r11, r12, r13);
  step(3, r10, r11, r12, r13);
  step(4, r20, r21, r22, r23);
  step(5, r20, r21, r22, r23);
  step(6, r30, r31, r32, r33);
  step(7, r30, r31, r32, r33);
  if (_mm_movemask_pd(bad_acc) != 0) [[unlikely]]
    return false;
  _mm_storeu_pd(c0 + 0, r00);
  _mm_storeu_pd(c0 + 2, r10);
  _mm_storeu_pd(c0 + 4, r20);
  _mm_storeu_pd(c0 + 6, r30);
  _mm_storeu_pd(c1 + 0, r01);
  _mm_storeu_pd(c1 + 2, r11);
  _mm_storeu_pd(c1 + 4, r21);
  _mm_storeu_pd(c1 + 6, r31);
  _mm_storeu_pd(c2 + 0, r02);
  _mm_storeu_pd(c2 + 2, r12);
  _mm_storeu_pd(c2 + 4, r22);
  _mm_storeu_pd(c2 + 6, r32);
  _mm_storeu_pd(c3 + 0, r03);
  _mm_storeu_pd(c3 + 2, r13);
  _mm_storeu_pd(c3 + 4, r23);
  _mm_storeu_pd(c3 + 6, r33);
  return true;
}
#endif

// Scale TileJ entries `bp[t][idx]` by `1.0 / diag` (with exact per-element
// fallback outside [2^-1020, 2^1020] or [2^-1020, 2^1022]) and copy to `out`
// when non-null.
template <int TileJ>
inline void trsm_scale_row(double* const (&bp)[TileJ], int64_t idx, double diag,
                           double* out) noexcept {
  double inv;
  if (safe_inv_diag(diag, inv)) {
    for (int t = 0; t < TileJ; ++t) {
      const double v = mul_inv_safe(bp[t][idx], diag, inv);
      bp[t][idx] = v;
      if (out) out[t] = v;
    }
  } else {
    for (int t = 0; t < TileJ; ++t) {
      const double v = bp[t][idx] / diag;
      bp[t][idx] = v;
      if (out) out[t] = v;
    }
  }
}

template <int TileJ>
void trsm_left_tile(bool lower, bool trans, bool unit, int64_t m,
                    const double* a, int64_t lda, double* b,
                    int64_t ldb) noexcept {
  double* bp[TileJ];
  for (int t = 0; t < TileJ; ++t) bp[t] = b + t * ldb;

  if (!trans && lower) {
    for (int64_t k = 0; k < m; ++k) {
      double x[TileJ];
      if (unit) {
        for (int t = 0; t < TileJ; ++t) x[t] = bp[t][k];
      } else {
        const double diag = a[k + k * lda];
        if constexpr (TileJ == 1) {
          x[0] = bp[0][k] / diag;
          bp[0][k] = x[0];
        } else {
          trsm_scale_row<TileJ>(bp, k, diag, x);
        }
      }
      const int64_t len = m - (k + 1);
      if (len > 0) {
        const double* ak = a + k * lda + (k + 1);
        if constexpr (TileJ == 1) {
          trsm_axpy_1(len, ak, bp[0] + (k + 1), x[0]);
        } else {
          trsm_axpy_tile_scalar<TileJ>(len, ak, bp, k + 1, x);
        }
      }
    }
  } else if (trans && lower) {
    for (int64_t i = m - 1; i >= 0; --i) {
      double s[TileJ];
      for (int t = 0; t < TileJ; ++t) s[t] = bp[t][i];
      const double* ai = a + i * lda;
      for (int64_t k = i + 1; k < m; ++k) {
        const double aki = ai[k];
        for (int t = 0; t < TileJ; ++t) s[t] -= aki * bp[t][k];
      }
      if (unit) {
        for (int t = 0; t < TileJ; ++t) bp[t][i] = s[t];
      } else {
        const double diag = a[i + i * lda];
        if constexpr (TileJ == 1) {
          bp[0][i] = s[0] / diag;
        } else {
          for (int t = 0; t < TileJ; ++t) bp[t][i] = s[t];
          trsm_scale_row<TileJ>(bp, i, diag, nullptr);
        }
      }
    }
  } else if (!trans && !lower) {
    for (int64_t k = m - 1; k >= 0; --k) {
      double x[TileJ];
      if (unit) {
        for (int t = 0; t < TileJ; ++t) x[t] = bp[t][k];
      } else {
        const double diag = a[k + k * lda];
        if constexpr (TileJ == 1) {
          x[0] = bp[0][k] / diag;
          bp[0][k] = x[0];
        } else {
          trsm_scale_row<TileJ>(bp, k, diag, x);
        }
      }
      if (k > 0) {
        const double* ak = a + k * lda;
        if constexpr (TileJ == 1) {
          trsm_axpy_1(k, ak, bp[0], x[0]);
        } else {
          trsm_axpy_tile_scalar<TileJ>(k, ak, bp, 0, x);
        }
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
      if (unit) {
        for (int t = 0; t < TileJ; ++t) bp[t][i] = s[t];
      } else {
        const double diag = a[i + i * lda];
        if constexpr (TileJ == 1) {
          bp[0][i] = s[0] / diag;
        } else {
          for (int t = 0; t < TileJ; ++t) bp[t][i] = s[t];
          trsm_scale_row<TileJ>(bp, i, diag, nullptr);
        }
      }
    }
  }
}

void trsm_left_dispatch(bool lower, bool trans, bool unit, int64_t m, int64_t n,
                        const double* a, int64_t lda, double* b,
                        int64_t ldb) noexcept {
  int64_t j = 0;
#if defined(VECLIFT_TRSM_NEON) || defined(VECLIFT_TRSM_SSE2)
  if (!trans && lower && m == 8 && n >= 4 && ldb >= 8) {
    double inv_buf[8];
    const double* inv = nullptr;
    bool all_safe = true;
    if (!unit) {
      for (int k = 0; k < 8; ++k) {
        if (!safe_inv_diag(a[k + k * lda], inv_buf[k])) {
          all_safe = false;
          break;
        }
      }
      inv = inv_buf;
    }
    if (all_safe) {
      bool m8_done = true;
      for (; j + 3 < n; j += 4) {
        if (!trsm_left_ll_m8_n4_fast(a, lda, b + j * ldb, ldb, inv)) {
          m8_done = false;
          break;
        }
      }
      if (m8_done) {
        for (; j < n; ++j)
          trsm_left_tile<1>(lower, trans, unit, m, a, lda, b + j * ldb, ldb);
        return;
      }
    }
  }
#endif
  for (; j + 7 < n; j += 8)
    trsm_left_tile<8>(lower, trans, unit, m, a, lda, b + j * ldb, ldb);
  for (; j + 3 < n; j += 4)
    trsm_left_tile<4>(lower, trans, unit, m, a, lda, b + j * ldb, ldb);
  for (; j < n; ++j)
    trsm_left_tile<1>(lower, trans, unit, m, a, lda, b + j * ldb, ldb);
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
    return num / diag;  // preserves exact IEEE rounding, 0/0 -> NaN & Inf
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
    trsm_left_dispatch(lower, trans, unit, m, n, a, lda, b, ldb);
    return;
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
  } else if (target.isa == mj::Isa::X64 && target.f64_lanes() == 4) {
    *mr = 8;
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

using SmallGemvFn = void (*)(int64_t rows, int64_t cols, const double* a,
                             const double* x, double* out);

// Shared canonical small-GEMV IR emitters. Every row of fwd, every column of
// bwd, and every element of outer performs the exact same IEEE sequence
// whether rows/cols are compile-time constants (inlined into a model JIT) or
// runtime arguments (compiled once into MicroKernels below).
namespace small_gemv_emit {

inline constexpr int kRowVecs = 8;
inline constexpr int kBwdCols = 4;

inline mj::Value fma_or_muladd(mj::Builder& b, bool has_fma, mj::Value a,
                               mj::Value x, mj::Value acc) {
  return has_fma ? b.fma(a, x, acc, mj::FmaKind::MulAdd)
                 : b.add(b.mul(a, x), acc);
}

inline void fwd_rows(mj::Builder& b, bool has_fma, mj::Value X, mj::MemTag tx,
                     mj::Value x, mj::MemTag txv, mj::Value out, mj::MemTag to,
                     mj::Value row_stride_bytes, mj::Value end_xp, mj::Value i,
                     int nv, int ns) {
  const int w = b.lanes();
  const mj::Value i_bytes = b.shl(i, b.ci64(3));
  std::vector<mj::Type> types{mj::Type::I64, mj::Type::I64};
  std::vector<mj::Value> init{b.add(X, i_bytes), x};
  const mj::Value zv = nv > 0 ? b.splat(b.cf64(0.0)) : mj::Value{};
  for (int v = 0; v < nv; ++v) {
    types.push_back(mj::Type::F64V);
    init.push_back(zv);
  }
  for (int s = 0; s < ns; ++s) {
    types.push_back(mj::Type::F64);
    init.push_back(b.cf64(0.0));
  }
  const mj::Block head = b.block(types), exit = b.block(types);
  b.br(head, init);
  b.set_block(head);
  const mj::Value p = b.param(head, 0), xp = b.param(head, 1);
  const mj::Value xj = b.load(mj::Type::F64, xp, 0, txv);
  std::vector<mj::Value> next{b.add(p, row_stride_bytes), b.add(xp, b.ci64(8))};
  if (nv > 0) {
    const mj::Value xv = b.splat(xj);
    for (int v = 0; v < nv; ++v)
      next.push_back(fma_or_muladd(
          b, has_fma, b.load(mj::Type::F64V, p, (int32_t)(8 * v * w), tx), xv,
          b.param(head, 2 + v)));
  }
  // Scalar tail rows use two roundings (acc + a * x) to match Eigen's
  // non-packet gemv accumulation.
  for (int s = 0; s < ns; ++s)
    next.push_back(b.add(
        b.param(head, 2 + nv + s),
        b.mul(b.load(mj::Type::F64, p, (int32_t)(8 * (nv * w + s)), tx), xj)));
  b.br_cond(b.cmp(mj::Cond::Ne, next[1], end_xp), head, next, exit, next);
  b.set_block(exit);
  const mj::Value o = b.add(out, i_bytes);
  for (int v = 0; v < nv; ++v)
    b.store(b.param(exit, 2 + v), o, (int32_t)(8 * v * w), to);
  for (int s = 0; s < ns; ++s)
    b.store(b.param(exit, 2 + nv + s), o, (int32_t)(8 * (nv * w + s)), to);
}

inline void bwd_cols(mj::Builder& b, bool has_fma, mj::Value X, mj::MemTag tx,
                     mj::Value d, mj::MemTag td, mj::Value adj, mj::MemTag ta,
                     mj::Value rows_val, mj::Value full_val,
                     mj::Value row_stride_bytes, mj::Value k, int nc,
                     int64_t fixed_rows) {
  const int w = b.lanes();
  const mj::Value col0 = b.add(X, b.shl(b.mul(k, rows_val), b.ci64(3)));
  std::vector<mj::Value> col(static_cast<size_t>(nc));
  for (int c = 0; c < nc; ++c)
    col[static_cast<size_t>(c)] =
        c == 0 ? col0 : b.add(col0, b.mul(row_stride_bytes, b.ci64(c)));
  std::vector<mj::Value> cc(static_cast<size_t>(nc));
  const bool know_rows = fixed_rows >= 0;
  const int64_t fixed_full = know_rows ? (fixed_rows / w) * w : -1;
  if (!know_rows || fixed_full > 0) {
    mj::Block scalar_entry;
    if (!know_rows) {
      const mj::Block vec_entry = b.block();
      scalar_entry = b.block();
      b.br_cond(b.cmp(mj::Cond::Gt, full_val, b.ci64(0)), vec_entry, {},
                scalar_entry, {});
      b.set_block(vec_entry);
    }
    std::vector<mj::Type> types{mj::Type::I64};
    std::vector<mj::Value> init{b.ci64(0)};
    const mj::Value zv = b.splat(b.cf64(0.0));
    for (int c = 0; c < nc; ++c) {
      types.push_back(mj::Type::F64V);
      init.push_back(zv);
    }
    const mj::Block head = b.block(types), exit = b.block(types);
    b.br(head, init);
    b.set_block(head);
    const mj::Value j = b.param(head, 0);
    const mj::Value dv = b.load_idx(mj::Type::F64V, d, j, 3, td);
    std::vector<mj::Value> next{b.add(j, b.ci64(w))};
    for (int c = 0; c < nc; ++c)
      next.push_back(fma_or_muladd(
          b, has_fma,
          b.load_idx(mj::Type::F64V, col[static_cast<size_t>(c)], j, 3, tx), dv,
          b.param(head, 1 + c)));
    b.br_cond(b.cmp(mj::Cond::Ne, next[0], full_val), head, next, exit, next);
    b.set_block(exit);
    for (int c = 0; c < nc; ++c) {
      const mj::Value v = b.param(exit, 1 + c);
      cc[static_cast<size_t>(c)] = w == 1 ? b.extract(v, 0) : b.hadd(v);
    }
    if (!know_rows) {
      const mj::Block tail_join = b.block(
          std::vector<mj::Type>(static_cast<size_t>(nc), mj::Type::F64));
      b.br(tail_join, cc);
      b.set_block(scalar_entry);
      b.br(tail_join,
           std::vector<mj::Value>(static_cast<size_t>(nc), b.cf64(0.0)));
      b.set_block(tail_join);
      for (int c = 0; c < nc; ++c)
        cc[static_cast<size_t>(c)] = b.param(tail_join, c);
    }
  } else {
    for (int c = 0; c < nc; ++c) cc[static_cast<size_t>(c)] = b.cf64(0.0);
  }
  if (!know_rows) {
    std::vector<mj::Type> types{mj::Type::I64};
    std::vector<mj::Value> init{full_val};
    for (int c = 0; c < nc; ++c) {
      types.push_back(mj::Type::F64);
      init.push_back(cc[static_cast<size_t>(c)]);
    }
    const mj::Block head = b.block(types), body = b.block(),
                    exit = b.block(types);
    b.br(head, init);
    b.set_block(head);
    const mj::Value j = b.param(head, 0);
    std::vector<mj::Value> cur{j};
    for (int c = 0; c < nc; ++c) cur.push_back(b.param(head, 1 + c));
    b.br_cond(b.cmp(mj::Cond::Lt, j, rows_val), body, {}, exit, cur);
    b.set_block(body);
    const mj::Value dj = b.load_idx(mj::Type::F64, d, j, 3, td);
    std::vector<mj::Value> next{b.add(j, b.ci64(1))};
    for (int c = 0; c < nc; ++c)
      next.push_back(fma_or_muladd(
          b, has_fma,
          b.load_idx(mj::Type::F64, col[static_cast<size_t>(c)], j, 3, tx), dj,
          b.param(head, 1 + c)));
    b.br(head, next);
    b.set_block(exit);
    for (int c = 0; c < nc; ++c)
      cc[static_cast<size_t>(c)] = b.param(exit, 1 + c);
  } else {
    for (int64_t j = fixed_full; j < fixed_rows; ++j) {
      const mj::Value dj = b.load(mj::Type::F64, d, (int32_t)(8 * j), td);
      for (int c = 0; c < nc; ++c)
        cc[static_cast<size_t>(c)] =
            fma_or_muladd(b, has_fma,
                          b.load(mj::Type::F64, col[static_cast<size_t>(c)],
                                 (int32_t)(8 * j), tx),
                          dj, cc[static_cast<size_t>(c)]);
    }
  }
  const mj::Value a = b.add(adj, b.shl(k, b.ci64(3)));
  for (int c = 0; c < nc; ++c) {
    const mj::Value old = b.load(mj::Type::F64, a, 8 * c, ta);
    b.store(b.add(old, cc[static_cast<size_t>(c)]), a, 8 * c, ta);
  }
}

inline void outer_col(mj::Builder& b, mj::Value u, mj::MemTag tu, mj::Value vj,
                      mj::Value p, mj::MemTag ta, mj::Value rows_val,
                      mj::Value full_bytes, int64_t fixed_rows) {
  const int w = b.lanes();
  const bool know_rows = fixed_rows >= 0;
  const int64_t fixed_full = know_rows ? (fixed_rows / w) * w : -1;
  if (!know_rows || fixed_full > 0) {
    mj::Block scalar_entry;
    if (!know_rows) {
      const mj::Block vec_entry = b.block();
      scalar_entry = b.block();
      b.br_cond(b.cmp(mj::Cond::Gt, full_bytes, b.ci64(0)), vec_entry, {},
                scalar_entry, {});
      b.set_block(vec_entry);
    }
    const mj::Value vv = b.splat(vj);
    const mj::Block row = b.block({mj::Type::I64}), done = b.block();
    b.br(row, {b.ci64(0)});
    b.set_block(row);
    const mj::Value q = b.param(row, 0);
    const mj::Value t = b.mul(b.load(mj::Type::F64V, b.add(u, q), 0, tu), vv);
    const mj::Value a = b.add(p, q);
    b.store(b.add(b.load(mj::Type::F64V, a, 0, ta), t), a, 0, ta);
    const mj::Value qn = b.add(q, b.ci64(8 * w));
    b.br_cond(b.cmp(mj::Cond::Ne, qn, full_bytes), row, {qn}, done, {});
    b.set_block(done);
    if (!know_rows) {
      const mj::Block join = b.block();
      b.br(join, {});
      b.set_block(scalar_entry);
      b.br(join, {});
      b.set_block(join);
    }
  }
  if (!know_rows) {
    const mj::Value end_b = b.shl(rows_val, b.ci64(3));
    const mj::Block row = b.block({mj::Type::I64}), body = b.block(),
                    done = b.block();
    b.br(row, {full_bytes});
    b.set_block(row);
    const mj::Value q = b.param(row, 0);
    b.br_cond(b.cmp(mj::Cond::Lt, q, end_b), body, {}, done, {});
    b.set_block(body);
    const mj::Value t = b.mul(b.load(mj::Type::F64, b.add(u, q), 0, tu), vj);
    const mj::Value a = b.add(p, q);
    b.store(b.add(b.load(mj::Type::F64, a, 0, ta), t), a, 0, ta);
    b.br(row, {b.add(q, b.ci64(8))});
    b.set_block(done);
  } else {
    for (int64_t i = fixed_full; i < fixed_rows; ++i) {
      const int32_t off = (int32_t)(8 * i);
      const mj::Value t = b.mul(b.load(mj::Type::F64, u, off, tu), vj);
      b.store(b.add(b.load(mj::Type::F64, p, off, ta), t), p, off, ta);
    }
  }
}

}  // namespace small_gemv_emit

bool build_small_gemv_fwd_kernel(const mj::Target& target, mj::Code& code,
                                 std::string* err) {
  const int w = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11100};
  mj::Builder b(fn, w, sig);
  const mj::Value rows = b.arg(0), cols = b.arg(1);
  const mj::Value X = b.arg(2), x = b.arg(3), out = b.arg(4);
  const mj::MemTag tx{1, true, false}, txv{2, true, false}, to{3, false, false};
  const mj::Block non_empty = b.block(), ret_blk = b.block();
  const mj::Value pos_r = b.cmp(mj::Cond::Gt, rows, b.ci64(0));
  const mj::Value pos_c = b.cmp(mj::Cond::Gt, cols, b.ci64(0));
  b.br_cond(b.band(pos_r, pos_c), non_empty, {}, ret_blk, {});
  b.set_block(non_empty);
  const mj::Value row_stride_b = b.shl(rows, b.ci64(3));
  const mj::Value end_xp = b.add(x, b.shl(cols, b.ci64(3)));
  const int64_t step8 = small_gemv_emit::kRowVecs * w;
  const mj::Value nvec = b.band(rows, b.ci64(-w));
  const mj::Value lim8 = b.band(rows, b.ci64(-step8));
  const mj::Block h8 = b.block({mj::Type::I64}), b8 = b.block(),
                  h1 = b.block({mj::Type::I64}), b1 = b.block(),
                  hs = b.block({mj::Type::I64}), bs = b.block();
  b.br(h8, {b.ci64(0)});
  b.set_block(h8);
  const mj::Value i8 = b.param(h8, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, i8, lim8), b8, {}, h1, {i8});
  b.set_block(b8);
  small_gemv_emit::fwd_rows(b, target.has_fma, X, tx, x, txv, out, to,
                            row_stride_b, end_xp, i8, small_gemv_emit::kRowVecs,
                            0);
  b.br(h8, {b.add(i8, b.ci64(step8))});
  b.set_block(h1);
  const mj::Value i1 = b.param(h1, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, i1, nvec), b1, {}, hs, {i1});
  b.set_block(b1);
  small_gemv_emit::fwd_rows(b, target.has_fma, X, tx, x, txv, out, to,
                            row_stride_b, end_xp, i1, 1, 0);
  b.br(h1, {b.add(i1, b.ci64(w))});
  b.set_block(hs);
  const mj::Value is = b.param(hs, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, is, rows), bs, {}, ret_blk, {});
  b.set_block(bs);
  small_gemv_emit::fwd_rows(b, target.has_fma, X, tx, x, txv, out, to,
                            row_stride_b, end_xp, is, 0, 1);
  b.br(hs, {b.add(is, b.ci64(1))});
  b.set_block(ret_blk);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

bool build_small_gemv_bwd_kernel(const mj::Target& target, mj::Code& code,
                                 std::string* err) {
  const int w = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11100};
  mj::Builder b(fn, w, sig);
  const mj::Value rows = b.arg(0), cols = b.arg(1);
  const mj::Value X = b.arg(2), d = b.arg(3), adj = b.arg(4);
  const mj::MemTag tx{1, true, false}, td{2, true, false}, ta{3, false, false};
  const mj::Block non_empty = b.block(), ret_blk = b.block();
  const mj::Value pos_r = b.cmp(mj::Cond::Gt, rows, b.ci64(0));
  const mj::Value pos_c = b.cmp(mj::Cond::Gt, cols, b.ci64(0));
  b.br_cond(b.band(pos_r, pos_c), non_empty, {}, ret_blk, {});
  b.set_block(non_empty);
  const mj::Value full = b.band(rows, b.ci64(-w));
  const mj::Value row_stride_b = b.shl(rows, b.ci64(3));
  const mj::Value lim4 = b.band(cols, b.ci64(-small_gemv_emit::kBwdCols));
  const mj::Block h4 = b.block({mj::Type::I64}), b4 = b.block(),
                  h1 = b.block({mj::Type::I64}), b1 = b.block();
  b.br(h4, {b.ci64(0)});
  b.set_block(h4);
  const mj::Value k4 = b.param(h4, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, k4, lim4), b4, {}, h1, {k4});
  b.set_block(b4);
  small_gemv_emit::bwd_cols(b, target.has_fma, X, tx, d, td, adj, ta, rows,
                            full, row_stride_b, k4, small_gemv_emit::kBwdCols,
                            -1);
  b.br(h4, {b.add(k4, b.ci64(small_gemv_emit::kBwdCols))});
  b.set_block(h1);
  const mj::Value k1 = b.param(h1, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, k1, cols), b1, {}, ret_blk, {});
  b.set_block(b1);
  small_gemv_emit::bwd_cols(b, target.has_fma, X, tx, d, td, adj, ta, rows,
                            full, row_stride_b, k1, 1, -1);
  b.br(h1, {b.add(k1, b.ci64(1))});
  b.set_block(ret_blk);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

bool build_small_gemv_outer_kernel(const mj::Target& target, mj::Code& code,
                                   std::string* err) {
  const int w = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11100};
  mj::Builder b(fn, w, sig);
  const mj::Value rows = b.arg(0), cols = b.arg(1);
  const mj::Value u = b.arg(2), v = b.arg(3), adj = b.arg(4);
  const mj::MemTag tu{1, true, false}, tv{2, true, false}, ta{3, false, false};
  const mj::Block non_empty = b.block(), ret_blk = b.block();
  const mj::Value pos_r = b.cmp(mj::Cond::Gt, rows, b.ci64(0));
  const mj::Value pos_c = b.cmp(mj::Cond::Gt, cols, b.ci64(0));
  b.br_cond(b.band(pos_r, pos_c), non_empty, {}, ret_blk, {});
  b.set_block(non_empty);
  const mj::Value full_b = b.shl(b.band(rows, b.ci64(-w)), b.ci64(3));
  const mj::Value row_stride_b = b.shl(rows, b.ci64(3));
  const mj::Value end_v = b.add(v, b.shl(cols, b.ci64(3)));
  const mj::Block head = b.block({mj::Type::I64, mj::Type::I64});
  b.br(head, {adj, v});
  b.set_block(head);
  const mj::Value p = b.param(head, 0), vp = b.param(head, 1);
  const mj::Value vj = b.load(mj::Type::F64, vp, 0, tv);
  small_gemv_emit::outer_col(b, u, tu, vj, p, ta, rows, full_b, -1);
  const mj::Value vn = b.add(vp, b.ci64(8));
  b.br_cond(b.cmp(mj::Cond::Ne, vn, end_v), head, {b.add(p, row_stride_b), vn},
            ret_blk, {});
  b.set_block(ret_blk);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

struct GebpKernels {
  mj::OwnedExecSlab slab;
  GebpFn beta0 = nullptr;
  GebpFn betagen = nullptr;
  Info info{};
};

struct GemvKernels {
  mj::OwnedExecSlab slab;
  GemvN4Fn gemv_n4_b0 = nullptr;
  GemvN4Fn gemv_n4_bgen = nullptr;
  GemvT4Fn gemv_t_dot4 = nullptr;
};

struct SmallGemvKernels {
  mj::OwnedExecSlab slab;
  SmallGemvFn small_gemv_fwd = nullptr;
  SmallGemvFn small_gemv_bwd = nullptr;
  SmallGemvFn small_gemv_outer = nullptr;
};

mj::OnceCache<GebpKernels> g_gebp_cache;
mj::OnceCache<GemvKernels> g_gemv_cache;
mj::OnceCache<SmallGemvKernels> g_small_gemv_cache;

const GebpKernels* get_gebp_kernels() noexcept {
  return g_gebp_cache.get_or_init([](uint64_t, GebpKernels& mk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;
    const int lanes = target.f64_lanes();
    int mr = 0, nr = 0;
    default_tile(target, &mr, &nr);

    mj::Code codes[2];
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, codes[0], &err) ||
        !build_gebp_kernel(target, mr, nr, false, codes[1], &err)) {
      return false;
    }
    if (!mk.slab.install(codes, 2, &err)) return false;
    mk.beta0 = mk.slab.entry_as<GebpFn>(0);
    mk.betagen = mk.slab.entry_as<GebpFn>(1);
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

const GemvKernels* get_gemv_kernels() noexcept {
  return g_gemv_cache.get_or_init([](uint64_t, GemvKernels& mk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

    mj::Code codes[3];
    std::string err;
    if (!build_gemv_n4_kernel(target, true, codes[0], &err) ||
        !build_gemv_n4_kernel(target, false, codes[1], &err) ||
        !build_gemv_t_dot4_kernel(target, codes[2], &err)) {
      return false;
    }
    if (!mk.slab.install(codes, 3, &err)) return false;
    mk.gemv_n4_b0 = mk.slab.entry_as<GemvN4Fn>(0);
    mk.gemv_n4_bgen = mk.slab.entry_as<GemvN4Fn>(1);
    mk.gemv_t_dot4 = mk.slab.entry_as<GemvT4Fn>(2);
    return true;
  });
}

const SmallGemvKernels* get_small_gemv_kernels() noexcept {
  return g_small_gemv_cache.get_or_init(
      [](uint64_t, SmallGemvKernels& mk) -> bool {
        const mj::Target target = mj::Target::host();
        if (!mj::host_can_run(target) || !mj::install_supported()) return false;

        mj::Code codes[3];
        std::string err;
        if (!build_small_gemv_fwd_kernel(target, codes[0], &err) ||
            !build_small_gemv_bwd_kernel(target, codes[1], &err) ||
            !build_small_gemv_outer_kernel(target, codes[2], &err)) {
          return false;
        }
        if (!mk.slab.install(codes, 3, &err)) return false;
        mk.small_gemv_fwd = mk.slab.entry_as<SmallGemvFn>(0);
        mk.small_gemv_bwd = mk.slab.entry_as<SmallGemvFn>(1);
        mk.small_gemv_outer = mk.slab.entry_as<SmallGemvFn>(2);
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

void gemm_impl(const GebpKernels* mk, bool trans_a, bool trans_b, int64_t m,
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

void trsm_rec(const GebpKernels* mk, bool left, bool lower, bool trans,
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

void gemv_impl(const GemvKernels* mk, bool trans, int64_t m, int64_t n,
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
    const bool scale_post = (post_alpha != 1.0);
    AlignedScratch<128> acc_buf(
        scale_post ? static_cast<size_t>(std::min<int64_t>(kRowStrip, m)) : 0);
    for (int64_t i0 = 0; i0 < m; i0 += kRowStrip) {
      const int64_t ib = std::min(kRowStrip, m - i0);
      double* yi = y + i0;
      double* dst = scale_post ? acc_buf.get() : yi;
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
        const double* acc = acc_buf.get();
        if (beta == 0.0) {
          for (int64_t i = 0; i < ib; ++i) yi[i] = post_alpha * acc[i];
        } else {
          for (int64_t i = 0; i < ib; ++i)
            yi[i] = post_alpha * acc[i] + beta * yi[i];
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

void trmm_rec(const GebpKernels* mk, bool left, bool lower, bool trans,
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

void syrk_impl(const GebpKernels* mk, bool lower, bool trans, int64_t n,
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
void larfb(const GebpKernels* mk, bool left, bool trans, int64_t rm, int64_t rn,
           int64_t jb, const double* v, int64_t ldv, const double* t,
           int64_t ldt, double* c, int64_t ldc, double* work,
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
  return get_gebp_kernels() != nullptr;
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const GebpKernels* mk = get_gebp_kernels();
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
  return m >= t.gemv_min_rows && n >= t.gemv_min_cols &&
         get_gemv_kernels() != nullptr;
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
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) unblocked::scale_col_major(y_len, 1, beta, y, 1);
    return true;
  }
  const int64_t y_len = trans ? n : m;
  if (alpha == 0.0) {
    unblocked::scale_col_major(y_len, 1, beta, y, 1);
    return true;
  }
  const GemvKernels* mk = get_gemv_kernels();
  if (!mk) return false;
  const int64_t x_len = trans ? m : n;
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

bool small_gemv_fwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* x_vec, double* out) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  if (rows <= 0) return true;
  if (cols <= 0) {
    std::fill_n(out, rows, 0.0);
    return true;
  }
  const SmallGemvKernels* mk = get_small_gemv_kernels();
  if (!mk || !mk->small_gemv_fwd) return false;
  call_entry(mk->small_gemv_fwd, rows, cols, x_mat, x_vec, out);
  return true;
#else
  (void)rows, (void)cols, (void)x_mat, (void)x_vec, (void)out;
  return false;
#endif
}

bool small_gemv_bwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* d, double* adj) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  if (rows <= 0 || cols <= 0) return true;
  const SmallGemvKernels* mk = get_small_gemv_kernels();
  if (!mk || !mk->small_gemv_bwd) return false;
  call_entry(mk->small_gemv_bwd, rows, cols, x_mat, d, adj);
  return true;
#else
  (void)rows, (void)cols, (void)x_mat, (void)d, (void)adj;
  return false;
#endif
}

bool small_gemv_outer(int64_t rows, int64_t cols, const double* u,
                      const double* v, double* adj) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  if (rows <= 0 || cols <= 0) return true;
  const SmallGemvKernels* mk = get_small_gemv_kernels();
  if (!mk || !mk->small_gemv_outer) return false;
  call_entry(mk->small_gemv_outer, rows, cols, u, v, adj);
  return true;
#else
  (void)rows, (void)cols, (void)u, (void)v, (void)adj;
  return false;
#endif
}

#ifdef VECLIFT_BLAS_BACKEND
void emit_small_gemv_fwd(Builder& b, bool has_fma, Value x_mat, MemTag tx_mat,
                         Value x_vec, MemTag tx_vec, Value out, MemTag tout,
                         int64_t rows, int64_t cols) {
  if (rows <= 0) return;
  if (cols <= 0) {
    for (int64_t i = 0; i < rows; ++i)
      b.store(b.cf64(0.0), out, (int32_t)(8 * i), tout);
    return;
  }
  const int w = b.lanes();
  const int64_t nvec = rows / w;
  const int64_t nblk = nvec / small_gemv_emit::kRowVecs;
  const int64_t step = small_gemv_emit::kRowVecs * w;
  const Value row_stride_b = b.ci64(8 * rows);
  const Value end_xp = b.add(x_vec, b.ci64(8 * cols));
  if (nblk > 0) {
    const Block head = b.block({Type::I64}), exit = b.block();
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    const Value i = b.param(head, 0);
    small_gemv_emit::fwd_rows(b, has_fma, x_mat, tx_mat, x_vec, tx_vec, out,
                              tout, row_stride_b, end_xp, i,
                              small_gemv_emit::kRowVecs, 0);
    const Value next = b.add(i, b.ci64(step));
    b.br_cond(b.cmp(Cond::Ne, next, b.ci64(nblk * step)), head, {next}, exit,
              {});
    b.set_block(exit);
  }
  const int nv = static_cast<int>(nvec - nblk * small_gemv_emit::kRowVecs);
  const int ns = static_cast<int>(rows - nvec * w);
  if (nv + ns > 0) {
    small_gemv_emit::fwd_rows(b, has_fma, x_mat, tx_mat, x_vec, tx_vec, out,
                              tout, row_stride_b, end_xp, b.ci64(nblk * step),
                              nv, ns);
  }
}

void emit_small_gemv_bwd(Builder& b, bool has_fma, Value x_mat, MemTag tx_mat,
                         Value d, MemTag td, Value adj, MemTag tadj,
                         int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0) return;
  const int w = b.lanes();
  const Value rows_val = b.ci64(rows);
  const Value full_val = b.ci64((rows / w) * w);
  const Value row_stride_b = b.ci64(8 * rows);
  const int64_t ngrp = cols / small_gemv_emit::kBwdCols;
  if (ngrp > 0) {
    const Block head = b.block({Type::I64}), exit = b.block();
    b.br(head, {b.ci64(0)});
    b.set_block(head);
    const Value k = b.param(head, 0);
    small_gemv_emit::bwd_cols(b, has_fma, x_mat, tx_mat, d, td, adj, tadj,
                              rows_val, full_val, row_stride_b, k,
                              small_gemv_emit::kBwdCols, rows);
    const Value next = b.add(k, b.ci64(small_gemv_emit::kBwdCols));
    b.br_cond(b.cmp(Cond::Ne, next, b.ci64(ngrp * small_gemv_emit::kBwdCols)),
              head, {next}, exit, {});
    b.set_block(exit);
  }
  const int left = static_cast<int>(cols - ngrp * small_gemv_emit::kBwdCols);
  if (left > 0) {
    small_gemv_emit::bwd_cols(
        b, has_fma, x_mat, tx_mat, d, td, adj, tadj, rows_val, full_val,
        row_stride_b, b.ci64(ngrp * small_gemv_emit::kBwdCols), left, rows);
  }
}

void emit_small_gemv_outer(Builder& b, bool has_fma, Value u, MemTag tu,
                           Value v, MemTag tv, Value adj, MemTag tadj,
                           int64_t rows, int64_t cols) {
  (void)has_fma;
  if (rows <= 0 || cols <= 0) return;
  const int w = b.lanes();
  const Value rows_val = b.ci64(rows);
  const Value full_b = b.ci64(8 * (rows / w) * w);
  const Value end = b.add(v, b.ci64(8 * cols));
  const Block head = b.block({Type::I64, Type::I64}), exit = b.block();
  b.br(head, {adj, v});
  b.set_block(head);
  const Value p = b.param(head, 0), vp = b.param(head, 1);
  const Value vj = b.load(Type::F64, vp, 0, tv);
  small_gemv_emit::outer_col(b, u, tu, vj, p, tadj, rows_val, full_b, rows);
  const Value vn = b.add(vp, b.ci64(8));
  b.br_cond(b.cmp(Cond::Ne, vn, end), head, {b.add(p, b.ci64(8 * rows)), vn},
            exit, {});
  b.set_block(exit);
}
#endif  // VECLIFT_BLAS_BACKEND

bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  if (m <= 0 || n <= 0) return true;
  if (k <= 0 || alpha == 0.0) {
    unblocked::scale_col_major(m, n, beta, c, ldc);
    return true;
  }
  const GebpKernels* mk = get_gebp_kernels();
  if (!mk) return false;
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
  if (n <= 0) return true;
  if (k <= 0 || alpha == 0.0) {
    unblocked::scale_tri(lower, n, beta, c, ldc);
    return true;
  }
  const GebpKernels* mk = get_gebp_kernels();
  if (!mk) return false;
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
  const GebpKernels* mk = get_gebp_kernels();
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
  const GebpKernels* mk = get_gebp_kernels();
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
  if (m <= 0 || n <= 0) return true;
  if (alpha == 0.0) {
    unblocked::scale_col_major(m, n, beta, c, ldc);
    return true;
  }
  const GebpKernels* mk = get_gebp_kernels();
  if (!mk) return false;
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
  const GebpKernels* mk = get_gebp_kernels();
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
  const GebpKernels* mk = get_gebp_kernels();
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
  const GebpKernels* mk = get_gebp_kernels();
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
  if (k <= 8 && std::min(m, n) <= 16)
    return unblocked::ormqr(left, trans, m, n, k, a, lda, tau, c, ldc);
  const GebpKernels* mk = get_gebp_kernels();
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
