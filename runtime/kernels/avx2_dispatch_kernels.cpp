// Selective AVX2 kernels (non-FMA) compiled as a single isolated translation
// unit with `-mavx2 -mno-fma` on x86-64 GCC/Clang (non-WASM, non-CRAN).
//
// Rules for this TU:
// - Never include Eigen headers here (avoids ODR/COMDAT collisions where the
//   linker could select an AVX2 Eigen template for SSE2 callers).
// - Keep every function (including internal helpers) inside namespace
//   stanli::avx2 so tools/check_isa_baseline.py verifies 100% of AVX2
//   instructions stay confined to CPUID-guarded stanli::avx2::* symbols.
// - Use unfused mul+add/sub (no FMA) to match baseline SSE2 IEEE rounding.
#include <stanli/avx2_dispatch.hpp>

#ifdef STANLI_AVX2_DISPATCH_ACTIVE

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <veclift/math_formulas.hpp>
#include <veclift/math_tables.hpp>

namespace stanli {
namespace avx2 {

#if defined(__APPLE__)
#define STANLI_AVX2_SECTION \
  __attribute__((section("__TEXT,__stanli_avx2,regular,pure_instructions")))
#else
#define STANLI_AVX2_SECTION __attribute__((section(".stanli_avx2")))
#endif

// 4-lane AVX2 (non-FMA) adapter for veclift::math_formulas::exp_tab.
struct Avx2F64x4Ops {
  using F = __m256d;
  using I = __m256i;

  static inline STANLI_AVX2_SECTION F f(double v) noexcept {
    return _mm256_set1_pd(v);
  }
  static inline STANLI_AVX2_SECTION I i(int64_t v) noexcept {
    return _mm256_set1_epi64x(v);
  }
  static inline STANLI_AVX2_SECTION F add(F a, F b) noexcept {
    return _mm256_add_pd(a, b);
  }
  static inline STANLI_AVX2_SECTION F sub(F a, F b) noexcept {
    return _mm256_sub_pd(a, b);
  }
  static inline STANLI_AVX2_SECTION F mul(F a, F b) noexcept {
    return _mm256_mul_pd(a, b);
  }
  static inline STANLI_AVX2_SECTION F unfused_madd(F a, F b, F c) noexcept {
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
  }
  static inline STANLI_AVX2_SECTION F madd(F a, F b, F c) noexcept {
    return unfused_madd(a, b, c);
  }
  static inline STANLI_AVX2_SECTION I sub_i(I a, I b) noexcept {
    return _mm256_sub_epi64(a, b);
  }
  static inline STANLI_AVX2_SECTION I add_i(I a, I b) noexcept {
    return _mm256_add_epi64(a, b);
  }
  static inline STANLI_AVX2_SECTION I band(I a, I b) noexcept {
    return _mm256_and_si256(a, b);
  }
  static inline STANLI_AVX2_SECTION I shl(I a, int k) noexcept {
    return _mm256_slli_epi64(a, k);
  }
  static inline STANLI_AVX2_SECTION I f_to_i(F x) noexcept {
    return _mm256_castpd_si256(x);
  }
  static inline STANLI_AVX2_SECTION F i_to_f(I x) noexcept {
    return _mm256_castsi256_pd(x);
  }
  static inline STANLI_AVX2_SECTION void exp_tab_lookup(I idx, F& tail,
                                                        I& sbits) noexcept {
    alignas(32) uint64_t idxs[4];
    alignas(32) double tbuf[4];
    alignas(32) uint64_t sbuf[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), idx);
    for (int lane = 0; lane < 4; ++lane) {
      const auto& e = veclift::math_tables::kExpTab[idxs[lane]];
      tbuf[lane] = e.tail;
      sbuf[lane] = e.sbits;
    }
    tail = _mm256_load_pd(tbuf);
    sbits = _mm256_load_si256(reinterpret_cast<const __m256i*>(sbuf));
  }
};

static inline STANLI_AVX2_SECTION double hsum256(__m256d v) noexcept {
  const __m128d lo = _mm256_castpd256_pd128(v);
  const __m128d hi = _mm256_extractf128_pd(v, 1);
  const __m128d sum2 = _mm_add_pd(lo, hi);
  const __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
  return _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));
}

static inline STANLI_AVX2_SECTION double exp_tab_scalar_avx2(
    double x) noexcept {
  if (std::fabs(x) <= veclift::math_tables::kExpTabMaxAbs) {
    alignas(32) double in4[4] = {x, 0.0, 0.0, 0.0};
    alignas(32) double out4[4];
    Avx2F64x4Ops ops;
    _mm256_store_pd(out4,
                    veclift::math_formulas::exp_tab(ops, _mm256_load_pd(in4)));
    return out4[0];
  }
  return std::exp(x);
}

STANLI_AVX2_SECTION void exp_tab_vec(const double* in, double* out,
                                     size_t n) noexcept {
  const __m256d max_abs = _mm256_set1_pd(veclift::math_tables::kExpTabMaxAbs);
  const __m256d abs_mask =
      _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  const __m256d zero = _mm256_setzero_pd();
  Avx2F64x4Ops ops;
  int tail = 0;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d x = _mm256_loadu_pd(in + i);
    const __m256d ax = _mm256_and_pd(x, abs_mask);
    const __m256d ok = _mm256_cmp_pd(ax, max_abs, _CMP_LE_OQ);
    const int mask = _mm256_movemask_pd(ok);
    tail |= (mask != 0xF) ? 1 : 0;
    const __m256d safe = _mm256_blendv_pd(zero, x, ok);
    _mm256_storeu_pd(out + i, veclift::math_formulas::exp_tab(ops, safe));
  }
  for (; i < n; ++i) out[i] = exp_tab_scalar_avx2(in[i]);
  if (tail) {
    for (size_t j = 0; j < n; ++j)
      if (!(std::fabs(in[j]) <= veclift::math_tables::kExpTabMaxAbs))
        out[j] = std::exp(in[j]);
  }
}

static inline STANLI_AVX2_SECTION __m256d avx2_madd(__m256d a, __m256d b,
                                                    __m256d c) noexcept {
  return _mm256_add_pd(_mm256_mul_pd(a, b), c);
}

static inline STANLI_AVX2_SECTION __m256d avx2_fnmadd(__m256d a, __m256d b,
                                                      __m256d c) noexcept {
  return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
}

STANLI_AVX2_SECTION double gp_sq_dist(const double* a, const double* b,
                                      int64_t d) noexcept {
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  int64_t k = 0;
  for (; k + 8 <= d; k += 8) {
    const __m256d d0 =
        _mm256_sub_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k));
    const __m256d d1 =
        _mm256_sub_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4));
    acc0 = avx2_madd(d0, d0, acc0);
    acc1 = avx2_madd(d1, d1, acc1);
  }
  for (; k + 4 <= d; k += 4) {
    const __m256d d0 =
        _mm256_sub_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k));
    acc0 = avx2_madd(d0, d0, acc0);
  }
  double sum = hsum256(_mm256_add_pd(acc0, acc1));
  for (; k < d; ++k) {
    const double diff = a[k] - b[k];
    sum += diff * diff;
  }
  return sum;
}

STANLI_AVX2_SECTION void gp_iso_eval_arg(int kind, size_t pairs, double s,
                                         const double* src,
                                         double* arg) noexcept {
  const __m256d sv = _mm256_set1_pd(kind >= 2 ? -s : s);
  size_t p = 0;
  for (; p + 4 <= pairs; p += 4) {
    _mm256_storeu_pd(arg + p, _mm256_mul_pd(_mm256_loadu_pd(src + p), sv));
  }
  const double sc = kind >= 2 ? -s : s;
  for (; p < pairs; ++p) arg[p] = src[p] * sc;
}

static inline STANLI_AVX2_SECTION void store_c_col4(double* c, __m256d v,
                                                    __m256d al, __m256d bt,
                                                    bool beta_zero) noexcept {
  if (beta_zero) {
    _mm256_storeu_pd(c, _mm256_mul_pd(al, v));
  } else {
    _mm256_storeu_pd(c,
                     avx2_madd(al, v, _mm256_mul_pd(bt, _mm256_loadu_pd(c))));
  }
}

static inline STANLI_AVX2_SECTION void gemm_col_block_8x4(
    int64_t k, const double* a, int64_t lda, const double* b, int64_t bk,
    int64_t bn, double* c, int64_t ldc, __m256d al, __m256d bt,
    bool beta_zero) noexcept {
  __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
  __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
  __m256d c02 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
  __m256d c03 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
  for (int64_t p = 0; p < k; ++p) {
    const double* ap = a + p * lda;
    const __m256d a0 = _mm256_loadu_pd(ap);
    const __m256d a1 = _mm256_loadu_pd(ap + 4);
    const double* bp = b + p * bk;
    const __m256d b0 = _mm256_set1_pd(bp[0]);
    const __m256d b1 = _mm256_set1_pd(bp[bn]);
    const __m256d b2 = _mm256_set1_pd(bp[2 * bn]);
    const __m256d b3 = _mm256_set1_pd(bp[3 * bn]);
    c00 = avx2_madd(a0, b0, c00);
    c10 = avx2_madd(a1, b0, c10);
    c01 = avx2_madd(a0, b1, c01);
    c11 = avx2_madd(a1, b1, c11);
    c02 = avx2_madd(a0, b2, c02);
    c12 = avx2_madd(a1, b2, c12);
    c03 = avx2_madd(a0, b3, c03);
    c13 = avx2_madd(a1, b3, c13);
  }
  store_c_col4(c, c00, al, bt, beta_zero);
  store_c_col4(c + 4, c10, al, bt, beta_zero);
  store_c_col4(c + ldc, c01, al, bt, beta_zero);
  store_c_col4(c + ldc + 4, c11, al, bt, beta_zero);
  store_c_col4(c + 2 * ldc, c02, al, bt, beta_zero);
  store_c_col4(c + 2 * ldc + 4, c12, al, bt, beta_zero);
  store_c_col4(c + 3 * ldc, c03, al, bt, beta_zero);
  store_c_col4(c + 3 * ldc + 4, c13, al, bt, beta_zero);
}

static inline STANLI_AVX2_SECTION void gemm_col_block_4x4(
    int64_t k, const double* a, int64_t lda, const double* b, int64_t bk,
    int64_t bn, double* c, int64_t ldc, __m256d al, __m256d bt,
    bool beta_zero) noexcept {
  __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
  __m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
  for (int64_t p = 0; p < k; ++p) {
    const __m256d a0 = _mm256_loadu_pd(a + p * lda);
    const double* bp = b + p * bk;
    c0 = avx2_madd(a0, _mm256_set1_pd(bp[0]), c0);
    c1 = avx2_madd(a0, _mm256_set1_pd(bp[bn]), c1);
    c2 = avx2_madd(a0, _mm256_set1_pd(bp[2 * bn]), c2);
    c3 = avx2_madd(a0, _mm256_set1_pd(bp[3 * bn]), c3);
  }
  store_c_col4(c, c0, al, bt, beta_zero);
  store_c_col4(c + ldc, c1, al, bt, beta_zero);
  store_c_col4(c + 2 * ldc, c2, al, bt, beta_zero);
  store_c_col4(c + 3 * ldc, c3, al, bt, beta_zero);
}

STANLI_AVX2_SECTION void dgemm_into(double* out, int64_t m, int64_t n,
                                    int64_t k, const double* a, int64_t lda,
                                    bool trans_a, const double* b, int64_t ldb,
                                    bool trans_b, double alpha,
                                    double beta) noexcept {
  const bool beta_zero = (beta == 0.0);
  const __m256d al = _mm256_set1_pd(alpha);
  const __m256d bt = _mm256_set1_pd(beta);
  const int64_t bk = trans_b ? ldb : 1;
  const int64_t bn = trans_b ? 1 : ldb;

  // For trans_a, pack 8-row panels of A^T into contiguous column-major strips
  // so the inner loop reuses the exact same 8x4/4x4 AVX2 micro-kernels.
  alignas(32) double a_pack[8 * 256];
  int64_t i = 0;
  for (; i + 8 <= m; i += 8) {
    for (int64_t p0 = 0; p0 < k; p0 += 256) {
      const int64_t pk = std::min<int64_t>(256, k - p0);
      const double* ap = a + (trans_a ? (i * lda + p0) : (p0 * lda + i));
      int64_t plda = lda;
      if (trans_a) {
        for (int64_t p = 0; p < pk; ++p)
          for (int r = 0; r < 8; ++r) a_pack[p * 8 + r] = ap[r * lda + p];
        ap = a_pack;
        plda = 8;
      }
      const bool b0 = beta_zero && (p0 == 0);
      const __m256d bt_step = p0 == 0 ? bt : _mm256_set1_pd(1.0);
      int64_t j = 0;
      for (; j + 4 <= n; j += 4) {
        const double* bp = b + (trans_b ? (p0 * ldb + j) : (j * ldb + p0));
        gemm_col_block_8x4(pk, ap, plda, bp, bk, bn, out + j * m + i, m, al,
                           bt_step, b0);
      }
      for (; j < n; ++j) {
        __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
        const double* bp = b + (trans_b ? (p0 * ldb + j) : (j * ldb + p0));
        for (int64_t p = 0; p < pk; ++p) {
          const __m256d bv = _mm256_set1_pd(bp[p * bk]);
          c0 = avx2_madd(_mm256_loadu_pd(ap + p * plda), bv, c0);
          c1 = avx2_madd(_mm256_loadu_pd(ap + p * plda + 4), bv, c1);
        }
        store_c_col4(out + j * m + i, c0, al, bt_step, b0);
        store_c_col4(out + j * m + i + 4, c1, al, bt_step, b0);
      }
    }
  }
  for (; i + 4 <= m; i += 4) {
    for (int64_t p0 = 0; p0 < k; p0 += 256) {
      const int64_t pk = std::min<int64_t>(256, k - p0);
      const double* ap = a + (trans_a ? (i * lda + p0) : (p0 * lda + i));
      int64_t plda = lda;
      if (trans_a) {
        for (int64_t p = 0; p < pk; ++p)
          for (int r = 0; r < 4; ++r) a_pack[p * 4 + r] = ap[r * lda + p];
        ap = a_pack;
        plda = 4;
      }
      const bool b0 = beta_zero && (p0 == 0);
      const __m256d bt_step = p0 == 0 ? bt : _mm256_set1_pd(1.0);
      int64_t j = 0;
      for (; j + 4 <= n; j += 4) {
        const double* bp = b + (trans_b ? (p0 * ldb + j) : (j * ldb + p0));
        gemm_col_block_4x4(pk, ap, plda, bp, bk, bn, out + j * m + i, m, al,
                           bt_step, b0);
      }
      for (; j < n; ++j) {
        __m256d c0 = _mm256_setzero_pd();
        const double* bp = b + (trans_b ? (p0 * ldb + j) : (j * ldb + p0));
        for (int64_t p = 0; p < pk; ++p)
          c0 = avx2_madd(_mm256_loadu_pd(ap + p * plda),
                         _mm256_set1_pd(bp[p * bk]), c0);
        store_c_col4(out + j * m + i, c0, al, bt_step, b0);
      }
    }
  }
  for (; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      double s = 0.0;
      const double* bp = b + (trans_b ? j : j * ldb);
      if (trans_a) {
        const double* ap = a + i * lda;
        if (!trans_b) {
          __m256d acc = _mm256_setzero_pd();
          int64_t p = 0;
          for (; p + 4 <= k; p += 4)
            acc = avx2_madd(_mm256_loadu_pd(ap + p), _mm256_loadu_pd(bp + p),
                            acc);
          s = hsum256(acc);
          for (; p < k; ++p) s += ap[p] * bp[p];
        } else {
          for (int64_t p = 0; p < k; ++p) s += ap[p] * bp[p * bk];
        }
      } else {
        for (int64_t p = 0; p < k; ++p) s += a[p * lda + i] * bp[p * bk];
      }
      double& dst = out[j * m + i];
      dst = beta_zero ? (alpha * s) : (alpha * s + beta * dst);
    }
  }
}

STANLI_AVX2_SECTION void dgemv_into(double* out, int64_t m, int64_t k,
                                    const double* a, int64_t lda, bool trans_a,
                                    const double* b, double alpha) noexcept {
  if (!trans_a) {
    for (int64_t j = 0; j < k; ++j) {
      const double bj = alpha * b[j];
      const __m256d bv = _mm256_set1_pd(bj);
      const double* col = a + j * lda;
      int64_t i = 0;
      for (; i + 4 <= m; i += 4) {
        _mm256_storeu_pd(out + i, avx2_madd(_mm256_loadu_pd(col + i), bv,
                                            _mm256_loadu_pd(out + i)));
      }
      for (; i < m; ++i) out[i] += col[i] * bj;
    }
    return;
  }
  for (int64_t i = 0; i < m; ++i) {
    const double* col = a + i * lda;
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int64_t p = 0;
    for (; p + 8 <= k; p += 8) {
      acc0 = avx2_madd(_mm256_loadu_pd(col + p), _mm256_loadu_pd(b + p), acc0);
      acc1 = avx2_madd(_mm256_loadu_pd(col + p + 4), _mm256_loadu_pd(b + p + 4),
                       acc1);
    }
    for (; p + 4 <= k; p += 4) {
      acc0 = avx2_madd(_mm256_loadu_pd(col + p), _mm256_loadu_pd(b + p), acc0);
    }
    double s = hsum256(_mm256_add_pd(acc0, acc1));
    for (; p < k; ++p) s += col[p] * b[p];
    out[i] += alpha * s;
  }
}

STANLI_AVX2_SECTION bool cholesky_lower_inplace(double* a, int64_t n) noexcept {
  double max_diag = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double d = a[j + j * n];
    if (!std::isfinite(d) || d <= 0.0) return false;
    max_diag = std::max(max_diag, d);
  }
  // Fall back to Eigen LLT on ill-conditioned or near-singular pivots so
  // adjoint amplification and borderline PD rejection match Stan Math.
  const double min_pivot = 1e-4 * max_diag;
  for (int64_t j = 0; j < n; ++j) {
    double s = a[j + j * n];
    for (int64_t k = 0; k < j; ++k) {
      const double ljk = a[j + k * n];
      s -= ljk * ljk;
    }
    if (!std::isfinite(s) || !(s > 0.0) || !(s >= min_pivot)) return false;
    const double ljj = std::sqrt(s);
    a[j + j * n] = ljj;
    double* col_j = a + j * n;
    // Update rows i = j+1..n-1 using 4-wide AVX2 column AXPY.
    for (int64_t k = 0; k < j; ++k) {
      const __m256d ljk = _mm256_set1_pd(a[j + k * n]);
      const double* col_k = a + k * n;
      int64_t i = j + 1;
      for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(col_j + i, avx2_fnmadd(_mm256_loadu_pd(col_k + i), ljk,
                                                _mm256_loadu_pd(col_j + i)));
      }
      for (; i < n; ++i) col_j[i] -= col_k[i] * a[j + k * n];
    }
    if (std::fabs(ljj) >= 0x1.0p-500 && std::fabs(ljj) <= 0x1.0p500) {
      const double inv = 1.0 / ljj;
      const __m256d invv = _mm256_set1_pd(inv);
      int64_t i = j + 1;
      for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(col_j + i,
                         _mm256_mul_pd(_mm256_loadu_pd(col_j + i), invv));
      }
      for (; i < n; ++i) col_j[i] /= ljj;
    } else {
      for (int64_t i = j + 1; i < n; ++i) col_j[i] /= ljj;
    }
    for (int64_t i = 0; i < j; ++i) col_j[i] = 0.0;
  }
  return true;
}

}  // namespace avx2
}  // namespace stanli

#endif  // STANLI_AVX2_DISPATCH_ACTIVE
