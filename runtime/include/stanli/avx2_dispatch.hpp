// Selective runtime AVX2 dispatch (non-FMA) for hot dense linear algebra and GP
// kernels on x86-64 GCC/Clang (Linux and Windows MinGW).
//
// Keeps the rest of the runtime 100% baseline x86-64 (SSE2) compatible for
// pre-2013 CPUs and small-matrix code. Every AVX2 instruction lives in
// runtime/kernels/avx2_dispatch_kernels.cpp inside namespace stanli::avx2.
// Non-FMA preserves IEEE mul+add rounding parity with baseline SSE2 Eigen.
// Honors STANLI_DISABLE_AVX2=1 for testing/fallback. No-op on ARM64, WASM,
// MSVC, and CRAN source builds.
#ifndef STANLI_AVX2_DISPATCH_HPP
#define STANLI_AVX2_DISPATCH_HPP

#include <cstddef>
#include <cstdint>

#if defined(STANLI_HAS_AVX2_DISPATCH) &&                                     \
    (defined(__x86_64__) || defined(_M_X64)) &&                              \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#define STANLI_AVX2_DISPATCH_ACTIVE 1
#include <atomic>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#endif

namespace stanli {
namespace avx2 {

#ifdef STANLI_AVX2_DISPATCH_ACTIVE

inline bool detect_avx2_env() noexcept {
  const char* dis = std::getenv("STANLI_DISABLE_AVX2");
  if (dis && dis[0] != '\0' && std::strcmp(dis, "0") != 0) return false;
  const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf < 7) return false;
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  __cpuid(1, eax, ebx, ecx, edx);
  const bool osxsave = ((ecx >> 27) & 1u) != 0;
  const bool avx_cpu = ((ecx >> 28) & 1u) != 0;
  if (!osxsave || !avx_cpu) return false;
  uint32_t lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 0x06u) != 0x06u) return false;
  __cpuid_count(7, 0, eax, ebx, ecx, edx);
  return ((ebx >> 5) & 1u) != 0;
}

inline bool available() noexcept {
  // 0 = uninitialized, 1 = disabled/unsupported, 2 = enabled.
  static std::atomic<int> state{0};
  int s = state.load(std::memory_order_acquire);
  if (s == 0) {
    s = detect_avx2_env() ? 2 : 1;
    state.store(s, std::memory_order_release);
  }
  return s == 2;
}

// Vectorized table-driven exp matching block_math::exp_tab_vec (<= 1 ULP).
void exp_tab_vec(const double* in, double* out, size_t n) noexcept;

// Pairwise squared Euclidean distance sum_{k=0}^{d-1} (a[k] - b[k])^2.
double gp_sq_dist(const double* a, const double* b, int64_t d) noexcept;

// Scales isotropic GP pair distances/d2 into exp() arguments.
// kind: 0 = exp_quad (d2 * s), 1 = exponential (dist * s),
//       2/3 = matern32/matern52 (-(s * dist)).
void gp_iso_eval_arg(int kind, size_t pairs, double s, const double* src,
                     double* arg) noexcept;

// Column-major dense GEMM: out = beta * out + alpha * op(a) * op(b).
// Caller guarantees non-overlapping output and valid dimensions.
void dgemm_into(double* out, int64_t m, int64_t n, int64_t k, const double* a,
                int64_t lda, bool trans_a, const double* b, int64_t ldb,
                bool trans_b, double alpha, double beta) noexcept;

// Column-major dense GEMV: out += alpha * op(a) * b (contiguous b, out).
void dgemv_into(double* out, int64_t m, int64_t k, const double* a, int64_t lda,
                bool trans_a, const double* b, double alpha) noexcept;

// Lower Cholesky factorization A = L * L^T in place on column-major n x n A.
// Zeroes strict upper triangle on success; returns false on non-finite or <= 0
// pivot so callers fall back cleanly to Eigen for error reporting.
bool cholesky_lower_inplace(double* a, int64_t n) noexcept;

#else

inline constexpr bool available() noexcept { return false; }

#endif  // STANLI_AVX2_DISPATCH_ACTIVE

// Linkable query reflecting whether the compiled runtime library uses AVX2
// dispatch (unlike available(), which depends on TU-private compile flags).
bool runtime_available() noexcept;

}  // namespace avx2
}  // namespace stanli

#endif  // STANLI_AVX2_DISPATCH_HPP
