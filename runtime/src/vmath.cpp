// exp and log after the scalar math/scalar/ha/exp.c and log.c of ARM
// Optimized Routines (Szabolcs Nagy's algorithms, also in glibc 2.28 and
// later; MIT licence, see vmath_tables.hpp). Each function is written once
// over a set of operations (vmath_kernels.inc) and compiled at 1 lane, with
// NEON or SSE2 at 2 lanes, and on x86-64 CPUs with AVX2 at 4. Every form gives
// the same bits: the packet paths below compute
// what AOR's scalar code computes, lane by lane, and test_vmath checks it.
//
// No product is fused into a later add. Every multiply and add is its own
// function, so clang's default contraction, which works within one
// expression, has nothing to fuse; and CMake compiles this file with
// -ffp-contract=off for compilers that fuse across statements, such as GCC.
// test_vmath's known-answer hash changes if a compiler fuses anyway.
#include <stanli/vmath.hpp>

#include "vmath_tables.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// STANLI_VMATH_NO_SIMD builds only the 1-lane form, as on targets without
// NEON or SSE2 (WebAssembly among them), so that the tests can run it.
#if !defined(STANLI_VMATH_NO_SIMD) && defined(__aarch64__) && \
    defined(__ARM_NEON)
#define STANLI_VMATH_NEON 1
#include <arm_neon.h>
#elif !defined(STANLI_VMATH_NO_SIMD) && defined(__x86_64__)
#define STANLI_VMATH_SSE2 1
#include <immintrin.h>
#endif

// The rare paths stay out of line, so that the hot loop keeps its constants
// in registers.
#define STANLI_VMATH_COLD __attribute__((noinline))

namespace stanli::vmath {
namespace {

using namespace tables;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

uint64_t as_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
double as_double(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// ---- operations ------------------------------------------------------------
// mul_add(a, b, c) is a * b + c with two roundings.
struct S1 {
  using P = double;
  using U = uint64_t;
  using M = bool;
  static P set(double v) { return v; }
  static U setu(uint64_t v) { return v; }
  static P load(const double* p) { return *p; }
  static void store(double* p, P v) { *p = v; }
  static P add(P a, P b) { return a + b; }
  static P sub(P a, P b) { return a - b; }
  static P mul(P a, P b) { return a * b; }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) { return std::fabs(a); }
  static U asU(P a) { return as_bits(a); }
  static P asP(U a) { return as_double(a); }
  static U addu(U a, U b) { return a + b; }
  static U subu(U a, U b) { return a - b; }
  static U andu(U a, U b) { return a & b; }
  static U oru(U a, U b) { return a | b; }
  static U xoru(U a, U b) { return a ^ b; }
  template <int K>
  static U shr(U a) {
    return a >> K;
  }
  template <int K>
  static U shl(U a) {
    return a << K;
  }
  static M lt(P a, P b) { return a < b; }
  static M le(P a, P b) { return a <= b; }
  static M eq(P a, P b) { return a == b; }
  static M ngt(P a, P b) { return !(a > b); }
  static M both(M a, M b) { return a && b; }
  static P sel(M m, P a, P b) { return m ? a : b; }
  static bool all(M m) { return m; }
  static bool any(M m) { return m; }
  // a = base[2 i], b = base[2 i + 1], for i < 128.
  static void pair(const double* base, U i, P& a, P& b) {
    a = base[2 * i];
    b = base[2 * i + 1];
  }
};

#if defined(STANLI_VMATH_NEON)
struct V2 {
  static constexpr int W = 2;
  using P = float64x2_t;
  using U = uint64x2_t;
  using M = uint64x2_t;
  static P set(double v) { return vdupq_n_f64(v); }
  static U setu(uint64_t v) { return vdupq_n_u64(v); }
  static P load(const double* p) { return vld1q_f64(p); }
  static void store(double* p, P v) { vst1q_f64(p, v); }
  static P add(P a, P b) { return vaddq_f64(a, b); }
  static P sub(P a, P b) { return vsubq_f64(a, b); }
  static P mul(P a, P b) { return vmulq_f64(a, b); }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) { return vabsq_f64(a); }
  static U asU(P a) { return vreinterpretq_u64_f64(a); }
  static P asP(U a) { return vreinterpretq_f64_u64(a); }
  static U addu(U a, U b) { return vaddq_u64(a, b); }
  static U subu(U a, U b) { return vsubq_u64(a, b); }
  static U andu(U a, U b) { return vandq_u64(a, b); }
  static U oru(U a, U b) { return vorrq_u64(a, b); }
  static U xoru(U a, U b) { return veorq_u64(a, b); }
  template <int K>
  static U shr(U a) {
    return vshrq_n_u64(a, K);
  }
  template <int K>
  static U shl(U a) {
    return vshlq_n_u64(a, K);
  }
  static M lt(P a, P b) { return vcltq_f64(a, b); }
  static M le(P a, P b) { return vcleq_f64(a, b); }
  static M eq(P a, P b) { return vceqq_f64(a, b); }
  static M ngt(P a, P b) {
    return vreinterpretq_u64_u32(
        vmvnq_u32(vreinterpretq_u32_u64(vcgtq_f64(a, b))));
  }
  static M both(M a, M b) { return vandq_u64(a, b); }
  static P sel(M m, P a, P b) { return vbslq_f64(m, a, b); }
  static bool all(M m) {
    return vminvq_u32(vreinterpretq_u32_u64(m)) == 0xffffffffu;
  }
  static bool any(M m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0; }
  static void pair(const double* base, U i, P& a, P& b) {
    const float64x2_t l0 = vld1q_f64(base + 2 * vgetq_lane_u64(i, 0));
    const float64x2_t l1 = vld1q_f64(base + 2 * vgetq_lane_u64(i, 1));
    a = vzip1q_f64(l0, l1);
    b = vzip2q_f64(l0, l1);
  }
};
#elif defined(STANLI_VMATH_SSE2)
struct V2 {
  static constexpr int W = 2;
  using P = __m128d;
  using U = __m128i;
  using M = __m128d;
  static P set(double v) { return _mm_set1_pd(v); }
  static U setu(uint64_t v) { return _mm_set1_epi64x((long long)v); }
  static P load(const double* p) { return _mm_loadu_pd(p); }
  static void store(double* p, P v) { _mm_storeu_pd(p, v); }
  static P add(P a, P b) { return _mm_add_pd(a, b); }
  static P sub(P a, P b) { return _mm_sub_pd(a, b); }
  static P mul(P a, P b) { return _mm_mul_pd(a, b); }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) {
    return _mm_and_pd(a,
                      _mm_castsi128_pd(_mm_set1_epi64x(0x7fffffffffffffffll)));
  }
  static U asU(P a) { return _mm_castpd_si128(a); }
  static P asP(U a) { return _mm_castsi128_pd(a); }
  static U addu(U a, U b) { return _mm_add_epi64(a, b); }
  static U subu(U a, U b) { return _mm_sub_epi64(a, b); }
  static U andu(U a, U b) { return _mm_and_si128(a, b); }
  static U oru(U a, U b) { return _mm_or_si128(a, b); }
  static U xoru(U a, U b) { return _mm_xor_si128(a, b); }
  template <int K>
  static U shr(U a) {
    return _mm_srli_epi64(a, K);
  }
  template <int K>
  static U shl(U a) {
    return _mm_slli_epi64(a, K);
  }
  static M lt(P a, P b) { return _mm_cmplt_pd(a, b); }
  static M le(P a, P b) { return _mm_cmple_pd(a, b); }
  static M eq(P a, P b) { return _mm_cmpeq_pd(a, b); }
  static M ngt(P a, P b) { return _mm_cmpngt_pd(a, b); }
  static M both(M a, M b) { return _mm_and_pd(a, b); }
  static P sel(M m, P a, P b) {
    return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b));
  }
  static bool all(M m) { return _mm_movemask_pd(m) == 3; }
  static bool any(M m) { return _mm_movemask_pd(m) != 0; }
  static void pair(const double* base, U i, P& a, P& b) {
    const long long i0 = _mm_cvtsi128_si64(i);
    const long long i1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(i, i));
    const __m128d l0 = _mm_load_pd(base + 2 * i0);
    const __m128d l1 = _mm_load_pd(base + 2 * i1);
    a = _mm_unpacklo_pd(l0, l1);
    b = _mm_unpackhi_pd(l0, l1);
  }
};
#endif

// The kernels, for the operations above.
#define STANLI_VMATH_FN
#include "vmath_kernels.inc"
#undef STANLI_VMATH_FN

void exp_w1(const double* x, double* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = exp_one(x[i]);
}
void log_w1(const double* x, double* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = log_one(x[i]);
}

#if defined(STANLI_VMATH_NEON) || defined(STANLI_VMATH_SSE2)
constexpr bool kHave2 = true;
void exp_w2(const double* x, double* y, std::size_t n) {
  span<V2>(x, y, n, exp_packet<V2>, exp_one);
}
void log_w2(const double* x, double* y, std::size_t n) {
  span<V2>(x, y, n, log_packet<V2>, log_one);
}
#else
constexpr bool kHave2 = false;
void exp_w2(const double* x, double* y, std::size_t n) { exp_w1(x, y, n); }
void log_w2(const double* x, double* y, std::size_t n) { log_w1(x, y, n); }
#endif

}  // namespace

#if defined(STANLI_VMATH_SSE2)
// A second copy of the kernels at 4 lanes for CPUs with AVX2, which the span
// functions choose once per process. Every function of the copy carries the
// target attribute, and nothing else does, so no code that baseline callers
// reach uses AVX2. AVX2 does not include fused multiply-add, which is a
// separate CPU feature, so this copy gives the same bits as the others.
namespace avx2 {
namespace {

// On ELF the copy also has a section of its own, where
// tools/check_isa_baseline.py allows AVX instructions in the Linux library.
#if defined(__ELF__)
#define STANLI_VMATH_FN __attribute__((target("avx2"), section("stanli_avx2")))
#else
#define STANLI_VMATH_FN __attribute__((target("avx2")))
#endif

struct V4 {
  static constexpr int W = 4;
  using P = __m256d;
  using U = __m256i;
  using M = __m256d;
  STANLI_VMATH_FN static P set(double v) { return _mm256_set1_pd(v); }
  STANLI_VMATH_FN static U setu(uint64_t v) {
    return _mm256_set1_epi64x((long long)v);
  }
  STANLI_VMATH_FN static P load(const double* p) { return _mm256_loadu_pd(p); }
  STANLI_VMATH_FN static void store(double* p, P v) { _mm256_storeu_pd(p, v); }
  STANLI_VMATH_FN static P add(P a, P b) { return _mm256_add_pd(a, b); }
  STANLI_VMATH_FN static P sub(P a, P b) { return _mm256_sub_pd(a, b); }
  STANLI_VMATH_FN static P mul(P a, P b) { return _mm256_mul_pd(a, b); }
  STANLI_VMATH_FN static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  STANLI_VMATH_FN static P abs(P a) {
    return _mm256_and_pd(
        a, _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffll)));
  }
  STANLI_VMATH_FN static U asU(P a) { return _mm256_castpd_si256(a); }
  STANLI_VMATH_FN static P asP(U a) { return _mm256_castsi256_pd(a); }
  STANLI_VMATH_FN static U addu(U a, U b) { return _mm256_add_epi64(a, b); }
  STANLI_VMATH_FN static U subu(U a, U b) { return _mm256_sub_epi64(a, b); }
  STANLI_VMATH_FN static U andu(U a, U b) { return _mm256_and_si256(a, b); }
  STANLI_VMATH_FN static U oru(U a, U b) { return _mm256_or_si256(a, b); }
  STANLI_VMATH_FN static U xoru(U a, U b) { return _mm256_xor_si256(a, b); }
  template <int K>
  STANLI_VMATH_FN static U shr(U a) {
    return _mm256_srli_epi64(a, K);
  }
  template <int K>
  STANLI_VMATH_FN static U shl(U a) {
    return _mm256_slli_epi64(a, K);
  }
  STANLI_VMATH_FN static M lt(P a, P b) {
    return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
  }
  STANLI_VMATH_FN static M le(P a, P b) {
    return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
  }
  STANLI_VMATH_FN static M eq(P a, P b) {
    return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
  }
  STANLI_VMATH_FN static M ngt(P a, P b) {
    return _mm256_cmp_pd(a, b, _CMP_NGT_UQ);
  }
  STANLI_VMATH_FN static M both(M a, M b) { return _mm256_and_pd(a, b); }
  STANLI_VMATH_FN static P sel(M m, P a, P b) {
    return _mm256_blendv_pd(b, a, m);
  }
  STANLI_VMATH_FN static bool all(M m) { return _mm256_movemask_pd(m) == 15; }
  STANLI_VMATH_FN static bool any(M m) { return _mm256_movemask_pd(m) != 0; }
  // One 16-byte load per lane: faster than a gather on the CPUs measured.
  STANLI_VMATH_FN static void pair(const double* base, U i, P& a, P& b) {
    uint64_t k[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(k), i);
    const __m128d l0 = _mm_load_pd(base + 2 * k[0]);
    const __m128d l1 = _mm_load_pd(base + 2 * k[1]);
    const __m128d l2 = _mm_load_pd(base + 2 * k[2]);
    const __m128d l3 = _mm_load_pd(base + 2 * k[3]);
    const __m256d x = _mm256_insertf128_pd(_mm256_castpd128_pd256(l0), l2, 1);
    const __m256d y = _mm256_insertf128_pd(_mm256_castpd128_pd256(l1), l3, 1);
    a = _mm256_unpacklo_pd(x, y);
    b = _mm256_unpackhi_pd(x, y);
  }
};

#include "vmath_kernels.inc"

STANLI_VMATH_FN void exp_w4(const double* x, double* y, std::size_t n) {
  span<V4>(x, y, n, exp_packet<V4>, exp_one);
}
STANLI_VMATH_FN void log_w4(const double* x, double* y, std::size_t n) {
  span<V4>(x, y, n, log_packet<V4>, log_one);
}

#undef STANLI_VMATH_FN

}  // namespace
}  // namespace avx2

namespace {
// __builtin_cpu_supports also checks that the OS saves the AVX registers.
bool have_avx2() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2");
}
}  // namespace

int lanes() {
  static const int widest = have_avx2() ? 4 : 2;
  return widest;
}

void exp(const double* x, double* y, std::size_t n) {
  if (lanes() == 4)
    avx2::exp_w4(x, y, n);
  else
    exp_w2(x, y, n);
}
void log(const double* x, double* y, std::size_t n) {
  if (lanes() == 4)
    avx2::log_w4(x, y, n);
  else
    log_w2(x, y, n);
}
#else
int lanes() { return kHave2 ? 2 : 1; }

void exp(const double* x, double* y, std::size_t n) { exp_w2(x, y, n); }
void log(const double* x, double* y, std::size_t n) { log_w2(x, y, n); }
#endif

double exp(double x) { return exp_one(x); }
double log(double x) { return log_one(x); }

bool exp_lanes(int width, const double* x, double* y, std::size_t n) {
  if (width == 1)
    exp_w1(x, y, n);
  else if (width == 2 && kHave2)
    exp_w2(x, y, n);
#if defined(STANLI_VMATH_SSE2)
  else if (width == 4 && lanes() == 4)
    avx2::exp_w4(x, y, n);
#endif
  else
    return false;
  return true;
}

bool log_lanes(int width, const double* x, double* y, std::size_t n) {
  if (width == 1)
    log_w1(x, y, n);
  else if (width == 2 && kHave2)
    log_w2(x, y, n);
#if defined(STANLI_VMATH_SSE2)
  else if (width == 4 && lanes() == 4)
    avx2::log_w4(x, y, n);
#endif
  else
    return false;
  return true;
}

}  // namespace stanli::vmath
