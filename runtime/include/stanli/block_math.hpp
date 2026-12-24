// Shared 64-lane block transcendental math built on block_math_prim.hpp.
//
// Out-of-line declarations implemented in runtime/src/block_math.cpp (compiled
// with -fno-trapping-math and baseline ISA flags). This header includes no
// Eigen, Boost, TBB, SUNDIALS, Stan Math, optable.hpp, or jit_tier1.hpp.
#ifndef STANLI_BLOCK_MATH_HPP
#define STANLI_BLOCK_MATH_HPP

#include <stanli/block_math_prim.hpp>
#include <stanli/block_math_special.hpp>

#include <cstdint>

// Select branch-free polynomials (block_math_prim.hpp) on WASM SIMD128 and
// baseline x86-64 SSE2, or Eigen's packet functions on NEON and AVX2 builds.
#if defined(__wasm_simd128__) || (defined(__x86_64__) && !defined(__AVX2__))
#define STANLI_BLOCK_POLY 1
#else
#define STANLI_BLOCK_POLY 0
#endif

namespace stanli {
namespace block_math {

// lgamma(k) for k = 1..kLgammaIntTableN - 1 as stan::math::lgamma computes it
// (table[0] = +inf), initialized once out of line.
const double* stan_lgamma_int_table() noexcept;

// Canonical 64-lane block transcendental helpers. Every helper is safe for
// in-place and shifted overlap.
void block_log(const double* in, double* out, int nb) noexcept;
void block_exp(const double* in, double* out, int nb) noexcept;
void block_log1p_unchecked(const double* in, double* out, int nb) noexcept;
void block_log1m_unchecked(const double* in, double* out, int nb) noexcept;
void block_pow(const double* a, const double* b, double* out, int nb) noexcept;
void block_expm1(const double* in, double* out, int nb) noexcept;
void block_sinh(const double* in, double* out, int nb) noexcept;
void block_cosh(const double* in, double* out, int nb) noexcept;
void block_tanh(const double* in, double* out, int nb) noexcept;
void block_tanh_slope(const double* in, double* out, int nb) noexcept;
void block_lgamma(const double* in, double* out, int nb) noexcept;
void block_lbeta(const double* a, const double* b, double* out,
                 int nb) noexcept;
void block_digamma(const double* in, double* out, int nb) noexcept;
void block_log1p_exp(const double* in, double* out, int nb) noexcept;
void block_inv_logit(const double* in, double* out, int nb) noexcept;
void block_erfc(const double* in, double* out, int nb) noexcept;
void block_erfc_slope(const double* in, double* out, int nb) noexcept;
void block_sin(const double* in, double* out, int nb) noexcept;
void block_cos(const double* in, double* out, int nb) noexcept;
void block_cos_slope(const double* in, double* out, int nb) noexcept;
void block_tan(const double* in, double* out, int nb) noexcept;
void block_atan(const double* in, double* out, int nb) noexcept;
void block_asin(const double* in, double* out, int nb) noexcept;
void block_acos(const double* in, double* out, int nb) noexcept;
void block_atan2(const double* a, const double* b, double* out,
                 int nb) noexcept;
void block_erf(const double* in, double* out, int nb) noexcept;
void block_erf_slope(const double* in, double* out, int nb) noexcept;
void block_log_sum_exp(const double* a, const double* b, double* out,
                       int nb) noexcept;
void block_log_diff_exp(const double* a, const double* b, double* out,
                        int nb) noexcept;
void block_multiply_log(const double* a, const double* b, double* out,
                        int nb) noexcept;
void block_log_mix(const double* th, const double* l1, const double* l2,
                   double* out, int nb) noexcept;
void block_logit(const double* in, double* out, int nb) noexcept;
void block_hypot(const double* a, const double* b, double* out,
                 int nb) noexcept;
void block_phi(const double* in, double* out, int nb) noexcept;
void block_inv_phi(const double* in, double* out, int nb) noexcept;

// exp and log1p over a span of any length whose element bits depend only on
// in[i] (every element takes the same vector path). in and out may be the same
// buffer, but must not overlap otherwise.
void exp_span(const double* in, double* out, int64_t n) noexcept;
void log1p_span(const double* in, double* out, int64_t n) noexcept;

}  // namespace block_math
}  // namespace stanli

#endif
