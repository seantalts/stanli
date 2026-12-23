// Shared 64-lane block transcendental math built on block_math_prim.hpp.
//
// Single source of truth for stdlib_density.hpp, stdlib_core_emit.hpp, and
// stanlir_interp.cpp. Consumers that only need CompensatedSum,
// lgamma_int_table/lgamma_factorial, or branch-free polynomials (e.g.
// fused_glm_math.hpp, glm_kernels.cpp) should include
// <stanli/block_math_prim.hpp> to avoid pulling in Eigen/Stan Math headers.
// Keeps Stan Math includes narrow (no <stan/math.hpp> aggregate, no rev tape).
#ifndef STANLI_BLOCK_MATH_HPP
#define STANLI_BLOCK_MATH_HPP

#include <stanli/block_math_prim.hpp>
#include <stanli/block_math_special.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

namespace stanli {
namespace block_math {

namespace detail {

// UB-free pointer-range overlap test using std::less<const double*>.
inline bool buffers_overlap(const double* a, const double* b, int nb) noexcept {
  if (nb <= 0) return false;
  const std::less<const double*> lt{};
  return lt(a, b + nb) && lt(b, a + nb);
}

// Run a unary block helper safely over overlapping (in-place or shifted)
// buffers of arbitrary length nb by staging kB-lane chunks in memmove order.
template <typename Fn>
inline void run_unary_overlap(const double* in, double* out, int nb, Fn fn) {
  alignas(64) double saved[kB];
  const std::less<const double*> lt{};
  if (lt(in, out)) {
    for (int end = nb; end > 0;) {
      const int off = end > kB ? end - kB : 0;
      const int m = end - off;
      std::memcpy(saved, in + off, static_cast<size_t>(m) * sizeof(double));
      fn(saved, out + off, m);
      end = off;
    }
  } else {
    for (int off = 0; off < nb; off += kB) {
      const int m = (nb - off) < kB ? (nb - off) : kB;
      std::memcpy(saved, in + off, static_cast<size_t>(m) * sizeof(double));
      fn(saved, out + off, m);
    }
  }
}

// Run a binary block helper safely over overlapping buffers of arbitrary
// length nb by staging kB-lane chunks in memmove order. When out lies between
// a and b (opposing overlaps), stage the entire output in a temp buffer first.
template <typename Fn>
inline void run_binary_overlap(const double* a, const double* b, double* out,
                               int nb, Fn fn) {
  const std::less<const double*> lt{};
  const bool ov_a = buffers_overlap(a, out, nb);
  const bool ov_b = buffers_overlap(b, out, nb);
  const bool rev_a = ov_a && lt(a, out);
  const bool rev_b = ov_b && lt(b, out);
  const bool fwd_a = ov_a && lt(out, a);
  const bool fwd_b = ov_b && lt(out, b);
  if ((rev_a || rev_b) && (fwd_a || fwd_b)) {
    alignas(64) double stack_tmp[512];
    double* heap_tmp = nb > 512 ? new double[static_cast<size_t>(nb)] : nullptr;
    double* tmp = nb <= 512 ? stack_tmp : heap_tmp;
    fn(a, b, tmp, nb);
    std::memcpy(out, tmp, static_cast<size_t>(nb) * sizeof(double));
    delete[] heap_tmp;
    return;
  }
  alignas(64) double sa[kB];
  alignas(64) double sb[kB];
  const bool rev = rev_a || rev_b;
  if (rev) {
    for (int end = nb; end > 0;) {
      const int off = end > kB ? end - kB : 0;
      const int m = end - off;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, out + off, m);
      end = off;
    }
  } else {
    for (int off = 0; off < nb; off += kB) {
      const int m = (nb - off) < kB ? (nb - off) : kB;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, out + off, m);
    }
  }
}

inline bool try_dispatch_unary(
    const double* in, double* out, int nb,
    jit_tier1::BlockUnaryFn (*pick)(const jit_tier1::Kernels*)) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (const auto fp = pick(k)) {
        if (in != out && buffers_overlap(in, out, nb)) [[unlikely]] {
          run_unary_overlap(in, out, nb,
                            [fp](const double* s, double* d, int m) {
                              call_jit(fp, s, d, m);
                            });
        } else {
          call_jit(fp, in, out, nb);
        }
        return true;
      }
    }
  }
  return false;
}

inline bool try_dispatch_binary(
    const double* a, const double* b, double* out, int nb,
    jit_tier1::BlockBinaryFn (*pick)(const jit_tier1::Kernels*)) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (const auto fp = pick(k)) {
        if ((a != out && buffers_overlap(a, out, nb)) ||
            (b != out && buffers_overlap(b, out, nb))) [[unlikely]] {
          run_binary_overlap(a, b, out, nb,
                             [fp](const double* sa, const double* sb, double* d,
                                  int m) { call_jit(fp, sa, sb, d, m); });
        } else {
          call_jit(fp, a, b, out, nb);
        }
        return true;
      }
    }
  }
  return false;
}

STANLI_BLOCK_NOINLINE inline double stan_inv_logit_fallback(double x) noexcept {
  return stan::math::inv_logit(x);
}

STANLI_BLOCK_NOINLINE inline double stan_log1p_exp_fallback(double x) noexcept {
  return stan::math::log1p_exp(x);
}

STANLI_BLOCK_NOINLINE inline double stan_lgamma_fallback(double x) noexcept {
  return lgamma_fallback_scalar(x);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Canonical 64-lane block transcendental helpers (isolated out of arithmetic
// loops so surrounding STANLI_LANES loops auto-vectorize to NEON / AVX2 /
// WASM f64x2). Every unary helper is safe for in-place and shifted overlap.
// ---------------------------------------------------------------------------

// exp, log, log1p and log1m of a block's first nb lanes: Eigen's packet
// functions on NEON and AVX2 builds, and the branch-free polynomials of
// block_math_prim.hpp (STANLI_BLOCK_POLY) on WASM SIMD128, where Eigen 5.0.1
// has no packet math and its Array::exp/log fall back to scalar musl libm,
// and on the SSE2 baseline of x86-64. There, measured per element on an
// i9-13900K with GCC 13 (64-lane blocks), the polynomials take 2.0 ns for
// exp (Eigen's packet exp 3.0, glibc 3.2), 2.3 for log (glibc 3.9) and 3.8
// for log1p of [0, 1] (glibc 5.6); log1m stays with glibc there (see
// block_log1m_unchecked). The choice is the build's, so all engines take the
// same one.
#if defined(__wasm_simd128__) || (defined(__x86_64__) && !defined(__AVX2__))
#define STANLI_BLOCK_POLY 1
#else
#define STANLI_BLOCK_POLY 0
#endif

STANLI_BLOCK_NOINLINE inline void block_log(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_log);
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_log, in, out, nb);
      return;
    }
  }
#if STANLI_BLOCK_POLY
  constexpr double kMinNorm = 2.2250738585072014e-308;
  constexpr double kMaxNorm = 1.7976931348623157e+308;
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= kMinNorm) & (x <= kMaxNorm);
    special |= ok ? 0 : 1;
    out[i] = log_normal(ok ? x : 1.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= kMinNorm && x <= kMaxNorm)) out[i] = std::log(x);
    }
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).log();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log();
#endif
}

STANLI_BLOCK_NOINLINE inline void block_exp(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_exp);
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_exp, in, out, nb);
      return;
    }
  }
#if STANLI_BLOCK_POLY
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = std::fabs(x) <= 700.0;
    special |= ok ? 0 : 1;
    out[i] = exp_normal(ok ? x : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(std::fabs(x) <= 700.0)) out[i] = std::exp(x);
    }
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
#endif
}

// Unchecked (noexcept) 64-lane log1p for FOR_BLOCK SIMD lowering.
STANLI_BLOCK_NOINLINE inline void block_log1p_unchecked(const double* in,
                                                        double* out,
                                                        int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_log1p_unchecked);
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_log1p_unchecked, in, out, nb);
      return;
    }
  }
#if STANLI_BLOCK_POLY
  // log1p_unit covers [0, 1], the range of log1p(exp(-|z|)) in the logit
  // densities. A block with a lane outside it computes each lane once, by
  // log1p_unit or libm: running the vector polynomial over every lane and
  // libm again over the others costs 7.0 ns an element on x86-64 where
  // libm alone takes 5.3 (inputs e^U(-4, 4)).
  int special = 0;
  for (int i = 0; i < nb; ++i) {
    const double u = in[i];
    special |= ((u >= 0.0) & (u <= 1.0)) ? 0 : 1;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double u = in[i];
      out[i] = !(u >= 0.0 && u <= 1.0) ? std::log1p(u)
               : u == 0.0              ? u
                                       : log1p_unit(u);
    }
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double u = in[i];
    const double r = log1p_unit(u);
    out[i] = (u == 0.0) ? u : r;
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
#endif
}

// Checked log1p: Stan Math's log1p throws for x < -1. When a lane is below,
// raise on the first invalid lane before writing any output (safe even when
// in and out overlap).
STANLI_BLOCK_NOINLINE inline void block_log1p(const double* in, double* out,
                                              int nb) {
  bool below = false;
  for (int i = 0; i < nb; ++i) below |= (in[i] < -1.0);
  if (below) {
    for (int i = 0; i < nb; ++i) {
      if (in[i] < -1.0) (void)stan::math::log1p(in[i]);
    }
    return;
  }
  block_log1p_unchecked(in, out, nb);
}

// Unchecked (noexcept) 64-lane log1m for FOR_BLOCK SIMD lowering (used only
// when kMayThrow is cleared).
STANLI_BLOCK_NOINLINE inline void block_log1m_unchecked(const double* in,
                                                        double* out,
                                                        int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_log1m_unchecked;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_log1m_unchecked);
    return;
  }
#if defined(__wasm_simd128__)
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= -1.0) & (x < 1.0);
    special |= ok ? 0 : 1;
    const double xs = ok ? x : 0.0;
    const bool use_log = xs > 0.25;
    const double r_small = log1p_unit(use_log ? 0.0 : -xs);
    const double u1 = use_log ? (1.0 - xs) : 1.0;
    const double c = use_log ? ((1.0 - u1) - xs) : 0.0;
    const double r_large = log_normal(u1) + c / u1;
    const double r = use_log ? r_large : r_small;
    out[i] = (x == 0.0) ? -x : r;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= -1.0 && x < 1.0)) out[i] = std::log1p(-x);
    }
  }
#elif STANLI_BLOCK_POLY
  // The polynomial evaluates both of its arms (log1p_unit and log_normal with
  // a division) in every lane: on x86-64 that takes 6.8 ns an element where
  // glibc's log1p takes 5.7 (x = inv_logit(U(-4, 4))).
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(-in[i]);
#else
  alignas(64) double neg[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    STANLI_LANES
    for (int i = 0; i < m; ++i) neg[i] = -in[off + i];
    if (m == kB) {
      Eigen::Map<Eigen::Array<double, kB, 1> > y(out + off);
      y = Eigen::Map<const Eigen::Array<double, kB, 1> >(neg).log1p();
    } else {
      Eigen::Map<Eigen::ArrayXd> y(out + off, m);
      y = Eigen::Map<const Eigen::ArrayXd>(neg, m).log1p();
    }
  }
#endif
}

// Checked log1m: Stan Math's log1m throws for x > 1. When a lane is above,
// raise on the first invalid lane before writing any output (safe even when
// in and out overlap).
STANLI_BLOCK_NOINLINE inline void block_log1m(const double* in, double* out,
                                              int nb) {
  bool above = false;
  for (int i = 0; i < nb; ++i) above |= (in[i] > 1.0);
  if (above) {
    for (int i = 0; i < nb; ++i) {
      if (in[i] > 1.0) (void)stan::math::log1m(in[i]);
    }
    return;
  }
  block_log1m_unchecked(in, out, nb);
}

// Two-pass 64-lane pow(a, b) for positive normal finite a and
// |b * log(a)| <= 700 (<= 1 ULP). Enabled on FMA targets (ARM64 NEON and
// x86-64 AVX2+FMA) where it beats libm std::pow; non-FMA baseline x86-64 SSE2
// keeps std::pow where glibc asm is faster.
STANLI_BLOCK_NOINLINE inline void block_pow(const double* a, const double* b,
                                            double* out, int nb) noexcept {
  if (detail::try_dispatch_binary(
          a, b, out, nb,
          [](const jit_tier1::Kernels* k) { return k->block_pow; }))
    return;
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_pow);
    return;
  }
#if defined(__aarch64__) || defined(_M_ARM64) || \
    (defined(__AVX2__) && defined(__FMA__))
  alignas(64) double ph[kB];
  alignas(64) double pl[kB];
  alignas(64) uint8_t bad[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* xa = a + off;
    const double* xb = b + off;
    double* y = out + off;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = xa[i];
      const double e = xb[i];
      const bool x_ok =
          (x >= kMinNorm) & (x <= kMaxNorm) & (std::fabs(x - 1.0) >= 0x1.0p-7);
      const Dd la = log_dd_pow_lane(x_ok ? x : 1.0);
      Dd prod = two_prod(e, la.hi);
      prod.lo += e * la.lo;
      prod = quick_two_sum(prod.hi, prod.lo);
      const bool ok = x_ok & (std::fabs(prod.hi) <= 700.0);
      special |= ok ? 0 : 1;
      bad[i] = ok ? 0 : 1;
      ph[i] = ok ? prod.hi : 0.0;
      pl[i] = ok ? prod.lo : 0.0;
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) y[i] = exp_dd_pow_lane(ph[i], pl[i]);
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        if (bad[i]) y[i] = std::pow(xa[i], xb[i]);
      }
    }
  }
#else
  for (int i = 0; i < nb; ++i) out[i] = std::pow(a[i], b[i]);
#endif
}

// 64-lane expm1(x) (<= 1 ULP): region-dispatched between expm1_tiny_lane
// (|x| < 1/16) and expm1_tab_lane (1/16 <= |x| <= 700), exact std::expm1
// fallback outside.
STANLI_BLOCK_NOINLINE inline void block_expm1(const double* in, double* out,
                                              int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_expm1;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_expm1);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int tiny = 0, mid = 0, other = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      const bool ok = a <= kExpTabMaxAbs;
      const bool t = a < kExpm1TinyMax;
      tiny |= t ? 1 : 0;
      mid |= (ok && !t) ? 1 : 0;
      other |= ok ? 0 : 1;
    }
    if (!tiny && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = expm1_tab_lane(x[i]);
    } else if (!mid && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = expm1_tiny_lane(x[i]);
    } else {
      if (mid) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = x[i];
          y[i] = expm1_tab_lane(std::fabs(v) <= kExpTabMaxAbs ? v : 0.0);
        }
      }
      if (tiny) {
        if (!mid) {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            y[i] = expm1_tiny_lane(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
          }
        } else {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            const double tv =
                expm1_tiny_lane(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
            y[i] = std::fabs(v) < kExpm1TinyMax ? tv : y[i];
          }
        }
      }
      if (other) {
        for (int i = 0; i < m; ++i) {
          if (!(std::fabs(x[i]) <= kExpTabMaxAbs)) y[i] = std::expm1(x[i]);
        }
      }
    }
  }
}

// 64-lane sinh(x) (<= 2 ULP FMA / <= 3 ULP non-FMA): region-dispatched
// between sinh_tiny_lane (|x| < 1/16) and cancellation-free sinh_tab_lane
// (1/16 <= |x| <= 700), exact std::sinh fallback outside.
STANLI_BLOCK_NOINLINE inline void block_sinh(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_sinh;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_sinh);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int tiny = 0, mid = 0, other = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      const bool ok = a <= kExpTabMaxAbs;
      const bool t = a < kExpm1TinyMax;
      tiny |= t ? 1 : 0;
      mid |= (ok && !t) ? 1 : 0;
      other |= ok ? 0 : 1;
    }
    if (!tiny && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = sinh_tab_lane(x[i]);
    } else if (!mid && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = sinh_tiny_lane(x[i]);
    } else {
      if (mid) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = x[i];
          const double a = std::fabs(v);
          y[i] = sinh_tab_lane(a <= kExpTabMaxAbs ? v : 0.0);
        }
      }
      if (tiny) {
        if (!mid) {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            y[i] = sinh_tiny_lane(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
          }
        } else {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            const double tv =
                sinh_tiny_lane(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
            y[i] = std::fabs(v) < kExpm1TinyMax ? tv : y[i];
          }
        }
      }
      if (other) {
        for (int i = 0; i < m; ++i) {
          if (!(std::fabs(x[i]) <= kExpTabMaxAbs)) y[i] = std::sinh(x[i]);
        }
      }
    }
  }
}

// 64-lane cosh(x) (<= 1 ULP): 0.5 * (e + 1 / e) for |x| <= 700, exact
// std::cosh fallback outside.
STANLI_BLOCK_NOINLINE inline void block_cosh(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_cosh;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_cosh);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= kExpTabMaxAbs;
    special |= ok ? 0 : 1;
    out[i] = cosh_tab_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= kExpTabMaxAbs)) out[i] = std::cosh(in[i]);
    }
  }
}

// 64-lane tanh(x) (<= 3 ULP): region-dispatched between tanh_tiny_lane
// (|x| < 1/16) and tanh_tab_lane (|x| >= 1/16, including +-Inf -> +-1.0);
// NaN passes through unchanged.
STANLI_BLOCK_NOINLINE inline void block_tanh(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_tanh;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_tanh);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int tiny = 0, mid = 0, nan_flag = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      tiny |= (a < kExpm1TinyMax) ? 1 : 0;
      mid |= (a >= kExpm1TinyMax) ? 1 : 0;
      nan_flag |= (a == a) ? 0 : 1;
    }
    if (!tiny && !nan_flag) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = tanh_tab_lane(x[i]);
    } else if (!mid && !nan_flag) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = tanh_tiny_lane(x[i]);
    } else {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        const double rv = a < kExpm1TinyMax ? tanh_tiny_lane(v)
                                            : tanh_tab_lane(a == a ? v : 0.0);
        y[i] = (a == a) ? rv : v;
      }
    }
  }
}

// The slope of tanh's pullback over a block's lanes: sech(x)^2 = 1/cosh(x)^2,
// computed as (2e / (1 + e^2))^2 with e = exp_tab(-|x|) for |x| <= 350 and
// exact 1 / (cosh(x) * cosh(x)) outside.
STANLI_BLOCK_NOINLINE inline void block_tanh_slope(const double* in,
                                                   double* out,
                                                   int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_tanh_slope;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_tanh_slope);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= 350.0;
    special |= ok ? 0 : 1;
    out[i] = tanh_slope_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 350.0)) {
        const double ch = std::cosh(in[i]);
        out[i] = 1.0 / (ch * ch);
      }
    }
  }
}

// lgamma(k) for k = 1..kLgammaIntTableN - 1 as stan::math::lgamma computes
// it, table[0] = +inf. lgamma_int_table() (block_math_prim.hpp, which must
// not include Stan Math) takes std::lgamma, which can differ from it where
// Stan Math calls Boost; this one gives block_lgamma's lookup the bits of
// its fallback, and of the interpreter's scalar op, on every platform.
inline const double* stan_lgamma_int_table() noexcept {
  struct Table {
    double v[kLgammaIntTableN];
  };
  static const Table kTable = []() {
    Table t{};
    t.v[0] = std::numeric_limits<double>::infinity();
    for (int k = 1; k < kLgammaIntTableN; ++k)
      t.v[k] = stan::math::lgamma(static_cast<double>(k));
    return t;
  }();
  return kTable.v;
}

// lgamma over a block: per 64-lane chunk, one vectorized loop for each
// region of lgamma_lane that some lane falls in (block_math_special.hpp),
// blended by lane. Lanes outside the vector domain take Stan Math's lgamma,
// and integer lanes in [1, 512) take Stan Math's bits from a table.
STANLI_BLOCK_NOINLINE inline void block_lgamma(const double* in, double* out,
                                               int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_lgamma);
    return;
  }
  const double* tbl = stan_lgamma_int_table();
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_lgamma, in, out, nb, tbl,
               &detail::stan_lgamma_fallback);
      return;
    }
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int small = 0, mid = 0, big = 0, other = 0, whole = 0;
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      const bool in_domain = v >= kLgammaLaneMin && v < kLgammaLaneMax;
      small |= (in_domain && v < 2.0) ? 1 : 0;
      mid |= (v >= 2.0 && v < 8.0) ? 1 : 0;
      big |= (v >= 8.0 && v < kLgammaLaneMax) ? 1 : 0;
      other |= in_domain ? 0 : 1;
      whole |= (v >= 1.0 && v < 512.0 && v == std::floor(v)) ? 1 : 0;
    }
    bool first = true;
    if (small) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = lgamma_lane_small(x[i]);
      first = false;
    }
    if (mid) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = lgamma_lane_mid(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = lgamma_lane_mid(x[i]);
          y[i] = x[i] >= 2.0 ? v : y[i];
        }
      }
      first = false;
    }
    if (big) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = lgamma_lane_big(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = lgamma_lane_big(x[i]);
          y[i] = x[i] >= 8.0 ? v : y[i];
        }
      }
    }
    if (other) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (!(v >= kLgammaLaneMin && v < kLgammaLaneMax))
          y[i] = lgamma_fallback_scalar(v);
      }
    }
    if (whole) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (v >= 1.0 && v < 512.0 && v == std::floor(v))
          y[i] = tbl[static_cast<size_t>(v)];
      }
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_lbeta(const double* a, const double* b,
                                              double* out, int nb) noexcept {
  if ((a != out && detail::buffers_overlap(a, out, nb)) ||
      (b != out && detail::buffers_overlap(b, out, nb))) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_lbeta);
    return;
  }
  const auto* k = nb >= jit_tier1::kMinBlockN ? jit_tier1::dispatch() : nullptr;
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* sa = a + off;
    const double* sb = b + off;
    double* dst = out + off;
    if (m >= jit_tier1::kMinBlockN) {
      bool all_small_y = true;
      bool all_both_big = true;
      for (int i = 0; i < m; ++i) {
        const double av = sa[i], bv = sb[i];
        if (all_small_y &&
            !(av > 0.0 && bv > 0.0 && av < kLbetaStirlingUseful &&
              bv < kLbetaStirlingUseful))
          all_small_y = false;
        if (all_both_big &&
            !(av >= kLbetaStirlingUseful && bv >= kLbetaStirlingUseful &&
              std::isfinite(av + bv)))
          all_both_big = false;
        if (!all_small_y && !all_both_big) break;
      }
      if (all_small_y) {
        alignas(64) double ab[kB], t1[kB], t2[kB], t3[kB];
        for (int i = 0; i < m; ++i) ab[i] = sa[i] + sb[i];
        block_lgamma(sa, t1, m);
        block_lgamma(sb, t2, m);
        block_lgamma(ab, t3, m);
        for (int i = 0; i < m; ++i) dst[i] = (t1[i] + t2[i]) - t3[i];
        continue;
      }
      if (all_both_big && k && m >= jit_tier1::kMinBlockN) {
        call_jit(k->block_lbeta, sa, sb, dst, m);
        continue;
      }
    }
    for (int i = 0; i < m; ++i) {
      if (sa[i] < 0.0 || sb[i] < 0.0) {
        dst[i] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }
      dst[i] = lbeta_unchecked_scalar(sa[i], sb[i]);
    }
  }
}

// digamma over a block: per 64-lane chunk, one vectorized loop for each of
// the two positive regions (0, 2) and [2, +inf), blended by lane. Lanes
// outside (0, +inf) (zero, negative, +inf, NaN) go to digamma_scalar.
STANLI_BLOCK_NOINLINE inline void block_digamma(const double* in, double* out,
                                                int nb) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (in != out && detail::buffers_overlap(in, out, nb)) [[unlikely]] {
        detail::run_unary_overlap(in, out, nb,
                                  [k](const double* s, double* d, int m) {
                                    call_jit(k->block_digamma, s, d, m);
                                  });
      } else {
        call_jit(k->block_digamma, in, out, nb);
      }
      return;
    }
  }
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_digamma);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int small = 0, big = 0, other = 0;
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      const bool pos_fin = v > 0.0 && std::isfinite(v);
      small |= (pos_fin && v < 2.0) ? 1 : 0;
      big |= (pos_fin && v >= 2.0) ? 1 : 0;
      other |= pos_fin ? 0 : 1;
    }
    bool first = true;
    if (small) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = digamma_lane_small(x[i]);
      first = false;
    }
    if (big) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = digamma_lane_big(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = digamma_lane_big(x[i]);
          y[i] = x[i] >= 2.0 ? v : y[i];
        }
      }
    }
    if (other) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (!(v > 0.0 && std::isfinite(v))) y[i] = digamma_scalar(v);
      }
    }
  }
}

// Composed exp_normal + log1p_unit: <= 3 ULP worst-case error (well within
// Stan's k=20 ULP contract), with exact scalar fallback for |x| > 700 or NaN.
STANLI_BLOCK_NOINLINE inline void block_log1p_exp(const double* in, double* out,
                                                  int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_log1p_exp);
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_log1p_exp, in, out, nb,
               &detail::stan_log1p_exp_fallback);
      return;
    }
  }
  // Split exp_normal and log1p_unit into two chunked loops over a small L1
  // buffer so neither loop spills vector constants on 32-register targets.
  alignas(64) double u[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = in[off + i];
      const double a = std::fabs(x);
      const bool ok = a <= 700.0;
      special |= ok ? 0 : 1;
      u[i] = exp_normal(ok ? -a : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = in[off + i];
      out[off + i] = (x > 0.0 ? x : 0.0) + log1p_unit(u[i]);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        if (!(std::fabs(in[off + i]) <= 700.0))
          out[off + i] = stan::math::log1p_exp(in[off + i]);
      }
    }
  }
}

// Composed exp_normal + division: <= 4 ULP worst-case error (well within
// TESTING.md's k=20 scaled-error contract), with exact scalar fallback for
// |x| > 700 or NaN.
STANLI_BLOCK_NOINLINE inline void block_inv_logit(const double* in, double* out,
                                                  int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_inv_logit);
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      call_jit(k->block_inv_logit, in, out, nb,
               &detail::stan_inv_logit_fallback);
      return;
    }
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    special |= std::fabs(x) <= 700.0 ? 0 : 1;
    out[i] = inv_logit_lane(x);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 700.0)) out[i] = stan::math::inv_logit(in[i]);
    }
  }
}

// erfc of a block's lanes (erfc_lane, block_math_special.hpp; gated on
// kBlockErfcLanes). The lanes
// of |x| < 1.25 and the others take different halves of the arithmetic, and
// one loop with both spills on 32-register targets (8.4 ns an element on an
// Apple M-series core, against 1.7 and 4.3 ns for the halves alone and 8 for
// libm). So a block runs the half that its lanes need, or for a mix both
// halves into separate buffers and a select: each lane gets erfc_lane's bits
// whichever loop computes it.
STANLI_BLOCK_NOINLINE inline void block_erfc(const double* in, double* out,
                                             int nb) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (in != out && detail::buffers_overlap(in, out, nb)) [[unlikely]] {
        detail::run_unary_overlap(in, out, nb,
                                  [k](const double* s, double* d, int m) {
                                    call_jit(k->block_erfc, s, d, m);
                                  });
      } else {
        call_jit(k->block_erfc, in, out, nb);
      }
      return;
    }
  }
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_erfc);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::erfc(in[i]);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int near = 0, far = 0;
    for (int i = 0; i < m; ++i) {
      const bool n = std::fabs(x[i]) < kErfcNearMax;
      near |= n ? 1 : 0;
      far |= n ? 0 : 1;
    }
    if (!far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erfc_near(x[i]);
    } else if (!near) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erfc_far(x[i]);
    } else {
      alignas(64) double near_x[kB], near_y[kB], far_x[kB], far_y[kB];
      int nn = 0, nf = 0;
      for (int i = 0; i < m; ++i) {
        const double xi = x[i];
        if (std::fabs(xi) < kErfcNearMax)
          near_x[nn++] = xi;
        else
          far_x[nf++] = xi;
      }
      STANLI_LANES
      for (int i = 0; i < nn; ++i) near_y[i] = erfc_near(near_x[i]);
      STANLI_LANES
      for (int i = 0; i < nf; ++i) far_y[i] = erfc_far(far_x[i]);
      int kn = 0, kf = 0;
      for (int i = 0; i < m; ++i)
        y[i] = std::fabs(x[i]) < kErfcNearMax ? near_y[kn++] : far_y[kf++];
    }
  }
}

// The slope of erfc's pullback over a block's lanes, -2/sqrt(pi) exp(-x^2)
// (erfc_slope_lane): BLOCK_ERFC's adj_slope_fn, so a block of erfc's
// pullback takes one vectorized loop instead of a libm exp per lane.
STANLI_BLOCK_NOINLINE inline void block_erfc_slope(const double* in,
                                                   double* out,
                                                   int nb) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (in != out && detail::buffers_overlap(in, out, nb)) [[unlikely]] {
        detail::run_unary_overlap(in, out, nb,
                                  [k](const double* s, double* d, int m) {
                                    call_jit(k->block_erfc_slope, s, d, m);
                                  });
      } else {
        call_jit(k->block_erfc_slope, in, out, nb);
      }
      return;
    }
  }
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_erfc_slope);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = erfc_slope(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = erfc_slope_lane(in[i]);
}

// ---------------------------------------------------------------------------
// Portable SIMD 64-lane blocks: sin, cos, cos_slope, tan, atan, atan2, asin,
// acos, erf, erf_slope.
// ---------------------------------------------------------------------------

// 64-lane sin(x) (<= 1 ULP): 3-part Cody-Waite reduction for |x| <= 2^19 with
// exact std::sin fallback for huge |x|, near-pi/2 cancellation, +-Inf, and
// NaN. On baseline x86-64 without AVX2, glibc's IFUNC libm is faster.
STANLI_BLOCK_NOINLINE inline void block_sin(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_sin;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_sin);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::sin(in[i]);
    return;
  }
  int big = 0;
  for (int i = 0; i < nb; ++i) big |= !(std::fabs(in[i]) <= kTrigPiO4);
  if (!big) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double r = in[i];
      const double r2 = r * r;
      const double r4 = r2 * r2;
      const double sv = sin_estrin_lane(r, r2, r4, 0.0);
      out[i] = std::fabs(r) < kTrigNearZeroMax ? r : sv;
    }
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool range_ok = std::fabs(v) <= kTrigFastMax;
    const double vx = range_ok ? v : 0.0;
    const TrigRed t = trig_reduce(vx);
    const bool ok = range_ok & trig_fast_ok(vx, t);
    special |= ok ? 0 : 1;
    out[i] = sin_fast_lane(vx, t);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double v = in[i];
      const bool range_ok = std::fabs(v) <= kTrigFastMax;
      if (!range_ok || !trig_fast_ok(v, trig_reduce(v))) out[i] = std::sin(v);
    }
  }
}

// 64-lane cos(x) (<= 1 ULP): 3-part Cody-Waite reduction for |x| <= 2^19 with
// exact std::cos fallback for huge |x|, near-pi/2 cancellation, +-Inf, and
// NaN. On baseline x86-64 without AVX2, glibc's IFUNC libm is faster.
STANLI_BLOCK_NOINLINE inline void block_cos(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_cos;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_cos);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::cos(in[i]);
    return;
  }
  int big = 0;
  for (int i = 0; i < nb; ++i) big |= !(std::fabs(in[i]) <= kTrigPiO4);
  if (!big) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double r = in[i];
      const double r2 = r * r;
      const double r4 = r2 * r2;
      out[i] = cos_estrin_lane(r, r2, r4, 0.0);
    }
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool range_ok = std::fabs(v) <= kTrigFastMax;
    const double vx = range_ok ? v : 0.0;
    const TrigRed t = trig_reduce(vx);
    const bool ok = range_ok & trig_fast_ok(vx, t);
    special |= ok ? 0 : 1;
    out[i] = cos_fast_lane(t);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double v = in[i];
      const bool range_ok = std::fabs(v) <= kTrigFastMax;
      if (!range_ok || !trig_fast_ok(v, trig_reduce(v))) out[i] = std::cos(v);
    }
  }
}

// The slope of cos's pullback over a block's lanes: -sin(x), matching
// stanlir_semantics.hpp (t * -std::sin(x)) including NaN sign behavior.
STANLI_BLOCK_NOINLINE inline void block_cos_slope(const double* in, double* out,
                                                  int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_cos_slope;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_cos_slope);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = -std::sin(in[i]);
    return;
  }
  int big = 0;
  for (int i = 0; i < nb; ++i) big |= !(std::fabs(in[i]) <= kTrigPiO4);
  if (!big) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double r = in[i];
      const double r2 = r * r;
      const double r4 = r2 * r2;
      const double sv = sin_estrin_lane(r, r2, r4, 0.0);
      out[i] = -(std::fabs(r) < kTrigNearZeroMax ? r : sv);
    }
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool range_ok = std::fabs(v) <= kTrigFastMax;
    const double vx = range_ok ? v : 0.0;
    const TrigRed t = trig_reduce(vx);
    const bool ok = range_ok & trig_fast_ok(vx, t);
    special |= ok ? 0 : 1;
    out[i] = -sin_fast_lane(vx, t);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double v = in[i];
      const bool range_ok = std::fabs(v) <= kTrigFastMax;
      if (!range_ok || !trig_fast_ok(v, trig_reduce(v))) out[i] = -std::sin(v);
    }
  }
}

// 64-lane tan(x) (<= 1.7 ULP vs mpmath): 3-part Cody-Waite reduction reusing
// sin_estrin_lane / cos_estrin_lane for |x| <= 2^19, exact std::tan fallback
// for huge |x|, near-pole odd-quadrant lanes (|r_hi| < 1e-6), +-Inf, and NaN.
STANLI_BLOCK_NOINLINE inline void block_tan(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_tan;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_tan);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::tan(in[i]);
    return;
  }
  int big = 0;
  for (int i = 0; i < nb; ++i) big |= !(std::fabs(in[i]) <= kTrigPiO4);
  if (!big) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double r = in[i];
      const double r2 = r * r;
      const double r4 = r2 * r2;
      const double sv = sin_estrin_lane(r, r2, r4, 0.0);
      const double cv = cos_estrin_lane(r, r2, r4, 0.0);
      out[i] = std::fabs(r) < kTrigNearZeroMax ? r : (sv / cv);
    }
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool range_ok = std::fabs(v) <= kTrigFastMax;
    const double vx = range_ok ? v : 0.0;
    const TrigRed t = trig_reduce(vx);
    const bool pole = ((t.q & 1u) != 0) & (std::fabs(t.r_hi) < 1e-6);
    const bool ok = range_ok & trig_fast_ok(vx, t) & !pole;
    special |= ok ? 0 : 1;
    out[i] = tan_fast_lane(ok ? vx : 0.0, ok ? t : TrigRed{0.0, 0.0, 0.0, 0u});
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double v = in[i];
      const bool range_ok = std::fabs(v) <= kTrigFastMax;
      if (!range_ok) {
        out[i] = std::tan(v);
      } else {
        const TrigRed t = trig_reduce(v);
        const bool pole = ((t.q & 1u) != 0) & (std::fabs(t.r_hi) < 1e-6);
        if (!trig_fast_ok(v, t) || pole) out[i] = std::tan(v);
      }
    }
  }
}

// 64-lane atan(x) (<= 1 ULP): branch-free 3-region reduction across the entire
// double domain including +-0.0, subnormals, +-Inf, and NaN. On baseline x86-64
// without AVX2, glibc's IFUNC libm is faster.
STANLI_BLOCK_NOINLINE inline void block_atan(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_atan;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_atan);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::atan(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = atan_lane(in[i]);
}

// 64-lane asin(x) (<= 1 ULP): branch-free half-angle reduction for |x| <= 1.0,
// exact std::asin fallback for |x| > 1.0 or NaN.
STANLI_BLOCK_NOINLINE inline void block_asin(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_asin;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_asin);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= 1.0;
    special |= ok ? 0 : 1;
    out[i] = asin_fast_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 1.0)) out[i] = std::asin(in[i]);
    }
  }
}

// 64-lane acos(x) (<= 1 ULP): branch-free half-angle reduction for |x| <= 1.0,
// exact std::acos fallback for |x| > 1.0 or NaN.
STANLI_BLOCK_NOINLINE inline void block_acos(const double* in, double* out,
                                             int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_acos;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_acos);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= 1.0;
    special |= ok ? 0 : 1;
    out[i] = acos_fast_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 1.0)) out[i] = std::acos(in[i]);
    }
  }
}

// 64-lane binary atan2(y, x) (<= 1 ULP): branch-free quadrant-exact reduction
// with r = min(|y|, |x|) / max(|y|, |x|) in [0, 1] for finite nonzero lanes,
// exact std::atan2 fallback for +-0.0, +-Inf, and NaN. Opposing overlaps safe
// via detail::run_binary_overlap.
STANLI_BLOCK_NOINLINE inline void block_atan2(const double* a, const double* b,
                                              double* out, int nb) noexcept {
  if (detail::try_dispatch_binary(
          a, b, out, nb,
          [](const jit_tier1::Kernels* k) { return k->block_atan2; }))
    return;
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_atan2);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  int special = 0;
  for (int i = 0; i < nb; ++i) {
    const double ay = std::fabs(a[i]);
    const double ax = std::fabs(b[i]);
    special |= ((ay > 0.0) & (ax > 0.0) & (ay < kInf) & (ax < kInf)) ? 0 : 1;
  }
  if (!special) [[likely]] {
#if defined(__aarch64__) || defined(__AVX2__)
    STANLI_LANES
#endif
    for (int i = 0; i < nb; ++i) out[i] = atan2_fast_lane(a[i], b[i]);
    return;
  }
  for (int i = 0; i < nb; ++i) {
    const double y = a[i];
    const double x = b[i];
    const double ay = std::fabs(y);
    const double ax = std::fabs(x);
    if ((ay > 0.0) && (ax > 0.0) && (ay < kInf) && (ax < kInf))
      out[i] = atan2_fast_lane(y, x);
    else
      out[i] = std::atan2(y, x);
  }
}

// 64-lane erf(x) (<= 1 ULP): region-dispatched between odd degree-25 minimax
// polynomial (|x| < 1.25), 1 - erfc_far(|x|) (1.25 <= |x| < 6.0), and
// copysign(1.0, x) (|x| >= 6.0, NaN passthrough). Compacted mixed chunks avoid
// wasted erfc_far lanes.
STANLI_BLOCK_NOINLINE inline void block_erf(const double* in, double* out,
                                            int nb) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (in != out && detail::buffers_overlap(in, out, nb)) [[unlikely]] {
        detail::run_unary_overlap(in, out, nb,
                                  [k](const double* s, double* d, int m) {
                                    call_jit(k->block_erf, s, d, m);
                                  });
      } else {
        call_jit(k->block_erf, in, out, nb);
      }
      return;
    }
  }
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_erf);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::erf(in[i]);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int near = 0, mid = 0, far = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      near |= (a < kErfNearMax) ? 1 : 0;
      mid |= (a >= kErfNearMax && a < kErfOneMax) ? 1 : 0;
      far |= !(a < kErfOneMax) ? 1 : 0;
    }
    if (!mid && !far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erf_near_lane(x[i]);
    } else if (!near && !far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        y[i] = std::copysign(1.0 - erfc_far(std::fabs(v)), v);
      }
    } else if (!mid) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        const double nv = erf_near_lane(a < kErfNearMax ? v : 0.0);
        const double fv = (a == a) ? std::copysign(1.0, v) : v;
        y[i] = (a < kErfNearMax) ? nv : fv;
      }
    } else {
      alignas(64) double mid_x[kB], mid_y[kB];
      int nm = 0;
      for (int i = 0; i < m; ++i) {
        const double a = std::fabs(x[i]);
        if (a >= kErfNearMax && a < kErfOneMax) mid_x[nm++] = x[i];
      }
      STANLI_LANES
      for (int i = 0; i < nm; ++i) {
        const double v = mid_x[i];
        mid_y[i] = std::copysign(1.0 - erfc_far(std::fabs(v)), v);
      }
      int km = 0;
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        if (a < kErfNearMax)
          y[i] = erf_near_lane(v);
        else if (a < kErfOneMax)
          y[i] = mid_y[km++];
        else
          y[i] = (a == a) ? std::copysign(1.0, v) : v;
      }
    }
  }
}

// The slope of erf's pullback over a block's lanes, +2/sqrt(pi) * exp(-x^2)
// = -erfc_slope_lane(x): BLOCK_ERF's adj_slope_fn.
STANLI_BLOCK_NOINLINE inline void block_erf_slope(const double* in, double* out,
                                                  int nb) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto* k = jit_tier1::dispatch()) {
      if (in != out && detail::buffers_overlap(in, out, nb)) [[unlikely]] {
        detail::run_unary_overlap(in, out, nb,
                                  [k](const double* s, double* d, int m) {
                                    call_jit(k->block_erf_slope, s, d, m);
                                  });
      } else {
        call_jit(k->block_erf_slope, in, out, nb);
      }
      return;
    }
  }
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_erf_slope);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = -erfc_slope(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = erf_slope_lane(in[i]);
}

// ---------------------------------------------------------------------------
// 64-lane blocks: log_sum_exp, log_diff_exp, multiply_log, log_mix
// (vectorized polynomial fast paths with exact stan::math cold fallbacks).
// ---------------------------------------------------------------------------

STANLI_BLOCK_NOINLINE inline void block_log_sum_exp(const double* a,
                                                    const double* b,
                                                    double* out,
                                                    int nb) noexcept {
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_log_sum_exp);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double u[kB], hi[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ai = a[off + i];
      const double bi = b[off + i];
      const double mx = ai > bi ? ai : bi;
      const double d = -std::fabs(ai - bi);
      const bool ok = (mx > -kInf) & (mx < kInf) & (d >= -700.0);
      special |= ok ? 0 : 1;
      hi[i] = mx;
      u[i] = exp_normal(ok ? d : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = hi[i] + log1p_unit(u[i]);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        const double mx = ai > bi ? ai : bi;
        const double d = -std::fabs(ai - bi);
        if (!((mx > -kInf) && (mx < kInf) && (d >= -700.0)))
          out[off + i] = stan::math::log_sum_exp(ai, bi);
      }
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_log_diff_exp(const double* a,
                                                     const double* b,
                                                     double* out,
                                                     int nb) noexcept {
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_log_diff_exp);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double e[kB], l1m[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ai = a[off + i];
      const double bi = b[off + i];
      const double d = bi - ai;
      const bool ok = (ai > -kInf) & (ai < kInf) & (bi > -kInf) &
                      (d >= -700.0) & (d <= -0.7);
      special |= ok ? 0 : 1;
      e[i] = exp_normal(ok ? d : -1.0);
    }
    block_log1m_unchecked(e, l1m, m);
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = a[off + i] + l1m[i];
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        const double d = bi - ai;
        if (!((ai > -kInf) && (ai < kInf) && (bi > -kInf) && (d >= -700.0) &&
              (d <= -0.7))) {
          if ((ai > -kInf) && (ai < kInf) && (d < -745.0))
            out[off + i] = ai;
          else
            out[off + i] = stan::math::log_diff_exp(ai, bi);
        }
      }
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_multiply_log(const double* a,
                                                     const double* b,
                                                     double* out,
                                                     int nb) noexcept {
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_multiply_log);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double lb[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ai = a[off + i];
      const double bi = b[off + i];
      const bool ok = (ai != 0.0) & (bi >= kMinNorm) & (bi <= kMaxNorm);
      special |= ok ? 0 : 1;
      lb[i] = log_normal(ok ? bi : 1.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = a[off + i] * lb[i];
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        if (!((ai != 0.0) && (bi >= kMinNorm) && (bi <= kMaxNorm))) {
          if (ai == 0.0 && bi >= 0.0 && bi < kInf)
            out[off + i] = bi == 0.0 ? 0.0 : (bi < 1.0 ? -ai : ai);
          else
            out[off + i] = stan::math::multiply_log(ai, bi);
        }
      }
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_log_mix(const double* th,
                                                const double* l1,
                                                const double* l2, double* out,
                                                int nb) noexcept {
  if (detail::buffers_overlap(th, out, nb) ||
      detail::buffers_overlap(l1, out, nb) ||
      detail::buffers_overlap(l2, out, nb)) [[unlikely]] {
    alignas(64) double stack_tmp[512];
    double* tmp = nb > 512 ? new double[static_cast<size_t>(nb)] : stack_tmp;
    block_log_mix(th, l1, l2, tmp, nb);
    std::memcpy(out, tmp, static_cast<size_t>(nb) * sizeof(double));
    if (tmp != stack_tmp) delete[] tmp;
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double hi[kB], p[kB], e[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ti = th[off + i];
      const double a = l1[off + i];
      const double b = l2[off + i];
      const bool ag = a > b;
      const double mx = ag ? a : b;
      const double mn = ag ? b : a;
      const double pi = ag ? ti : 1.0 - ti;
      const double d = mn - mx;
      const bool ok = (ti >= 1e-4) & (ti <= 1.0 - 1e-4) & (mx > -kInf) &
                      (mx < kInf) & (mn > -kInf) & (d >= -700.0);
      special |= ok ? 0 : 1;
      hi[i] = mx;
      p[i] = ok ? pi : 0.5;
      e[i] = exp_normal(ok ? d : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double pi = p[i];
      const double arg = pi + (1.0 - pi) * e[i];
      const bool arg_ok = (arg >= kMinNorm) & (arg <= 0.99);
      special |= arg_ok ? 0 : 1;
      out[off + i] = hi[i] + log_normal(arg_ok ? arg : 1.0);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ti = th[off + i];
        const double a = l1[off + i];
        const double b = l2[off + i];
        const bool ag = a > b;
        const double mx = ag ? a : b;
        const double mn = ag ? b : a;
        const double pi = ag ? ti : 1.0 - ti;
        const double d = mn - mx;
        const bool ok = (ti >= 1e-4) && (ti <= 1.0 - 1e-4) && (mx > -kInf) &&
                        (mx < kInf) && (mn > -kInf) && (d >= -700.0);
        const double arg = ok ? (pi + (1.0 - pi) * exp_normal(d)) : 0.0;
        if (!(ok && arg >= kMinNorm && arg <= 0.99)) {
          if (std::isnan(ti) || std::isnan(a) || std::isnan(b) || ti < 0.0 ||
              ti > 1.0)
            out[off + i] = std::numeric_limits<double>::quiet_NaN();
          else
            out[off + i] = stan::math::log_mix(ti, a, b);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 64-lane blocks: logit, hypot, Phi, inv_Phi
// ---------------------------------------------------------------------------

STANLI_BLOCK_NOINLINE inline void block_logit(const double* in, double* out,
                                              int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_logit;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_logit);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const double q = x / (1.0 - x);
    const bool ok = (q >= kMinNorm) & (q <= kMaxNorm);
    special |= ok ? 0 : 1;
    out[i] = log_normal(ok ? q : 1.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      const double q = x / (1.0 - x);
      if (!(q >= kMinNorm && q <= kMaxNorm)) out[i] = std::log(q);
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_hypot(const double* a, const double* b,
                                              double* out, int nb) noexcept {
  if (detail::buffers_overlap(a, out, nb) ||
      detail::buffers_overlap(b, out, nb)) [[unlikely]] {
    detail::run_binary_overlap(a, b, out, nb, block_hypot);
    return;
  }
  for (int i = 0; i < nb; ++i) out[i] = std::hypot(a[i], b[i]);
}

STANLI_BLOCK_NOINLINE inline void block_phi(const double* in, double* out,
                                            int nb) noexcept {
  if (detail::try_dispatch_unary(in, out, nb, [](const jit_tier1::Kernels* k) {
        return k->block_phi;
      }))
    return;
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_phi);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    if constexpr (!kBlockErfcLanes) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        y[i] = v < kPhiUnderflowX  ? 0.0
               : v > kPhiOverflowX ? 1.0
                                   : 0.5 * std::erfc(-kPhiInvSqrtTwo * v);
      }
      continue;
    }
    alignas(64) double arg[kB];
    STANLI_LANES
    for (int i = 0; i < m; ++i) arg[i] = -kPhiInvSqrtTwo * x[i];
    block_erfc(arg, y, m);
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      y[i] = v < kPhiUnderflowX ? 0.0 : (v > kPhiOverflowX ? 1.0 : 0.5 * y[i]);
    }
  }
}

STANLI_BLOCK_NOINLINE inline void block_inv_phi(const double* in, double* out,
                                                int nb) noexcept {
  if (detail::buffers_overlap(in, out, nb)) [[unlikely]] {
    detail::run_unary_overlap(in, out, nb, block_inv_phi);
    return;
  }
  for (int i = 0; i < nb; ++i) out[i] = inv_Phi_unchecked_scalar(in[i]);
}

}  // namespace block_math
}  // namespace stanli

#endif
