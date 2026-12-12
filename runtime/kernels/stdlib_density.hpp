// The kernel of a separable density from the Stan standard library
// (runtime/stdlib): lp = sum over elements n of the sum of the family's
// terms at element n's arguments, an argument of length 1 standing for
// every element. tools/stdlib_emit/gen_stdlib.py emits each family's terms
// (value and pullback, from the StanLIR of their Stan source) and checks;
// this file loops over the elements.
//
// The pullback of one element adds every term's partials into one partial
// per argument, so the paths from the terms to an argument are combined
// within the element, as Stan Math's analytic partials are. Over the
// elements the value and the partial of a length-1 argument are compensated
// sums (two-sum, in element order). An elementwise call computes every
// element as a call of that one element would. With propto a
// term none of whose arguments is autodiff is dropped (Stan Math's
// include_summand).
//
// The forward writes the density layout that density_bwd reads
// (densities_impl.hpp): summed, the partials of each argument and then the
// connected flag; elementwise, one column of N partials per argument and
// then N flags. Both engines call this kernel, so they give the same bits.
#ifndef STANLI_KERNELS_STDLIB_DENSITY_HPP
#define STANLI_KERNELS_STDLIB_DENSITY_HPP

#include <stanli/adjoint_rules.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lbeta.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
namespace stdlib {

struct ArgView {
  const double* data = nullptr;
  int64_t len = 0;
};

struct IntArgView {
  const int32_t* data = nullptr;
  int64_t len = 0;
};

namespace detail {
template <class F, class = void>
struct IntArgsTrait {
  static constexpr int value = 0;
};
template <class F>
struct IntArgsTrait<F, std::void_t<decltype(F::kIntArgs)>> {
  static constexpr int value = F::kIntArgs;
};

template <class F, class = void>
struct NormTermsTrait {
  static constexpr unsigned value = 0u;
};
template <class F>
struct NormTermsTrait<F, std::void_t<decltype(F::kNormTerms)>> {
  static constexpr unsigned value = F::kNormTerms;
};

template <class F, class = void>
struct NormSignTrait {
  static constexpr double value = 1.0;
};
template <class F>
struct NormSignTrait<F, std::void_t<decltype(F::kNormSign)>> {
  static constexpr double value = F::kNormSign;
};

template <class F, class = void>
struct NoProptoTrait {
  static constexpr bool value = false;
};
template <class F>
struct NoProptoTrait<F, std::void_t<decltype(F::kNoPropto)>> {
  static constexpr bool value = F::kNoPropto;
};

template <class F, class = void>
struct MultiplicativeTrait {
  static constexpr bool value = false;
};
template <class F>
struct MultiplicativeTrait<F, std::void_t<decltype(F::kMultiplicative)>> {
  static constexpr bool value = F::kMultiplicative;
};
}  // namespace detail

// A reject() of the family's Stan source: its message rendered as the
// interpreter renders it, thrown as the interpreter throws it; with
// bound_to_string, the last operand is formatted as Stan Math formats a
// bound (std::to_string, StdlibBoundFormat::ToString).
[[noreturn]] inline void reject(MessageError error,
                                std::initializer_list<const char*> chunks,
                                std::initializer_list<bool> integer,
                                std::initializer_list<double> values,
                                bool bound_to_string = false) {
  MessageSpec spec;
  spec.error = error;
  for (const char* c : chunks) spec.chunks.emplace_back(c);
  for (bool i : integer) {
    spec.shapes.emplace_back();
    spec.shapes.back().integer = i;
  }
  std::vector<double> v(values);
  std::string tail;
  if (bound_to_string && !v.empty()) {
    // The bound and the chunk after it, formatted here; the rest renders
    // as the interpreter renders it.
    tail = std::to_string(v.back()) + spec.chunks.back();
    v.pop_back();
    spec.shapes.pop_back();
    spec.chunks.pop_back();
  }
  throw_message(error, render_message(
                           spec, v.size(),
                           [&](size_t k) -> const MessageShape& {
                             return spec.shapes[k];
                           },
                           [&](size_t k, int64_t) { return v[k]; }) +
                           tail);
}

// A sum with Knuth's two-sum error term, added in order. The plain sum
// alongside it decides once a term is not finite (the error term is then
// NaN); a sum of one term is that term, -0 and NaN payloads included.
struct CompensatedSum {
  double sum = 0.0, error = 0.0, plain = 0.0;
  int64_t n = 0;
  void add(double x) {
    if (n++ == 0) {
      sum = plain = x;
      return;
    }
    two_sum_into(sum, x, error);
    plain += x;
  }
  double value() const {
    if (n <= 1 || !std::isfinite(plain)) return plain;
    return sum + error;
  }
};

// The lanes of a block: a summed call runs its per-element terms over blocks
// of kB elements held as structure-of-arrays buffers (each variant's
// v<n>_block), sums each block pairwise and the blocks compensated.
constexpr int kB = 64;

// A variant's block function (v<n>_block) and prologue, which the loop over
// the blocks calls through a pointer, once per block and once per call.
using BlockFn = void (*)(const double* const* xb, const double* pre,
                         double* lpb, double (*gb)[kB], unsigned act, int nb);
using PrologueFn = bool (*)(const double* x, double* pre);

// Before each loop over a block's lanes: the lanes are independent and the
// buffers do not overlap, which the compilers cannot prove; clang's cost
// model also declines width-2 loops with selects that do pay.
#if defined(__clang__)
#define STANLI_LANES _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define STANLI_LANES _Pragma("GCC ivdep")
#else
#define STANLI_LANES
#endif

// log and exp of a block's first nb lanes: Eigen's packet functions where
// they are faster than libm's (NEON; AVX2 builds), branch-free SIMD128
// polynomials on WASM (Eigen 5.0.1 has no WASM SIMD128 packet math, so its
// Array::exp/log fall back to scalar musl libm), and libm's otherwise (the
// SSE2 baseline of x86-64, where Eigen's packet log takes 4 ns an element
// and glibc's log 2.9). The choice is the build's, so both engines take the
// same one.
#if defined(__wasm_simd128__)
namespace wasm_math {

// exp(x) for |x| <= 700: range reduction by ln(2) + degree-13 Taylor
// polynomial (truncation r^14 / 14! < 5e-18; <= 2 ULP total error with
// Estrin evaluation and -ffp-contract=off, well within Stan's k=20 contract).
[[gnu::always_inline]] inline double exp_normal(double x) noexcept {
  constexpr double kInvLn2 = 1.44269504088896338700e+00;
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  const double k = std::rint(x * kInvLn2);
  const double r = (x - k * kLn2Hi) - k * kLn2Lo;
  const double r2 = r * r;
  const double r4 = r2 * r2;
  const double r8 = r4 * r4;
  // Estrin evaluation of sum_{n=0}^{13} r^n / n! for low latency on f64x2.
  const double p01 = 1.0 + r;
  const double p23 = 0.5 + r * (1.0 / 6.0);
  const double p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
  const double p67 = (1.0 / 720.0) + r * (1.0 / 5040.0);
  const double p89 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
  const double p1011 = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
  const double p1213 = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
  const double q03 = p01 + r2 * p23;
  const double q47 = p45 + r2 * p67;
  const double q811 = p89 + r2 * p1011;
  const double p = (q03 + r4 * q47) + r8 * (q811 + r4 * p1213);
  const int64_t bits = (static_cast<int64_t>(k) + 1023) << 52;
  double scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return p * scale;
}

// fdlibm e_log.c minimax polynomial for positive normal x (<= 1 ULP).
[[gnu::always_inline]] inline double log_normal(double x) noexcept {
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  constexpr double Lg1 = 6.666666666666735130e-01;
  constexpr double Lg2 = 3.999999999940941908e-01;
  constexpr double Lg3 = 2.857142874366239149e-01;
  constexpr double Lg4 = 2.222219843214978396e-01;
  constexpr double Lg5 = 1.818357216161805012e-01;
  constexpr double Lg6 = 1.531383769920937332e-01;
  constexpr double Lg7 = 1.479819860511658591e-01;
  uint64_t ix;
  std::memcpy(&ix, &x, sizeof ix);
  // Reduce m to [sqrt(2)/2, sqrt(2)] without branches.
  const int64_t k =
      static_cast<int64_t>((ix + 0x00095f619980c433ULL) >> 52) - 1023;
  const uint64_t mbits = ix - (static_cast<uint64_t>(k) << 52);
  double m;
  std::memcpy(&m, &mbits, sizeof m);
  const double f = m - 1.0;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
  const double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
  const double R = t2 + t1;
  const double hfsq = 0.5 * f * f;
  const double dk = static_cast<double>(k);
  return dk * kLn2Hi - ((hfsq - (s * (hfsq + R) + dk * kLn2Lo)) - f);
}

// fdlibm s_log1p.c minimax polynomial for u in [0, 1] (<= 1 ULP).
[[gnu::always_inline]] inline double log1p_unit(double u) noexcept {
  constexpr double kLn2Hi = 6.93147180369123816490e-01;
  constexpr double kLn2Lo = 1.90821492927058770002e-10;
  constexpr double kSqrt2 = 1.41421356237309514547e+00;
  constexpr double Lp1 = 6.666666666666735130e-01;
  constexpr double Lp2 = 3.999999999940941908e-01;
  constexpr double Lp3 = 2.857142874366239149e-01;
  constexpr double Lp4 = 2.222219843214978396e-01;
  constexpr double Lp5 = 1.818357216161805012e-01;
  constexpr double Lp6 = 1.531383769920937332e-01;
  constexpr double Lp7 = 1.479819860511658591e-01;
  const double u1 = 1.0 + u;
  const bool big = u1 >= kSqrt2;
  const double k = big ? 1.0 : 0.0;
  const double c = big ? (u - (u1 - 1.0)) / u1 : 0.0;
  const double f = big ? 0.5 * u1 - 1.0 : u;
  const double hfsq = 0.5 * f * f;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * (Lp2 + w * (Lp4 + w * Lp6));
  const double t2 = z * (Lp1 + w * (Lp3 + w * (Lp5 + w * Lp7)));
  const double R = t2 + t1;
  return k * kLn2Hi - ((hfsq - (s * (hfsq + R) + (k * kLn2Lo + c))) - f);
}

}  // namespace wasm_math

[[gnu::noinline]] inline void block_log(const double* __restrict in,
                                        double* __restrict out, int nb) {
  constexpr double kMinNorm = 2.2250738585072014e-308;
  constexpr double kMaxNorm = 1.7976931348623157e+308;
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= kMinNorm) & (x <= kMaxNorm);
    special |= ok ? 0 : 1;
    out[i] = wasm_math::log_normal(ok ? x : 1.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= kMinNorm && x <= kMaxNorm)) out[i] = std::log(x);
    }
  }
}

[[gnu::noinline]] inline void block_exp(const double* __restrict in,
                                        double* __restrict out, int nb) {
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = std::fabs(x) <= 700.0;
    special |= ok ? 0 : 1;
    out[i] = wasm_math::exp_normal(ok ? x : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(std::fabs(x) <= 700.0)) out[i] = std::exp(x);
    }
  }
}
#elif defined(__x86_64__) && !defined(__AVX2__)
[[gnu::noinline]] inline void block_log(const double* in, double* out, int nb) {
  for (int i = 0; i < nb; ++i) out[i] = std::log(in[i]);
}
[[gnu::noinline]] inline void block_exp(const double* in, double* out, int nb) {
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
}
#else
[[gnu::noinline]] inline void block_log(const double* in, double* out, int nb) {
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).log();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log();
}
[[gnu::noinline]] inline void block_exp(const double* in, double* out, int nb) {
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
}
#endif

// log1p of a block's lanes through Eigen's packet log1p. Stan Math's log1p
// (aux kLog1pChecked) throws for x < -1: when a lane is below, the lanes run
// the scalar op in order, which raises the first one's error.
[[gnu::noinline]] inline void block_log1p(const double* in, double* out,
                                          int nb) {
  bool below = false;
  for (int i = 0; i < nb; ++i) below |= in[i] < -1.0;
  if (below)
    for (int i = 0; i < nb; ++i)
      out[i] = ir::unary_value_of<ir::UnaryOp::Log1p>(ir::kLog1pChecked, in[i]);
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
}

// Unchecked (noexcept) 64-lane log1p and pow for FOR_BLOCK SIMD lowering.
[[gnu::noinline]] inline void block_log1p_unchecked(const double* in,
                                                    double* out,
                                                    int nb) noexcept {
#if defined(__wasm_simd128__)
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double u = in[i];
    const bool ok = (u >= 0.0) & (u <= 1.0);
    special |= ok ? 0 : 1;
    const double r = wasm_math::log1p_unit(ok ? u : 0.0);
    out[i] = (u == 0.0) ? u : r;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double u = in[i];
      if (!(u >= 0.0 && u <= 1.0)) out[i] = std::log1p(u);
    }
  }
#elif defined(__x86_64__) && !defined(__AVX2__)
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(in[i]);
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
#endif
}

[[gnu::noinline]] inline void block_pow(const double* a, const double* b,
                                        double* out, int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = std::pow(a[i], b[i]);
}

// log1m of a block's lanes through Eigen's packet log1p(-x). Stan Math's
// log1m throws for x > 1: when a lane is above, the lanes run the scalar op
// in order, which raises the first one's error.
[[gnu::noinline]] inline void block_log1m(const double* in, double* out,
                                          int nb) {
  bool above = false;
  for (int i = 0; i < nb; ++i) above |= in[i] > 1.0;
  if (above)
    for (int i = 0; i < nb; ++i)
      out[i] = ir::unary_value_of<ir::UnaryOp::Log1m>(0u, in[i]);
  alignas(64) double neg[kB];
  STANLI_LANES
  for (int i = 0; i < nb; ++i) neg[i] = -in[i];
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(neg).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(neg, nb).log1p();
}

// Unchecked (noexcept) 64-lane log1m for FOR_BLOCK SIMD lowering (used only
// when kMayThrow is cleared).
[[gnu::noinline]] inline void block_log1m_unchecked(const double* in,
                                                    double* out,
                                                    int nb) noexcept {
#if defined(__wasm_simd128__)
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= -1.0) & (x < 1.0);
    special |= ok ? 0 : 1;
    const double xs = ok ? x : 0.0;
    const bool use_log = xs > 0.25;
    const double r_small = wasm_math::log1p_unit(use_log ? 0.0 : -xs);
    const double u1 = use_log ? (1.0 - xs) : 1.0;
    const double c = use_log ? ((1.0 - u1) - xs) : 0.0;
    const double r_large = wasm_math::log_normal(u1) + c / u1;
    const double r = use_log ? r_large : r_small;
    out[i] = (x == 0.0) ? -x : r;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= -1.0 && x < 1.0)) out[i] = std::log1p(-x);
    }
  }
#elif defined(__x86_64__) && !defined(__AVX2__)
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(-in[i]);
#else
  alignas(64) double neg[kB];
  STANLI_LANES
  for (int i = 0; i < nb; ++i) neg[i] = -in[i];
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(neg).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(neg, nb).log1p();
#endif
}

inline const double* lgamma_int_table() noexcept {
  static constexpr int kLgammaIntTableN = 513;
  static const auto kLgammaIntTable = []() {
    std::array<double, kLgammaIntTableN> t{};
    t[0] = std::numeric_limits<double>::infinity();
    for (int k = 1; k < kLgammaIntTableN; ++k)
      t[(size_t)k] = stan::math::lgamma(static_cast<double>(k));
    return t;
  }();
  return kLgammaIntTable.data();
}

inline void block_lgamma(const double* __restrict in, double* __restrict out,
                         int nb) noexcept {
  const double* __restrict tbl = lgamma_int_table();
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    if (__builtin_expect(x >= 1.0 && x < 512.0, 1)) {
      const int k = static_cast<int>(x);
      if (__builtin_expect(static_cast<double>(k) == x, 1)) {
        out[i] = tbl[(size_t)k];
        continue;
      }
    }
    out[i] = stan::math::lgamma(x);
  }
}

[[gnu::noinline]] inline void block_lbeta(const double* a, const double* b,
                                          double* out, int nb) noexcept {
  for (int i = 0; i < nb; ++i) {
    if (a[i] < 0.0 || b[i] < 0.0) {
      out[i] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    out[i] = stan::math::lbeta(a[i], b[i]);
  }
}

#if defined(__clang__) || defined(__GNUC__)
[[gnu::noinline, gnu::const]]
#endif
inline double stdlib_digamma(double x) noexcept {
  return stan::math::digamma(x);
}

[[gnu::noinline]] inline void block_digamma(const double* in, double* out,
                                            int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stdlib_digamma(in[i]);
}

// Composed exp_normal + log1p_unit: <= 3 ULP worst-case error (well within
// Stan's k=20 ULP contract), with exact scalar fallback for |x| > 700 or NaN.
[[gnu::noinline]] inline void block_log1p_exp(const double* in, double* out,
                                              int nb) noexcept {
#if defined(__wasm_simd128__)
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const double a = std::fabs(x);
    const bool ok = a <= 700.0;
    special |= ok ? 0 : 1;
    const double u = wasm_math::exp_normal(ok ? -a : 0.0);
    const double l = wasm_math::log1p_unit(u);
    out[i] = (x > 0.0 ? x : 0.0) + l;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 700.0)) out[i] = stan::math::log1p_exp(in[i]);
    }
  }
#else
  for (int i = 0; i < nb; ++i) out[i] = stan::math::log1p_exp(in[i]);
#endif
}

// Composed exp_normal + division: <= 4 ULP worst-case error (well within
// TESTING.md's k=20 scaled-error contract), with exact scalar fallback for
// |x| > 700 or NaN.
[[gnu::noinline]] inline void block_inv_logit(const double* in, double* out,
                                              int nb) noexcept {
#if defined(__wasm_simd128__)
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const double a = std::fabs(x);
    const bool ok = a <= 700.0;
    special |= ok ? 0 : 1;
    const double u = wasm_math::exp_normal(ok ? -a : 0.0);
    out[i] = (x >= 0.0 ? 1.0 : u) / (1.0 + u);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 700.0)) out[i] = stan::math::inv_logit(in[i]);
    }
  }
#else
  for (int i = 0; i < nb; ++i) out[i] = stan::math::inv_logit(in[i]);
#endif
}

// erfc of a block's lanes, isolated out of arithmetic loops so the surrounding
// arithmetic vectorizes under STANLI_LANES.
[[gnu::noinline]] inline void block_erfc(const double* in, double* out,
                                         int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = std::erfc(in[i]);
}

// Pullback of erfc(x) over a block's lanes using packet exp(-x^2) and the
// shared erfc_slope_from_exp Dekker square-error correction for |x| > 2.
[[gnu::noinline]] inline void block_erfc_pullback(const double* x,
                                                  const double* seed,
                                                  double* acc, int nb) {
  alignas(64) double neg_x2[kB], ex[kB];
  bool any_large = false;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    neg_x2[i] = -(x[i] * x[i]);
    any_large |= std::fabs(x[i]) > 2.0;
  }
  block_exp(neg_x2, ex, nb);
  if (!any_large) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double slope = ex[i] == 0.0 ? -0.0 : -(kTwoOverSqrtPi * ex[i]);
      acc[i] += seed[i] * slope;
    }
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i)
    acc[i] += seed[i] * erfc_slope_from_exp(x[i], ex[i]);
}

// The sum of a block's first m lanes: Eigen's reduction, a tree over its
// packets.
inline double block_sum(const double* v, int m) {
  if (m == kB) return Eigen::Map<const Eigen::Array<double, kB, 1>>(v).sum();
  return Eigen::Map<const Eigen::ArrayXd>(v, m).sum();
}

using AnyBlockPredFn = bool (*)(const double* const* xb, int nb);

// Whether fn(xb, nb) holds for any block of the first len elements of the
// arguments in mask: a block reads a real vector argument in place, a length-1
// argument from a buffer of copies, and an integer vector argument via a
// per-block int32->double conversion buffer, so that the predicate is one loop
// over its lanes at a unit stride, which vectorizes.
template <int K, int kI>
[[gnu::noinline]] bool any_block(const IntArgView* ia, const ArgView* ra,
                                 unsigned mask, int64_t len,
                                 AnyBlockPredFn fn) {
  alignas(64) double same[K][kB];
  const double* xb[K] = {};
  const int lanes = (int)std::min<int64_t>(kB, len);
  for (int k = 0; k < kI; ++k)
    if (((mask >> k) & 1) && ia[k].len == 1) {
      std::fill(same[k], same[k] + lanes, static_cast<double>(ia[k].data[0]));
      xb[k] = same[k];
    }
  for (int k = kI; k < K; ++k)
    if (((mask >> k) & 1) && ra[k - kI].len == 1) {
      std::fill(same[k], same[k] + lanes, ra[k - kI].data[0]);
      xb[k] = same[k];
    }
  bool any = false;
  for (int64_t n0 = 0; n0 < len; n0 += kB) {
    const int m = (int)std::min<int64_t>(kB, len - n0);
    for (int k = 0; k < kI; ++k)
      if (((mask >> k) & 1) && ia[k].len != 1) {
        STANLI_LANES
        for (int i = 0; i < m; ++i)
          same[k][i] = static_cast<double>(ia[k].data[n0 + i]);
        xb[k] = same[k];
      }
    for (int k = kI; k < K; ++k)
      if (((mask >> k) & 1) && ra[k - kI].len != 1)
        xb[k] = ra[k - kI].data + n0;
    any |= fn(xb, m);
  }
  return any;
}

constexpr int kMaxChecks = 6;
constexpr int kMaxPre = 64;

struct DensityCheckDesc {
  unsigned args;
  int name_idx;
  bool (*fails)(const double* x);
  AnyBlockPredFn fails_block;
  void (*check)(const double* x, double idx);
};

struct DensityDesc {
  const char* name;
  int n_terms;
  const unsigned* term_args;
  int n_checks;
  DensityCheckDesc checks[kMaxChecks];
  bool has_support;
  bool no_propto;
  bool multiplicative;
  unsigned norm_terms;
  double norm_sign;
  StdlibChecks checks_order;
  unsigned none_variant;
  void (*check_scalar)(const double* x);
  double (*support)(const double* x);
  AnyBlockPredFn outside_support_block;
  unsigned (*variant_fn)(unsigned keep, unsigned scalars);
  unsigned (*call_variant_fn)(unsigned keep, unsigned scalars);
  unsigned (*fallback_fn)(unsigned v);
  double (*element_val)(unsigned v, const double* x, const double* pre,
                        double* g, unsigned act);
  double (*element_grad)(unsigned v, const double* x, const double* pre,
                         double* g, unsigned act);
  PrologueFn (*prologue_val)(unsigned v);
  PrologueFn (*prologue_grad)(unsigned v);
  BlockFn (*block_val)(unsigned v);
  BlockFn (*block_grad)(unsigned v);
};

template <class F, int... cs>
void check_all_scalar_impl(const double* x, std::integer_sequence<int, cs...>) {
  (F::template check<cs>(x, 0.0), ...);
}

template <class F>
void check_all_scalar(const double* x) {
  check_all_scalar_impl<F>(x, std::make_integer_sequence<int, F::kChecks>{});
}

template <class F, int... cs>
constexpr DensityDesc make_density_desc_impl(
    std::integer_sequence<int, cs...>) {
  static_assert(F::kChecks <= kMaxChecks, "increase kMaxChecks");
  static_assert(F::kPre <= kMaxPre, "increase kMaxPre");
  DensityDesc d{};
  d.name = F::kName;
  d.n_terms = F::kTerms;
  d.term_args = F::kTermArgs;
  d.n_checks = F::kChecks;
  ((d.checks[cs] =
        DensityCheckDesc{
            F::kCheckArgs[cs],
            F::kCheckNames[cs],
            &F::template fails<cs>,
            &F::template fails_block<cs>,
            &F::template check<cs>,
        }),
   ...);
  d.has_support = F::kSupport;
  d.no_propto = detail::NoProptoTrait<F>::value;
  d.multiplicative = detail::MultiplicativeTrait<F>::value;
  d.norm_terms = detail::NormTermsTrait<F>::value;
  d.norm_sign = detail::NormSignTrait<F>::value;
  d.checks_order = stdlib_args(F::kName)->checks;
  d.none_variant = F::kNone;
  d.check_scalar = &check_all_scalar<F>;
  d.support = &F::support;
  d.outside_support_block = &F::outside_support_block;
  d.variant_fn = &F::variant;
  d.call_variant_fn = &F::call_variant;
  d.fallback_fn = &F::fallback;
  d.element_val = &F::template element<false>;
  d.element_grad = &F::template element<true>;
  d.prologue_val = &F::template prologue_fn<false>;
  d.prologue_grad = &F::template prologue_fn<true>;
  d.block_val = &F::template block_fn<false>;
  d.block_grad = &F::template block_fn<true>;
  return d;
}

template <int K, int kI>
[[gnu::noinline]] void density_fwd_impl(KernelCtx& ctx, const DensityDesc& d) {
  constexpr int kR = K - kI;
  constexpr unsigned kIntMask = kI > 0 ? ((1u << kI) - 1u) : 0u;
  IntArgView ia[kI > 0 ? kI : 1];
  if constexpr (kI == 1) {
    ia[0] = {ctx.idata, ctx.n_idata};
  } else if constexpr (kI == 2) {
    const IntGroups groups = int_groups(ctx.idata, ctx.n_idata, 2);
    if (!groups.group[0].scalar && !groups.group[1].scalar &&
        groups.group[0].count != groups.group[1].count)
      throw std::invalid_argument(std::string(d.name) +
                                  ": inputs do not have the same size");
    ia[0] = {groups.group[0].values, groups.group[0].count};
    ia[1] = {groups.group[1].values, groups.group[1].count};
  }
  ArgView ra[kR > 0 ? kR : 1];
  for (int r = 0; r < kR; ++r) ra[r] = {ctx.in[r].data, ctx.in[r].len};
  int64_t arg_len[K];
  int64_t N = 1;
  bool empty = false;
  for (int k = 0; k < kI; ++k) {
    arg_len[k] = ia[k].len;
    N = std::max(N, arg_len[k]);
    empty = empty || arg_len[k] == 0;
  }
  for (int r = 0; r < kR; ++r) {
    arg_len[kI + r] = ra[r].len;
    N = std::max(N, arg_len[kI + r]);
    empty = empty || arg_len[kI + r] == 0;
  }
  const DensityMode mode = density_mode(ctx);
  if (!mode.elementwise) {
    int64_t expected = 1;
    for (int k = 0; k < K; ++k) {
      if (arg_len[k] == 1) continue;
      if (expected == 1)
        expected = arg_len[k];
      else if (arg_len[k] != expected)
        throw std::invalid_argument(std::string(d.name) +
                                    ": inconsistent argument sizes");
    }
  }
  const bool grad = !values_only(ctx);
  const unsigned fam_active = static_cast<unsigned>(mode.active) << kI;
  unsigned keep = 0;
  if (d.no_propto) {
    keep = (1u << d.n_terms) - 1u;
  } else {
    for (int t = 0; t < d.n_terms; ++t)
      if (!mode.propto || (d.term_args[t] & fam_active) != 0) keep |= 1u << t;
  }
  const bool had_keep = keep != 0;
  double x[K], g[K];
  const auto load_k = [&](int k, int64_t n) {
    if (k < kI)
      x[k] = static_cast<double>(ia[k].data[ia[k].len == 1 ? 0 : n]);
    else
      x[k] = ra[k - kI].data[ra[k - kI].len == 1 ? 0 : n];
  };
  const auto load = [&](int64_t n) {
    for (int k = 0; k < K; ++k) load_k(k, n);
  };
  const bool run_checks =
      d.checks_order == StdlibChecks::First ||
      (!empty && (d.checks_order == StdlibChecks::AfterEmpty || had_keep));
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  if (!mode.elementwise && N == 1 && !empty) {
    load(0);
    if (run_checks) d.check_scalar(x);
    if (!had_keep || (d.has_support && d.support(x) == kNegInf)) {
      ctx.out.data[0] = !had_keep ? 0.0 : kNegInf;
      if (grad) std::fill(ctx.scratch, ctx.scratch + kR + 1, 0.0);
      return;
    }
    const unsigned all_scalar = (1u << K) - 1;
    const unsigned variant =
        keep ? d.variant_fn(keep, all_scalar) : d.none_variant;
    std::fill(g, g + K, 0.0);
    double val = 0.0;
    if (variant != d.none_variant) {
      val = grad ? d.element_grad(variant, x, nullptr, g, fam_active)
                 : d.element_val(variant, x, nullptr, g, fam_active);
    }
    ctx.out.data[0] = val;
    if (!grad) return;
    for (int r = 0; r < kR; ++r)
      ctx.scratch[r] = ((fam_active >> (kI + r)) & 1) ? g[kI + r] : 0.0;
    ctx.scratch[kR] = mode.active != 0 ? 1.0 : 0.0;
    return;
  }
  if (!mode.elementwise && run_checks) {
    for (int c = 0; c < d.n_checks; ++c) {
      const DensityCheckDesc& ch = d.checks[c];
      int64_t len = 1;
      for (int k = 0; k < K; ++k)
        if ((ch.args >> k) & 1) len = arg_len[k] == 1 ? len : arg_len[k];
      for (int k = 0; k < K; ++k)
        if ((ch.args >> k) & 1 && arg_len[k] == 0) len = 0;
      const bool named_vector = arg_len[ch.name_idx] != 1;
      const bool bad =
          len == 1 ? [&] {
            for (int k = 0; k < K; ++k)
              if ((ch.args >> k) & 1) load_k(k, 0);
            return ch.fails(x);
          }()
                   : any_block<K, kI>(ia, ra, ch.args, len, ch.fails_block);
      for (int64_t n = 0; bad && n < len; ++n) {
        for (int k = 0; k < K; ++k)
          if ((ch.args >> k) & 1) load_k(k, n);
        ch.check(x, named_vector ? (double)(n + 1) : 0.0);
      }
    }
  }
  const auto outside_support = [&]() {
    return d.has_support &&
           d.support(x) == -std::numeric_limits<double>::infinity();
  };
  const unsigned all_scalar = (1u << K) - 1;
  unsigned scalars = all_scalar;
  if (!mode.elementwise && N >= 8) {
    scalars = 0;
    for (int k = 0; k < K; ++k) scalars |= (arg_len[k] == 1 ? 1u : 0u) << k;
  }
  const unsigned variant = keep ? d.variant_fn(keep, scalars) : d.none_variant;
  const unsigned once =
      keep ? d.call_variant_fn(keep, scalars) : d.none_variant;
  double pre[kMaxPre];
  const auto element = [&]() {
    std::fill(g, g + K, 0.0);
    if (variant == d.none_variant) return 0.0;
    return grad ? d.element_grad(variant, x, pre, g, fam_active)
                : d.element_val(variant, x, pre, g, fam_active);
  };
  if (mode.elementwise) {
    const int64_t M = ctx.out.len;
    double* connected = ctx.scratch + (int64_t)kR * M;
    if (M >= 8) {
      bool fast_ok = true;
      if (run_checks) {
        for (int c = 0; c < d.n_checks && fast_ok; ++c) {
          const DensityCheckDesc& ch = d.checks[c];
          int64_t len = 1;
          for (int k = 0; k < K; ++k)
            if ((ch.args >> k) & 1) len = arg_len[k] == 1 ? len : arg_len[k];
          for (int k = 0; k < K; ++k)
            if ((ch.args >> k) & 1 && arg_len[k] == 0) len = 0;
          const bool bad =
              len == 1 ? [&] {
                for (int k = 0; k < K; ++k)
                  if ((ch.args >> k) & 1) load_k(k, 0);
                return ch.fails(x);
              }()
                       : any_block<K, kI>(ia, ra, ch.args, len, ch.fails_block);
          if (bad) fast_ok = false;
        }
      }
      if (fast_ok && had_keep && d.has_support) {
        if (any_block<K, kI>(ia, ra, (1u << K) - 1, M, d.outside_support_block))
          fast_ok = false;
      }
      if (fast_ok) {
        if (!had_keep) {
          std::fill(ctx.out.data, ctx.out.data + M, 0.0);
          if (grad) {
            std::fill(ctx.scratch, ctx.scratch + (int64_t)kR * M, 0.0);
            std::fill(connected, connected + M, mode.active != 0 ? 1.0 : 0.0);
          }
          return;
        }
        unsigned ew_scalars = 0;
        for (int k = 0; k < K; ++k)
          ew_scalars |= (arg_len[k] == 1 ? 1u : 0u) << k;
        unsigned ew_var = d.variant_fn(keep, ew_scalars);
        const unsigned ew_once = d.call_variant_fn(keep, ew_scalars);
        load(0);
        double once_val = 0.0;
        double once_g[K] = {};
        bool has_once = (ew_once != d.none_variant);
        if (has_once) {
          once_val = grad ? d.element_grad(ew_once, x, pre, once_g, fam_active)
                          : d.element_val(ew_once, x, pre, once_g, fam_active);
          bool once_fin = std::isfinite(once_val);
          if (grad && once_fin)
            for (int r = 0; r < kR; ++r)
              if (ra[r].len == 1 && ((fam_active >> (kI + r)) & 1) &&
                  !std::isfinite(once_g[kI + r]))
                once_fin = false;
          if (!once_fin) {
            has_once = false;
            once_val = 0.0;
            std::fill(once_g, once_g + K, 0.0);
            ew_var = d.variant_fn(keep, (1u << K) - 1);
          }
        }
        if (ew_var == d.none_variant) {
          std::fill(ctx.out.data, ctx.out.data + M, once_val);
          if (grad) {
            for (int r = 0; r < kR; ++r) {
              const double gv =
                  ((fam_active >> (kI + r)) & 1) ? once_g[kI + r] : 0.0;
              std::fill(ctx.scratch + (int64_t)r * M,
                        ctx.scratch + (int64_t)r * M + M, gv);
            }
            std::fill(connected, connected + M, mode.active != 0 ? 1.0 : 0.0);
          }
          return;
        }
        const auto ew_loop = [&](auto G) {
          constexpr bool kGrad = decltype(G)::value;
          const unsigned v = d.fallback_fn(ew_var);
          const BlockFn block = kGrad ? d.block_grad(v) : d.block_val(v);
          alignas(64) double xbuf[K][kB];
          alignas(64) double gb[K][kB];
          alignas(64) double lpb[kB];
          const double* xb[K];
          for (int k = 0; k < kI; ++k)
            if (ia[k].len == 1)
              std::fill(xbuf[k], xbuf[k] + kB,
                        static_cast<double>(ia[k].data[0]));
          for (int r = 0; r < kR; ++r)
            if (ra[r].len == 1)
              std::fill(xbuf[kI + r], xbuf[kI + r] + kB, ra[r].data[0]);
          const unsigned act = fam_active;
          const double conn_v = mode.active != 0 ? 1.0 : 0.0;
          for (int64_t n0 = 0; n0 < M; n0 += kB) {
            const int m = (int)std::min<int64_t>(kB, M - n0);
            const int nb = std::min(kB, (m + 3) & ~3);
            for (int k = 0; k < kI; ++k) {
              if (ia[k].len == 1) {
                xb[k] = xbuf[k];
              } else {
                STANLI_LANES
                for (int i = 0; i < m; ++i)
                  xbuf[k][i] = static_cast<double>(ia[k].data[n0 + i]);
                if (m < nb)
                  std::fill(xbuf[k] + m, xbuf[k] + nb,
                            static_cast<double>(ia[k].data[n0]));
                xb[k] = xbuf[k];
              }
            }
            for (int r = 0; r < kR; ++r) {
              const int k = kI + r;
              if (ra[r].len == 1) {
                xb[k] = xbuf[k];
              } else if (m == nb) {
                xb[k] = ra[r].data + n0;
              } else {
                std::copy(ra[r].data + n0, ra[r].data + n0 + m, xbuf[k]);
                std::fill(xbuf[k] + m, xbuf[k] + nb, ra[r].data[n0]);
                xb[k] = xbuf[k];
              }
            }

            block(xb, pre, lpb, gb, act, nb);
            double* __restrict outp = ctx.out.data + n0;
            if (has_once) {
              STANLI_LANES
              for (int i = 0; i < m; ++i) outp[i] = lpb[i] + once_val;
            } else {
              std::copy(lpb, lpb + m, outp);
            }
            if constexpr (kGrad) {
              for (int r = 0; r < kR; ++r) {
                double* __restrict sp = ctx.scratch + (int64_t)r * M + n0;
                if (!((act >> (kI + r)) & 1)) {
                  std::fill(sp, sp + m, 0.0);
                } else if (has_once && once_g[kI + r] != 0.0) {
                  const double og = once_g[kI + r];
                  STANLI_LANES
                  for (int i = 0; i < m; ++i) sp[i] = gb[kI + r][i] + og;
                } else {
                  std::copy(gb[kI + r], gb[kI + r] + m, sp);
                }
              }
              std::fill(connected + n0, connected + n0 + m, conn_v);
            }
          }
        };
        grad ? ew_loop(std::true_type{}) : ew_loop(std::false_type{});
        return;
      }
    }
    for (int64_t n = 0; n < M; ++n) {
      load(n);
      if (run_checks) d.check_scalar(x);
      if (had_keep && outside_support()) {
        ctx.out.data[n] = kNegInf;
        if (grad) {
          for (int r = 0; r < kR; ++r) ctx.scratch[(int64_t)r * M + n] = 0.0;
          connected[n] = 0.0;
        }
        continue;
      }
      ctx.out.data[n] = element();
      if (grad) {
        for (int r = 0; r < kR; ++r)
          ctx.scratch[(int64_t)r * M + n] =
              ((fam_active >> (kI + r)) & 1) ? g[kI + r] : 0.0;
        connected[n] = mode.active != 0 ? 1.0 : 0.0;
      }
    }
    return;
  }
  int64_t off[kR > 0 ? kR : 1], n_partials = 0;
  for (int r = 0; r < kR; ++r) {
    off[r] = n_partials;
    n_partials += ra[r].len;
  }
  const auto no_gradient = [&](double value) {
    ctx.out.data[0] = value;
    if (grad) {
      std::fill(ctx.scratch, ctx.scratch + n_partials, 0.0);
      ctx.scratch[n_partials] = 0.0;
    }
  };
  if (empty || !had_keep) return no_gradient(d.multiplicative ? 1.0 : 0.0);
  if constexpr (kI == 0) {
    if (d.multiplicative) {
      load(0);
      std::vector<double> p_all((size_t)N);
      std::vector<double> g_scalar[kR > 0 ? kR : 1];
      if (grad) {
        for (int r = 0; r < kR; ++r)
          if (((fam_active >> (kI + r)) & 1) && ra[r].len == 1)
            g_scalar[r].resize((size_t)N, 0.0);
      }
      const auto mult_loop = [&](auto G) {
        constexpr bool kGrad = decltype(G)::value;
        unsigned v = variant;
        if (const PrologueFn p =
                kGrad ? d.prologue_grad(v) : d.prologue_val(v)) {
          if (!p(x, pre)) v = d.fallback_fn(v);
        }
        const BlockFn block = kGrad ? d.block_grad(v) : d.block_val(v);
        alignas(64) double xbuf[K][kB];
        alignas(64) double gb[K][kB];
        alignas(64) double lpb[kB];
        const double* xb[K];
        for (int r = 0; r < kR; ++r)
          if (ra[r].len == 1)
            std::fill(xbuf[kI + r], xbuf[kI + r] + kB, ra[r].data[0]);
        const unsigned act = fam_active;
        for (int64_t n0 = 0; n0 < N; n0 += kB) {
          const int m = (int)std::min<int64_t>(kB, N - n0);
          const int nb = std::min(kB, (m + 3) & ~3);
          for (int r = 0; r < kR; ++r) {
            const int k = kI + r;
            if (ra[r].len == 1) {
              xb[k] = xbuf[k];
            } else if (m == nb) {
              xb[k] = ra[r].data + n0;
            } else {
              std::copy(ra[r].data + n0, ra[r].data + n0 + m, xbuf[k]);
              std::fill(xbuf[k] + m, xbuf[k] + nb, ra[r].data[n0]);
              xb[k] = xbuf[k];
            }
          }
          if constexpr (kGrad)
            for (int r = 0; r < kR; ++r)
              if ((act >> (kI + r)) & 1)
                std::fill(gb[kI + r], gb[kI + r] + nb, 0.0);
          block(xb, pre, lpb, gb, act, nb);
          std::copy(lpb, lpb + m, p_all.data() + n0);
          if constexpr (kGrad) {
            for (int r = 0; r < kR; ++r) {
              if (!((act >> (kI + r)) & 1)) continue;
              if (ra[r].len == 1)
                std::copy(gb[kI + r], gb[kI + r] + m, g_scalar[r].data() + n0);
              else
                std::copy(gb[kI + r], gb[kI + r] + m,
                          ctx.scratch + off[r] + n0);
            }
          }
        }
      };
      grad ? mult_loop(std::true_type{}) : mult_loop(std::false_type{});
      double P = 1.0;
      bool has_nan = false;
      for (int64_t i = 0; i < N; ++i) {
        const double pi = p_all[(size_t)i];
        if (std::isnan(pi)) has_nan = true;
        P *= pi;
      }
      if (has_nan || std::isnan(P)) {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        ctx.out.data[0] = kNaN;
        if (grad) {
          for (int r = 0; r < kR; ++r) {
            const double v = ((fam_active >> (kI + r)) & 1) ? kNaN : 0.0;
            std::fill(ctx.scratch + off[r], ctx.scratch + off[r] + ra[r].len,
                      v);
          }
          ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
        }
        return;
      }
      ctx.out.data[0] = P;
      if (!grad) return;
      // Exclusive products excl[i] = prod_{j != i} p_all[j] in scaled
      // (mantissa, int64_t exponent) form via std::frexp / std::ldexp:
      // preserves representable gradients even when both the total product P
      // and the exclusive product underflow in double before multiplying by a
      // large local derivative, and handles 0/1/2+ zero factors without
      // division.
      struct ScaledProd {
        double m = 1.0;
        int64_t e = 0;
        bool zero = false;
        void mul(double x) {
          if (zero || x == 0.0) {
            zero = true;
            m = 0.0;
            e = 0;
            return;
          }
          if (!std::isfinite(x)) {
            m *= x;
            return;
          }
          int ex = 0;
          const double mx = std::frexp(x, &ex);
          m *= mx;
          e += ex;
          int em = 0;
          m = std::frexp(m, &em);
          e += em;
        }
      };
      std::vector<double> excl_m((size_t)N, 1.0);
      std::vector<int64_t> excl_e((size_t)N, 0);
      std::vector<uint8_t> excl_z((size_t)N, 0);
      ScaledProd pref;
      for (int64_t i = 0; i < N; ++i) {
        excl_m[(size_t)i] = pref.m;
        excl_e[(size_t)i] = pref.e;
        excl_z[(size_t)i] = pref.zero ? 1 : 0;
        pref.mul(p_all[(size_t)i]);
      }
      ScaledProd suff;
      for (int64_t i = N - 1; i >= 0; --i) {
        if (excl_z[(size_t)i] || suff.zero) {
          excl_z[(size_t)i] = 1;
          excl_m[(size_t)i] = 0.0;
          excl_e[(size_t)i] = 0;
        } else {
          double m = excl_m[(size_t)i] * suff.m;
          int64_t e = excl_e[(size_t)i] + suff.e;
          if (std::isfinite(m)) {
            int em = 0;
            m = std::frexp(m, &em);
            e += em;
          }
          excl_m[(size_t)i] = m;
          excl_e[(size_t)i] = e;
        }
        suff.mul(p_all[(size_t)i]);
      }
      const auto mul_scaled = [](double em, int64_t ee, uint8_t ez,
                                 double gval) -> double {
        if (ez) return 0.0;
        if (gval == 0.0 || !std::isfinite(gval) || !std::isfinite(em)) {
          return em * gval;
        }
        int eg = 0;
        const double mg = std::frexp(gval, &eg);
        const int64_t te = ee + eg;
        const double prod = em * mg;
        if (te > 2048) {
          return std::copysign(std::numeric_limits<double>::infinity(), prod);
        }
        if (te < -2048) return std::copysign(0.0, prod);
        return std::ldexp(prod, static_cast<int>(te));
      };
      for (int r = 0; r < kR; ++r) {
        if (!((fam_active >> (kI + r)) & 1)) continue;
        if (ra[r].len == 1) {
          CompensatedSum cs;
          for (int64_t i = 0; i < N; ++i) {
            if (!excl_z[(size_t)i]) {
              cs.add(mul_scaled(excl_m[(size_t)i], excl_e[(size_t)i], 0,
                                g_scalar[r][(size_t)i]));
            }
          }
          ctx.scratch[off[r]] = cs.value();
        } else {
          for (int64_t i = 0; i < N; ++i) {
            ctx.scratch[off[r] + i] =
                mul_scaled(excl_m[(size_t)i], excl_e[(size_t)i],
                           excl_z[(size_t)i], ctx.scratch[off[r] + i]);
          }
        }
      }
      ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
      return;
    }
  }
  if (d.has_support) {
    const bool outside =
        any_block<K, kI>(ia, ra, (1u << K) - 1, N, d.outside_support_block);
    if (outside) return no_gradient(kNegInf);
  }
  load(0);
  unsigned run_variant = variant;
  bool used_once = false;
  CompensatedSum lp, gs[kR > 0 ? kR : 1];
  if (once != d.none_variant) {
    std::fill(g, g + K, 0.0);
    const double v = grad ? d.element_grad(once, x, pre, g, fam_active)
                          : d.element_val(once, x, pre, g, fam_active);
    const double nv = (double)N * v;
    bool once_fin = std::isfinite(nv);
    if (grad && once_fin)
      for (int r = 0; r < kR; ++r)
        if (ra[r].len == 1 && ((fam_active >> (kI + r)) & 1) &&
            !std::isfinite((double)N * g[kI + r]))
          once_fin = false;
    if (once_fin) {
      used_once = true;
      lp.add(nv);
      if (grad)
        for (int r = 0; r < kR; ++r)
          if (ra[r].len == 1) gs[r].add((double)N * g[kI + r]);
    } else {
      // Non-finite scalar-only term or derivative (e.g. subnormal scale):
      // evaluate all terms together without splitting.
      run_variant = keep ? d.variant_fn(keep, all_scalar) : d.none_variant;
    }
  }
  if (run_variant == d.none_variant) {
    if (grad)
      for (int r = 0; r < kR; ++r)
        if (ra[r].len != 1)
          std::fill(ctx.scratch + off[r], ctx.scratch + off[r] + N, 0.0);
  }
  const auto loop = [&](auto G, unsigned start_v, bool allow_prologue,
                        bool allow_retry) {
    constexpr bool kGrad = decltype(G)::value;
    unsigned v = start_v;
    bool used_prologue = false;
    if (allow_prologue) {
      if (const PrologueFn p = kGrad ? d.prologue_grad(v) : d.prologue_val(v)) {
        if (p(x, pre))
          used_prologue = true;
        else
          v = d.fallback_fn(v);
      }
    }
    const BlockFn block = kGrad ? d.block_grad(v) : d.block_val(v);
    alignas(64) double xbuf[K][kB];
    alignas(64) double gb[K][kB];
    alignas(64) double lpb[kB];
    const double* xb[K];
    for (int k = 0; k < kI; ++k)
      if (ia[k].len == 1)
        std::fill(xbuf[k], xbuf[k] + kB, static_cast<double>(ia[k].data[0]));
    for (int r = 0; r < kR; ++r)
      if (ra[r].len == 1)
        std::fill(xbuf[kI + r], xbuf[kI + r] + kB, ra[r].data[0]);
    CompensatedSum l = lp, s[kR > 0 ? kR : 1];
    for (int r = 0; r < kR; ++r) s[r] = gs[r];
    const unsigned act = fam_active;
    for (int64_t n0 = 0; n0 < N; n0 += kB) {
      const int m = (int)std::min<int64_t>(kB, N - n0);
      const int nb = std::min(kB, (m + 3) & ~3);
      for (int k = 0; k < kI; ++k) {
        if (ia[k].len == 1) {
          xb[k] = xbuf[k];
        } else {
          STANLI_LANES
          for (int i = 0; i < m; ++i)
            xbuf[k][i] = static_cast<double>(ia[k].data[n0 + i]);
          if (m < nb)
            std::fill(xbuf[k] + m, xbuf[k] + nb,
                      static_cast<double>(ia[k].data[n0]));
          xb[k] = xbuf[k];
        }
      }
      for (int r = 0; r < kR; ++r) {
        const int k = kI + r;
        if (ra[r].len == 1) {
          xb[k] = xbuf[k];
        } else if (m == nb) {
          xb[k] = ra[r].data + n0;
        } else {
          std::copy(ra[r].data + n0, ra[r].data + n0 + m, xbuf[k]);
          std::fill(xbuf[k] + m, xbuf[k] + nb, ra[r].data[n0]);
          xb[k] = xbuf[k];
        }
      }

      block(xb, pre, lpb, gb, act, nb);
      l.add(block_sum(lpb, m));
      if constexpr (kGrad) {
        for (int r = 0; r < kR; ++r) {
          if (!((act >> (kI + r)) & 1)) continue;
          if (ra[r].len == 1)
            s[r].add(block_sum(gb[kI + r], m));
          else
            std::copy(gb[kI + r], gb[kI + r] + m, ctx.scratch + off[r] + n0);
        }
      }
    }
    if (allow_retry &&
        ((used_prologue && v != d.fallback_fn(v)) || used_once)) {
      bool ok = std::isfinite(l.value());
      if constexpr (kGrad) {
        if (ok) {
          for (int r = 0; r < kR; ++r) {
            if (!((act >> (kI + r)) & 1)) continue;
            if (ra[r].len == 1) {
              if (!std::isfinite(s[r].value())) {
                ok = false;
                break;
              }
            } else {
              const double* p = ctx.scratch + off[r];
              for (int64_t i = 0; i < N; ++i) {
                if (!std::isfinite(p[i])) {
                  ok = false;
                  break;
                }
              }
              if (!ok) break;
            }
          }
        }
      }
      if (!ok) return false;
    }
    lp = l;
    for (int r = 0; r < kR; ++r) gs[r] = s[r];
    return true;
  };
  if (run_variant != d.none_variant) {
    const bool ok = grad ? loop(std::true_type{}, run_variant, true, true)
                         : loop(std::false_type{}, run_variant, true, true);
    if (!ok) {
      lp = CompensatedSum{};
      for (int r = 0; r < kR; ++r) gs[r] = CompensatedSum{};
      const unsigned fb =
          used_once ? (keep ? d.variant_fn(keep, all_scalar) : d.none_variant)
                    : d.fallback_fn(run_variant);
      if (fb != d.none_variant) {
        grad ? loop(std::true_type{}, fb, false, false)
             : loop(std::false_type{}, fb, false, false);
      }
    }
  }
  ctx.out.data[0] = lp.value();
  if (!grad) return;
  for (int r = 0; r < kR; ++r)
    if (ra[r].len == 1) ctx.scratch[off[r]] = gs[r].value();
  ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
}

template <class F>
void density_fwd(KernelCtx& ctx) {
  static constexpr DensityDesc kDesc =
      make_density_desc_impl<F>(std::make_integer_sequence<int, F::kChecks>{});
  density_fwd_impl<F::kArgs, detail::IntArgsTrait<F>::value>(ctx, kDesc);
}

}  // namespace stdlib
}  // namespace stanli

#endif
