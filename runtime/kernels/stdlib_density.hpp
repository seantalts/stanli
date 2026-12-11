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
#include <cmath>
#include <cstdint>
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
// they are faster than libm's (NEON; AVX2 builds), libm's otherwise (the
// SSE2 baseline of x86-64, where Eigen's packet log takes 4 ns an element
// and glibc's log 2.9), a whole block as a fixed-size array. The choice is
// the build's, so both engines take the same one.
#if defined(__x86_64__) && !defined(__AVX2__)
[[gnu::noinline]] inline void block_log(const double* in, double* out, int nb) {
  for (int i = 0; i < nb; ++i) out[i] = std::log(in[i]);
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
#endif
[[gnu::noinline]] inline void block_exp(const double* in, double* out, int nb) {
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
}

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
#if defined(__x86_64__) && !defined(__AVX2__)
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
#if defined(__x86_64__) && !defined(__AVX2__)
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

[[gnu::noinline]] inline void block_lgamma(const double* in, double* out,
                                           int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::lgamma(in[i]);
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

[[gnu::noinline]] inline void block_log1p_exp(const double* in, double* out,
                                              int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::log1p_exp(in[i]);
}

[[gnu::noinline]] inline void block_inv_logit(const double* in, double* out,
                                              int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::inv_logit(in[i]);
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
  const LpmfNormCache* norm = nullptr;
  if constexpr (kI > 0) {
    if (d.norm_terms != 0u && !mode.propto)
      norm = static_cast<const LpmfNormCache*>(ctx.udata);
  }
  const bool had_keep = keep != 0;
  const bool use_norm = norm != nullptr && (keep & d.norm_terms) != 0;
  if (use_norm) keep &= ~d.norm_terms;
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
    if (run_checks) {
      if (norm == nullptr) {
        d.check_scalar(x);
      } else {
        for (int c = 0; c < d.n_checks; ++c) {
          const DensityCheckDesc& ch = d.checks[c];
          if ((ch.args & ~kIntMask) == 0) continue;
          ch.check(x, 0.0);
        }
      }
    }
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
    if (use_norm) val += d.norm_sign * norm->per_elem[0];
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
      if (norm != nullptr && (ch.args & ~kIntMask) == 0) continue;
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
  if (!mode.elementwise && N > 1) {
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
    for (int64_t n = 0; n < M; ++n) {
      load(n);
      if (run_checks) {
        if (norm == nullptr) {
          d.check_scalar(x);
        } else {
          for (int c = 0; c < d.n_checks; ++c) {
            const DensityCheckDesc& ch = d.checks[c];
            if ((ch.args & ~kIntMask) == 0) continue;
            ch.check(x, 0.0);
          }
        }
      }
      if (had_keep && outside_support()) {
        ctx.out.data[n] = kNegInf;
        if (grad) {
          for (int r = 0; r < kR; ++r) ctx.scratch[(int64_t)r * M + n] = 0.0;
          connected[n] = 0.0;
        }
        continue;
      }
      double val = element();
      if (use_norm) val += d.norm_sign * norm->per_elem[(size_t)n];
      ctx.out.data[n] = val;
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
  CompensatedSum lp, gs[kR > 0 ? kR : 1];
  if (once != d.none_variant) {
    std::fill(g, g + K, 0.0);
    const double v = grad ? d.element_grad(once, x, pre, g, fam_active)
                          : d.element_val(once, x, pre, g, fam_active);
    lp.add((double)N * v);
    if (grad)
      for (int r = 0; r < kR; ++r)
        if (ra[r].len == 1) gs[r].add((double)N * g[kI + r]);
  }
  if (variant == d.none_variant) {
    if (grad)
      for (int r = 0; r < kR; ++r)
        if (ra[r].len != 1)
          std::fill(ctx.scratch + off[r], ctx.scratch + off[r] + N, 0.0);
    if (use_norm) lp.add(d.norm_sign * norm->sum);
  }
  const auto loop = [&](auto G) {
    constexpr bool kGrad = decltype(G)::value;
    unsigned v = variant;
    if (const PrologueFn p = kGrad ? d.prologue_grad(v) : d.prologue_val(v)) {
      if (!p(x, pre)) v = d.fallback_fn(v);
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
    const bool norm_in_loop = use_norm && !norm->fast_mode;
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
      if constexpr (kGrad)
        for (int r = 0; r < kR; ++r)
          if ((act >> (kI + r)) & 1)
            std::fill(gb[kI + r], gb[kI + r] + nb, 0.0);
      block(xb, pre, lpb, gb, act, nb);
      if (norm_in_loop) {
        const double* np = norm->per_elem.data() + n0;
        STANLI_LANES
        for (int i = 0; i < m; ++i) lpb[i] += d.norm_sign * np[i];
      }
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
    if (use_norm && norm->fast_mode) l.add(d.norm_sign * norm->sum);
    lp = l;
    for (int r = 0; r < kR; ++r) gs[r] = s[r];
  };
  if (variant != d.none_variant)
    grad ? loop(std::true_type{}) : loop(std::false_type{});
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
