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

#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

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

// erfc of a block's lanes, isolated out of arithmetic loops so the surrounding
// arithmetic vectorizes under STANLI_LANES.
[[gnu::noinline]] inline void block_erfc(const double* in, double* out,
                                         int nb) {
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

// Whether fn(xb, nb) holds for any block of the first len elements of the
// arguments in mask: a block reads a vector argument in place and a length-1
// argument from a buffer of copies, so that the predicate is one loop over
// its lanes at a unit stride, which vectorizes.
template <int K, class Fn>
inline bool any_block(const ArgView* a, unsigned mask, int64_t len, Fn fn) {
  alignas(64) double same[K][kB];
  const double* xb[K] = {};
  const int lanes = (int)std::min<int64_t>(kB, len);
  for (int k = 0; k < K; ++k)
    if ((mask >> k) & 1 && a[k].len == 1) {
      std::fill(same[k], same[k] + lanes, a[k].data[0]);
      xb[k] = same[k];
    }
  bool any = false;
  for (int64_t n0 = 0; n0 < len; n0 += kB) {
    const int m = (int)std::min<int64_t>(kB, len - n0);
    for (int k = 0; k < K; ++k)
      if ((mask >> k) & 1 && a[k].len != 1) xb[k] = a[k].data + n0;
    any |= fn(xb, m);
  }
  return any;
}

// fn(std::integral_constant<int, c>{}) for each check c of F, in order.
template <class F, class Fn, int... cs>
inline void for_each_check(std::integer_sequence<int, cs...>, Fn&& fn) {
  (fn(std::integral_constant<int, cs>{}), ...);
}

template <class F>
void density_fwd(KernelCtx& ctx) {
  constexpr int K = F::kArgs;
  ArgView a[K];
  int64_t N = 1;
  bool empty = false;
  for (int k = 0; k < K; ++k) {
    a[k] = {ctx.in[k].data, ctx.in[k].len};
    N = std::max(N, a[k].len);
    empty = empty || a[k].len == 0;
  }
  const DensityMode mode = density_mode(ctx);
  const bool grad = !values_only(ctx);
  unsigned keep = 0;
  for (int t = 0; t < F::kTerms; ++t)
    if (!mode.propto || (F::kTermArgs[t] & mode.active) != 0) keep |= 1u << t;
  double x[K], g[K];
  const auto load = [&](int64_t n) {
    for (int k = 0; k < K; ++k) x[k] = a[k].data[a[k].len == 1 ? 0 : n];
  };
  // Stan Math returns 0 for an empty argument, and for a propto call with
  // no autodiff argument; each family runs its checks before or after
  // these returns.
  constexpr StdlibChecks kOrder = stdlib_args(F::kName)->checks;
  const bool run_checks =
      kOrder == StdlibChecks::First ||
      (!empty && (kOrder == StdlibChecks::AfterEmpty || keep != 0));
  // Summed, each check runs over the whole arguments first, as one Stan
  // Math call runs it, naming an element of its first argument by its
  // 1-based index when that argument is a vector; a check of an empty
  // argument checks nothing. Elementwise, each element is checked as one
  // scalar call checks it.
  if (!mode.elementwise && run_checks)
    for_each_check<
        F>(std::make_integer_sequence<int, F::kChecks>{}, [&](auto C) {
      constexpr int c = decltype(C)::value;
      int64_t len = 1;
      for (int k = 0; k < K; ++k)
        if ((F::kCheckArgs[c] >> k) & 1) len = a[k].len == 1 ? len : a[k].len;
      for (int k = 0; k < K; ++k)
        if ((F::kCheckArgs[c] >> k) & 1 && a[k].len == 0) len = 0;
      const bool named_vector = a[F::kCheckNames[c]].len != 1;
      // First whether any element fails, without a branch per
      // element; only then the check, which raises the first failure.
      // One element (a scalar call): the predicate at it.
      const bool bad =
          len == 1
              ? [&] {
                  for (int k = 0; k < K; ++k)
                    if ((F::kCheckArgs[c] >> k) & 1) x[k] = a[k].data[0];
                  return F::template fails<c>(x);
                }()
              : any_block<K>(a, F::kCheckArgs[c], len, [](const double* const* xb, int nb) {
                  return F::template fails_block<c>(xb, nb);
                });
      for (int64_t n = 0; bad && n < len; ++n) {
        for (int k = 0; k < K; ++k)
          if ((F::kCheckArgs[c] >> k) & 1)
            x[k] = a[k].data[a[k].len == 1 ? 0 : n];
        F::template check<c>(x, named_vector ? (double)(n + 1) : 0.0);
      }
    });
  const auto outside_support = [&]() {
    return F::kSupport &&
           F::support(x) == -std::numeric_limits<double>::infinity();
  };
  // A summed call of more than one element runs the kept terms that read
  // only arguments of length 1 once and counts them N times (call_variant),
  // and the others per element (variant), whose ops that read only
  // arguments of length 1 run once, in the prologue, before the first
  // element. A call of one element runs every kept term, as does each
  // element of an elementwise call, which stands for one scalar call per
  // element and must give its bits, NaN signs included; the C++ compiler
  // does not keep NaN signs between two differently compiled copies of an
  // op.
  const unsigned all_scalar = (1u << K) - 1;
  unsigned scalars = all_scalar;
  if (!mode.elementwise && N > 1) {
    scalars = 0;
    for (int k = 0; k < K; ++k) scalars |= (a[k].len == 1 ? 1u : 0u) << k;
  }
  const unsigned variant = keep ? F::variant(keep, scalars) : F::kNone;
  const unsigned once = keep ? F::call_variant(keep, scalars) : F::kNone;
  double pre[F::kPre];
  // One element at x: its kept terms, lowered and emitted together, with
  // every term's partials added into g.
  const auto element = [&]() {
    std::fill(g, g + K, 0.0);
    if (variant == F::kNone) return 0.0;
    return grad ? F::template element<true>(variant, x, pre, g, mode.active)
                : F::template element<false>(variant, x, pre, g, mode.active);
  };
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  if (mode.elementwise) {
    const int64_t M = ctx.out.len;
    double* connected = ctx.scratch + (int64_t)K * M;
    for (int64_t n = 0; n < M; ++n) {
      load(n);
      if (run_checks)
        for_each_check<F>(
            std::make_integer_sequence<int, F::kChecks>{},
            [&](auto C) { F::template check<decltype(C)::value>(x, 0.0); });
      if (keep != 0 && outside_support()) {
        ctx.out.data[n] = kNegInf;
        if (grad) {
          for (int k = 0; k < K; ++k) ctx.scratch[(int64_t)k * M + n] = 0.0;
          connected[n] = 0.0;
        }
        continue;
      }
      ctx.out.data[n] = element();
      if (grad) {
        for (int k = 0; k < K; ++k) ctx.scratch[(int64_t)k * M + n] = g[k];
        connected[n] = mode.active != 0 ? 1.0 : 0.0;
      }
    }
    return;
  }
  // One element and every argument of length 1: the call of a scalar
  // density, often one per trip of a loop, without the loop's bookkeeping.
  if (N == 1 && !empty) {
    load(0);
    if (keep == 0 || outside_support()) {
      ctx.out.data[0] = keep == 0 ? 0.0 : kNegInf;
      if (grad) std::fill(ctx.scratch, ctx.scratch + K + 1, 0.0);
      return;
    }
    ctx.out.data[0] = element();
    if (!grad) return;
    std::copy(g, g + K, ctx.scratch);
    ctx.scratch[K] = mode.active != 0 ? 1.0 : 0.0;
    return;
  }
  int64_t off[K], n_partials = 0;
  for (int k = 0; k < K; ++k) {
    off[k] = n_partials;
    n_partials += a[k].len;
  }
  const auto no_gradient = [&](double value) {
    ctx.out.data[0] = value;
    if (grad) {
      std::fill(ctx.scratch, ctx.scratch + n_partials, 0.0);
      ctx.scratch[n_partials] = 0.0;
    }
  };
  if (empty || keep == 0) return no_gradient(0.0);
  if (F::kSupport) {
    const bool outside =
        any_block<K>(a, (1u << K) - 1, N, [](const double* const* xb, int nb) {
          return F::outside_support_block(xb, nb);
        });
    if (outside) return no_gradient(kNegInf);
  }
  load(0);
  CompensatedSum lp, gs[K];
  if (once != F::kNone) {
    // The terms that are the same at every element: once, times N.
    std::fill(g, g + K, 0.0);
    const double v =
        grad ? F::template element<true>(once, x, pre, g, mode.active)
             : F::template element<false>(once, x, pre, g, mode.active);
    lp.add((double)N * v);
    if (grad)
      for (int k = 0; k < K; ++k)
        if (a[k].len == 1) gs[k].add((double)N * g[k]);
  }
  if (variant == F::kNone && grad)
    for (int k = 0; k < K; ++k)
      if (a[k].len != 1)
        std::fill(ctx.scratch + off[k], ctx.scratch + off[k] + N, 0.0);
  // The elements, in a loop compiled for the variant. Its prologue runs
  // after the checks and the support have passed, so that it raises nothing
  // that the elements would not.
  // The elements in blocks of kB, in a loop compiled for the variant. A
  // block's lanes past the last element repeat its first element, and their
  // values and partials are dropped before the sums. The prologue runs after
  // the checks and the support have passed, so that it raises nothing that
  // the elements would not.
  const auto loop = [&](auto G) {
    constexpr bool kGrad = decltype(G)::value;
    unsigned v = variant;
    if (const PrologueFn p = F::template prologue_fn<kGrad>(v)) {
      if (!p(x, pre)) v = F::fallback(v);
    }
    const BlockFn block = F::template block_fn<kGrad>(v);
    // A block reads a vector argument in place, a length-1 argument from a
    // buffer of copies, and the last, partial block from a padded copy.
    alignas(64) double xbuf[K][kB];
    alignas(64) double gb[K][kB];
    alignas(64) double lpb[kB];
    const double* xb[K];
    for (int k = 0; k < K; ++k)
      if (a[k].len == 1) std::fill(xbuf[k], xbuf[k] + kB, a[k].data[0]);
    CompensatedSum l = lp, s[K];
    for (int k = 0; k < K; ++k) s[k] = gs[k];
    const unsigned act = mode.active;
    for (int64_t n0 = 0; n0 < N; n0 += kB) {
      // m elements, computed over nb lanes (m rounded up to a multiple of
      // 4), so that a short call does not run a whole block.
      const int m = (int)std::min<int64_t>(kB, N - n0);
      const int nb = std::min(kB, (m + 3) & ~3);
      for (int k = 0; k < K; ++k) {
        if (a[k].len == 1) {
          xb[k] = xbuf[k];
        } else if (m == nb) {
          xb[k] = a[k].data + n0;
        } else {
          std::copy(a[k].data + n0, a[k].data + n0 + m, xbuf[k]);
          std::fill(xbuf[k] + m, xbuf[k] + nb, a[k].data[n0]);
          xb[k] = xbuf[k];
        }
      }
      if constexpr (kGrad)
        for (int k = 0; k < K; ++k)
          if ((act >> k) & 1) std::fill(gb[k], gb[k] + nb, 0.0);
      block(xb, pre, lpb, gb, act, nb);
      l.add(block_sum(lpb, m));
      if constexpr (kGrad) {
        // An argument that is not autodiff has no partial: its scratch is
        // not read.
        for (int k = 0; k < K; ++k) {
          if (!((act >> k) & 1)) continue;
          if (a[k].len == 1)
            s[k].add(block_sum(gb[k], m));
          else
            std::copy(gb[k], gb[k] + m, ctx.scratch + off[k] + n0);
        }
      }
    }
    lp = l;
    for (int k = 0; k < K; ++k) gs[k] = s[k];
  };
  if (variant != F::kNone)
    grad ? loop(std::true_type{}) : loop(std::false_type{});
  ctx.out.data[0] = lp.value();
  if (!grad) return;
  for (int k = 0; k < K; ++k)
    if (a[k].len == 1) ctx.scratch[off[k]] = gs[k].value();
  ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
}

}  // namespace stdlib
}  // namespace stanli

#endif
