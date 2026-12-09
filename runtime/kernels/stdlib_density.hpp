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
// interpreter renders it, thrown as the interpreter throws it.
[[noreturn]] inline void reject(MessageError error,
                                std::initializer_list<const char*> chunks,
                                std::initializer_list<bool> integer,
                                std::initializer_list<double> values) {
  MessageSpec spec;
  spec.error = error;
  for (const char* c : chunks) spec.chunks.emplace_back(c);
  for (bool i : integer) {
    spec.shapes.emplace_back();
    spec.shapes.back().integer = i;
  }
  const std::vector<double> v(values);
  throw_message(error, render_message(
                           spec, v.size(),
                           [&](size_t k) -> const MessageShape& {
                             return spec.shapes[k];
                           },
                           [&](size_t k, int64_t) { return v[k]; }));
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
    for_each_check<F>(
        std::make_integer_sequence<int, F::kChecks>{}, [&](auto C) {
          constexpr int c = decltype(C)::value;
          int64_t len = 1;
          for (int k = 0; k < K; ++k)
            if ((F::kCheckArgs[c] >> k) & 1)
              len = a[k].len == 1 ? len : a[k].len;
          for (int k = 0; k < K; ++k)
            if ((F::kCheckArgs[c] >> k) & 1 && a[k].len == 0) len = 0;
          const bool named_vector = a[F::kCheckNames[c]].len != 1;
          for (int64_t n = 0; n < len; ++n) {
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
    for (int64_t n = 0; n < N; ++n) {
      load(n);
      if (outside_support()) return no_gradient(kNegInf);
    }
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
  // The accumulators, arguments and partials are locals of the loop, so
  // that the stores of partials to the scratch cannot alias them.
  const auto loop = [&](auto E, auto G) {
    using V = decltype(E);
    constexpr bool kGrad = decltype(G)::value;
    V::template prologue<kGrad>(x, pre);
    CompensatedSum l = lp, s[K];
    double xv[K], gv[K];
    const double* data[K];
    int64_t step[K];
    double* __restrict out[K];
    for (int k = 0; k < K; ++k) {
      s[k] = gs[k];
      data[k] = a[k].data;
      step[k] = a[k].len == 1 ? 0 : 1;
      out[k] = ctx.scratch + off[k];
    }
    const unsigned act = mode.active;
    for (int64_t n = 0; n < N; ++n) {
      for (int k = 0; k < K; ++k) xv[k] = data[k][n * step[k]];
      for (int k = 0; k < K; ++k) gv[k] = 0.0;
      l.add(V::template run<kGrad>(xv, pre, gv, act));
      if constexpr (kGrad) {
        for (int k = 0; k < K; ++k) {
          if (step[k] == 0)
            s[k].add(gv[k]);
          else
            out[k][n] = gv[k];
        }
      }
    }
    lp = l;
    for (int k = 0; k < K; ++k) gs[k] = s[k];
  };
  if (variant != F::kNone)
    F::visit(variant, [&](auto E) {
      grad ? loop(E, std::true_type{}) : loop(E, std::false_type{});
    });
  ctx.out.data[0] = lp.value();
  if (!grad) return;
  for (int k = 0; k < K; ++k)
    if (a[k].len == 1) ctx.scratch[off[k]] = gs[k].value();
  ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
}

}  // namespace stdlib
}  // namespace stanli

#endif
