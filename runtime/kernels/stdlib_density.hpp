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
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace stanli {
namespace stdlib {

struct ArgView {
  const double* data = nullptr;
  int64_t len = 0;
  Eigen::Map<const Eigen::VectorXd> vec() const {
    return Eigen::Map<const Eigen::VectorXd>(data, len);
  }
};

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
  // Summed, the whole arguments are checked first, as one Stan Math call
  // checks them; elementwise, each element is checked as one scalar call
  // checks it, so the first failing element raises its error.
  if (!mode.elementwise) F::check(a);
  const bool grad = !values_only(ctx);
  unsigned keep = 0;
  for (int t = 0; t < F::kTerms; ++t)
    if (!mode.propto || (F::kTermArgs[t] & mode.active) != 0) keep |= 1u << t;
  double x[K], g[K];
  const auto load = [&](int64_t n) {
    for (int k = 0; k < K; ++k) x[k] = a[k].data[a[k].len == 1 ? 0 : n];
  };
  // One element at x: its kept terms, lowered and emitted together, with
  // every term's partials added into g.
  const auto element = [&]() {
    std::fill(g, g + K, 0.0);
    return grad ? F::template element<true>(keep, x, g)
                : F::template element<false>(keep, x, g);
  };
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  if (mode.elementwise) {
    const int64_t M = ctx.out.len;
    double* connected = ctx.scratch + (int64_t)K * M;
    for (int64_t n = 0; n < M; ++n) {
      load(n);
      F::check_element(x);
      if (keep != 0 && F::outside_support(x)) {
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
    if (keep == 0 || F::outside_support(x)) {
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
  for (int64_t n = 0; n < N; ++n) {
    load(n);
    if (F::outside_support(x)) return no_gradient(kNegInf);
  }
  CompensatedSum lp, gs[K];
  for (int64_t n = 0; n < N; ++n) {
    load(n);
    lp.add(element());
    if (!grad) continue;
    for (int k = 0; k < K; ++k) {
      if (a[k].len == 1)
        gs[k].add(g[k]);
      else
        ctx.scratch[off[k] + n] = g[k];
    }
  }
  ctx.out.data[0] = lp.value();
  if (!grad) return;
  for (int k = 0; k < K; ++k)
    if (a[k].len == 1) ctx.scratch[off[k]] = gs[k].value();
  ctx.scratch[n_partials] = mode.active != 0 ? 1.0 : 0.0;
}

}  // namespace stdlib
}  // namespace stanli

#endif
