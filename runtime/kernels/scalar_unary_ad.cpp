// trigamma, the one-argument function whose derivative is not a formula.
//
// Everything else with one argument lives in STANLI_SCALAR_UNARY_LIST
// (optable.hpp), where the pullback is written out. trigamma cannot join
// them: Stan Math computes it with Schneider's AS121 (a recurrence whose
// length depends on the argument, then a Laurent tail, and the reflection
// formula below zero) and differentiates that algorithm through its tape
// rather than evaluating the tetragamma function. trigamma_adj below is that
// tape's reverse sweep written out in double: the same partial for each
// operation, and the adjoints summed in the order the sweep sums them (the
// tail first, then down the recurrence). It needs no tape, and it agrees with
// the taped derivative to the last bit in the cases the tests check. The
// forward is the prim double call.
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/trigamma.hpp>

#include <cmath>

namespace stanli {
namespace {

// The adjoint that Stan Math's trigamma_impl(var x) gives x when its result
// has adjoint g.
double trigamma_adj(double x, double g) {
  constexpr double small = 0.0001;
  constexpr double large = 5.0;
  constexpr double b2 = 1.0 / 6.0;
  constexpr double b4 = -1.0 / 30.0;
  constexpr double b6 = 1.0 / 42.0;
  constexpr double b8 = -1.0 / 30.0;
  const double pi = stan::math::pi();
  // Negative integers and zero: a constant infinity.
  if (x <= 0.0 && std::floor(x) == x) return 0.0;
  if (x <= 0 && std::floor(x) != x) {
    // value = -trigamma_impl(-x + 1.0) + square(pi / sin(-pi * x)).
    const double a = -pi * x;
    const double sn = std::sin(a);
    const double q = pi / sn;
    const double q_adj = g * 2.0 * q;
    const double sn_adj = -(q_adj * pi / (sn * sn));
    const double a_adj = sn_adj * std::cos(a);
    double x_adj = a_adj * -pi;
    x_adj -= trigamma_adj(-x + 1.0, -g);
    return x_adj;
  }
  // inv_square(x): x.adj -= 2 * adj / x^3.
  if (x <= small) return -(2 * g / (x * x * x));
  // The recurrence, value += inv_square(z) and z += 1 while z < large, has
  // at most five steps for x > small.
  double zs[8];
  int steps = 0;
  double z = x;
  while (z < large) {
    zs[steps++] = z;
    z += 1.0;
  }
  // The Laurent tail, value += 0.5 * y + (1 + y * (b2 + y * (b4 + y * (b6 +
  // y * b8)))) / z with y = inv_square(z), operation by operation.
  const double y = 1.0 / (z * z);
  const double t2 = y * b8;
  const double t3 = b6 + t2;
  const double t5 = b4 + y * t3;
  const double t7 = b2 + y * t5;
  const double t9 = 1.0 + y * t7;
  // Reverse: (...) / z, then the nested products, then 0.5 * y.
  const double t9_adj = g / z;
  double z_adj = -(g * t9 / (z * z));
  const double t7_adj = y * t9_adj;
  double y_adj = t7 * t9_adj;
  const double t5_adj = y * t7_adj;
  y_adj += t5 * t7_adj;
  const double t3_adj = y * t5_adj;
  y_adj += t3 * t5_adj;
  y_adj += t3_adj * b8;
  y_adj += g * 0.5;
  z_adj -= 2 * y_adj / (z * z * z);
  // Down the recurrence: each z passes its adjoint to the z before it, which
  // then takes the partial of its own inv_square term.
  for (int i = steps - 1; i >= 0; --i) {
    const double zi = zs[i];
    z_adj -= 2 * g / (zi * zi * zi);
  }
  return z_adj;
}

void trigamma_ufwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = stan::math::trigamma(ctx.in[0].data[i]);
}

void trigamma_ubwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.out.len;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = 0; i < n; ++i)
    ctx.in_adj[0].data[i] += trigamma_adj(ctx.in[0].data[i], dout[i]);
}

}  // namespace

void register_scalar_unary_ad_kernels() {
  register_kernel(OP_TRIGAMMA, Kernel{trigamma_ufwd, trigamma_ubwd, nullptr});
}

}  // namespace stanli
