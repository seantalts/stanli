// STANLI_SCALAR_BINARY_LIST ops vs the stan-math var overloads CmdStan's
// generated C++ would run: value and every gradient lane, bitwise, across
// the four shape combos (vv, vs, sv, ss). In-support inputs per function.
#include "expect.hpp"
#include "oplist.hpp"

#include <stanli/builtin_registry.hpp>
#include "oplist.hpp"
#include <stanli/optable.hpp>

#include <stan/math.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using stan::math::var;

// ULP budget for gradients, zero (bitwise) for every op but one. Stan Math
// has no var overload for log_modified_bessel_first_kind: its gradient is
// the reverse sweep of the prim template, and the kernel differentiates the
// same approximation in forward mode instead (or uses a direct positive-term
// power series for v > -1, z <= 100, which also differs by <= 2 ULP on lp and
// is closer to mpmath truth on vv/vs). The two round differently:
// up to 4 ULP per partial on the cases here, and 12 ULP where the aliased
// slot sums two partials that nearly cancel. test_novar_p2 measures both
// against an mpmath reference.
static uint64_t g_grad_ulps = 0;
static uint64_t g_val_ulps = 0;

static void expect_val(const std::string& what, double got, double want) {
  if (g_val_ulps == 0) {
    expect_eq(what, got, want);
    return;
  }
  if (!std::isfinite(got) || !std::isfinite(want)) {
    const bool same = (std::isnan(got) && std::isnan(want)) ||
                      (std::isinf(got) && std::isinf(want) &&
                       std::signbit(got) == std::signbit(want));
    expect_true(what + " non-finite class/sign agrees", same);
    return;
  }
  if (got == 0.0 && want == 0.0) {
    expect_true(what + " zero sign agrees",
                std::signbit(got) == std::signbit(want));
    return;
  }
  expect_ulp_measured("test_scalar_binary", what, got, want, g_val_ulps);
}

static void expect_grad(const std::string& what, double got, double want,
                        bool nan_ok = true) {
  if (g_grad_ulps == 0) {
    if (nan_ok)
      expect_eq_or_both_nan(what, got, want);
    else
      expect_eq(what, got, want);
    return;
  }
  if (!std::isfinite(got) || !std::isfinite(want)) {
    expect_true(what + " non-finite agrees",
                std::isfinite(got) == std::isfinite(want));
    return;
  }
  expect_ulp_measured("test_scalar_binary", what, got, want, g_grad_ulps);
}

// Exercise arbitrary upstream seeds and mixed activity through Stan's own
// weighted expression. An outer tape must survive both success and rejection;
// kernels must accumulate into existing adjoints, including aliased slots.
template <bool A0, bool A1, typename F>
static void check_seeded_scalar(const std::string& tag, uint16_t opcode,
                                double av, double bv, double seed, bool alias,
                                F&& f) {
  stan::math::nested_rev_autodiff outer;
  var sentinel = 2.0;
  var outer_result = sentinel * sentinel;
  double want_a = -0.0, want_b = -0.0;
  bool ref_threw = false;
  try {
    stan::math::nested_rev_autodiff reference;
    using T0 = std::conditional_t<A0, var, double>;
    using T1 = std::conditional_t<A1, var, double>;
    const T0 a(av);
    const T1 b(bv);
    var y = f(a, b);
    var weighted = 0.0;
    weighted += y * seed;
    stan::math::grad(weighted.vi_);
    if constexpr (A0) want_a += a.adj();
    if constexpr (A1) {
      if (alias)
        want_a += b.adj();
      else
        want_b += b.adj();
    }
  } catch (const std::domain_error&) {
    ref_threw = true;
  }
  double got_a = -0.0, got_b = -0.0, out = 0;
  stanli::KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {&av, 1};
  ctx.in[1] = {&bv, 1};
  ctx.in_adj[0] = {A0 ? &got_a : nullptr, 1};
  ctx.in_adj[1] = {A1 ? (alias ? &got_a : &got_b) : nullptr, 1};
  ctx.out = {&out, 1};
  ctx.out_adj = seed;
  bool got_threw = false;
  try {
    stanli::kernel(opcode).backward(ctx);
  } catch (const std::domain_error&) {
    got_threw = true;
  }
  expect_eq(tag + " rejection", got_threw, ref_threw);
  if (!ref_threw && !got_threw) {
    expect_grad(tag + " da", got_a, want_a);
    expect_grad(tag + " db", got_b, want_b);
    // Existing nonzero adjoints must accumulate on a subsequent invocation.
    if (std::isfinite(got_a) && std::isfinite(got_b)) {
      got_a = 0.25;
      got_b = -0.75;
      stanli::kernel(opcode).backward(ctx);
      // The alias case rounds twice, so its zero-seed oracle above is the
      // relevant contract; check nonzero accumulation with separate slots.
      if (!alias) {
        expect_grad(tag + " accumulate da", got_a, 0.25 + want_a);
        expect_grad(tag + " accumulate db", got_b, -0.75 + want_b);
      }
    }
  }
  expect_eq_or_both_nan(tag + " outer untouched", sentinel.adj(), 0.0);
  stan::math::grad(outer_result.vi_);
  expect_eq_or_both_nan(tag + " outer usable", sentinel.adj(), 4.0);
}

template <typename F>
static void check_seeds(const std::string& name, uint16_t opcode, double a,
                        double b, F&& f) {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double seed : {1.0, -0.7, 0.0, -0.0, inf, -inf, nan}) {
    check_seeded_scalar<true, true>(name + " vv", opcode, a, b, seed, false, f);
    check_seeded_scalar<true, false>(name + " vd", opcode, a, b, seed, false,
                                     f);
    check_seeded_scalar<false, true>(name + " dv", opcode, a, b, seed, false,
                                     f);
    check_seeded_scalar<true, true>(name + " alias", opcode, a, a, seed, true,
                                    f);
  }
}

template <bool A0, bool A1, typename F>
static void check_weighted_shape(const std::string& tag, uint16_t opcode,
                                 std::vector<double> av, std::vector<double> bv,
                                 const std::vector<double>& seeds, F&& f) {
  stan::math::nested_rev_autodiff nested;
  using T0 = std::conditional_t<A0, var, double>;
  using T1 = std::conditional_t<A1, var, double>;
  std::vector<T0> a(av.begin(), av.end());
  std::vector<T1> b(bv.begin(), bv.end());
  std::vector<var> outputs;
  for (size_t i = 0; i < seeds.size(); ++i)
    outputs.push_back(f(a[av.size() == 1 ? 0 : i], b[bv.size() == 1 ? 0 : i]));
  var weighted = 0.0;
  for (size_t i = 0; i < seeds.size(); ++i) weighted += outputs[i] * seeds[i];
  stan::math::grad(weighted.vi_);
  std::vector<double> ga(av.size(), -0.0), gb(bv.size(), -0.0);
  std::vector<double> out(seeds.size());
  stanli::KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {av.data(), static_cast<int64_t>(av.size())};
  ctx.in[1] = {bv.data(), static_cast<int64_t>(bv.size())};
  ctx.in_adj[0] = {A0 ? ga.data() : nullptr, ctx.in[0].len};
  ctx.in_adj[1] = {A1 ? gb.data() : nullptr, ctx.in[1].len};
  ctx.out = {out.data(), static_cast<int64_t>(out.size())};
  ctx.out_adj_vec = {const_cast<double*>(seeds.data()), ctx.out.len};
  stanli::kernel(opcode).backward(ctx);
  if constexpr (A0)
    for (size_t i = 0; i < a.size(); ++i)
      expect_eq_or_both_nan(tag + " da" + std::to_string(i), ga[i],
                            0.0 + a[i].adj());
  if constexpr (A1)
    for (size_t i = 0; i < b.size(); ++i)
      expect_eq_or_both_nan(tag + " db" + std::to_string(i), gb[i],
                            0.0 + b[i].adj());
}

template <typename F>
static void check_shape(const std::string& tag, uint16_t opcode,
                        const std::vector<double>& av,
                        const std::vector<double>& bv, F&& f) {
  const int64_t n = std::max((int64_t)av.size(), (int64_t)bv.size());
  auto r = stanli::testutil::run_op_sum(opcode, n, {av, bv}, {true, true});
  // Reference: scalar var call per lane, scalars shared -- the graph
  // stan-math's own scalar overloads build for the same expression.
  std::vector<var> a, b;
  for (double x : av) a.emplace_back(x);
  for (double x : bv) b.emplace_back(x);
  var lp = 0.0;
  for (int64_t i = 0; i < n; ++i)
    lp += f(a[av.size() == 1 ? 0 : i], b[bv.size() == 1 ? 0 : i]);
  lp.grad();
  expect_val(tag + " lp", r.value, lp.val());
  size_t gi = 0;
  for (const auto& x : a) {
    expect_grad(tag + " g" + std::to_string(gi), r.grad[gi], x.adj(), false);
    ++gi;
  }
  for (const auto& x : b) {
    expect_grad(tag + " g" + std::to_string(gi), r.grad[gi], x.adj(), false);
    ++gi;
  }
  stan::math::recover_memory();
}

template <typename F>
static void check_fn(const std::string& name, uint16_t opcode,
                     const std::vector<double>& av,
                     const std::vector<double>& bv, F&& f) {
  check_shape(name + " vv", opcode, av, bv, f);
  check_shape(name + " vs", opcode, av, {bv[0]}, f);
  check_shape(name + " sv", opcode, {av[0]}, bv, f);
  check_shape(name + " ss", opcode, {av[0]}, {bv[0]}, f);
}

// The int-argument half of the surface, STANLI_SCALAR_BINARY_INT_FIRST_LIST
// and its SECOND twin. stan-math takes the order/count/exponent as an int,
// so the reference passes an int too, and only the real side has a
// gradient: `iv` never appears in the expected adjoints.
template <typename F>
static void check_int_shape(const std::string& tag, uint16_t opcode,
                            bool int_first, const std::vector<double>& rv,
                            const std::vector<int>& iv, F&& f) {
  const int64_t n = std::max((int64_t)rv.size(), (int64_t)iv.size());
  // An int argument reaches a kernel through an ordinary double slot.
  const std::vector<double> id(iv.begin(), iv.end());
  auto r =
      int_first
          ? stanli::testutil::run_op_sum(opcode, n, {id, rv}, {false, true})
          : stanli::testutil::run_op_sum(opcode, n, {rv, id}, {true, false});
  std::vector<var> a;
  for (double x : rv) a.emplace_back(x);
  var lp = 0.0;
  for (int64_t i = 0; i < n; ++i)
    lp += f(a[rv.size() == 1 ? 0 : i], iv[iv.size() == 1 ? 0 : i]);
  lp.grad();
  expect_eq(tag + " lp", r.value, lp.val());
  for (size_t gi = 0; gi < a.size(); ++gi)
    expect_eq(tag + " g" + std::to_string(gi), r.grad[gi], a[gi].adj());
  stan::math::recover_memory();
}

template <typename F>
static void check_int_fn(const std::string& name, uint16_t opcode,
                         bool int_first, const std::vector<double>& rv,
                         const std::vector<int>& iv, F&& f) {
  check_int_shape(name + " vv", opcode, int_first, rv, iv, f);
  check_int_shape(name + " vs", opcode, int_first, rv, {iv[0]}, f);
  check_int_shape(name + " sv", opcode, int_first, {rv[0]}, iv, f);
  check_int_shape(name + " ss", opcode, int_first, {rv[0]}, {iv[0]}, f);
}

int main() {
  using namespace stanli;
  {
    auto r = stanli::testutil::run_op_sum(
        OP_CHOOSE, 4, {{5, 6, 7, 8}, {0, 1, 2, 3}}, {false, false});
    const double want = stan::math::choose(5, 0) + stan::math::choose(6, 1) +
                        stan::math::choose(7, 2) + stan::math::choose(8, 3);
    expect_eq("choose integer kernel", r.value, want);
  }
#define F(fn) \
  [](const var& x, const var& y) -> var { return stan::math::fn(x, y); }

  // Free-sign pairs.
  const std::vector<double> xs{0.5, -1.2, 2.0, 0.3};
  const std::vector<double> ys{1.5, 0.7, -0.4, 2.2};
  // Positive pairs, for the log-domain functions.
  const std::vector<double> ps{0.9, 1.7, 0.35, 2.4};
  const std::vector<double> qs{1.1, 0.6, 2.2, 0.8};
  // n >= k >= 0, for lchoose.
  const std::vector<double> ns{7.5, 4.0, 9.25, 6.0};
  const std::vector<double> ks{2.5, 1.0, 3.0, 0.5};
  // a > b elementwise AND against each other's first element, so every
  // broadcast shape stays inside log_inv_logit_diff's support.
  const std::vector<double> hi{1.5, 0.7, 2.0, 2.2};
  const std::vector<double> lo{0.5, -1.2, -0.4, 0.3};

  check_fn("atan2", OP_ATAN2, xs, ys, F(atan2));
  check_fn("beta", OP_BETA_FN, ps, qs, F(beta));
  check_fn("fdim", OP_FDIM, xs, ys, F(fdim));
  check_fn("fmax", OP_FMAX, xs, ys, F(fmax));
  check_fn("fmin", OP_FMIN, xs, ys, F(fmin));
  check_fn("fmod", OP_FMOD, xs, ys, F(fmod));
  check_fn("gamma_p", OP_GAMMA_P, ps, qs, F(gamma_p));
  check_fn("gamma_q", OP_GAMMA_Q, ps, qs, F(gamma_q));
  check_fn("hypot", OP_HYPOT, xs, ys, F(hypot));
  check_fn("hypergeometric_1F0", OP_HYPERGEOMETRIC_1F0, xs,
           {0.1, -0.5, 0.25, 0.75}, F(hypergeometric_1F0));
  check_fn("lbeta", OP_LBETA, ps, qs, F(lbeta));
  check_fn("lchoose", OP_LCHOOSE, ns, ks, F(binomial_coefficient_log));
  check_fn("lmultiply", OP_LMULTIPLY, xs, qs, F(lmultiply));
  check_fn("log_falling_factorial", OP_LOG_FALLING_FACTORIAL, ns, ks,
           F(log_falling_factorial));
  check_fn("log_inv_logit_diff", OP_LOG_INV_LOGIT_DIFF, hi, lo,
           F(log_inv_logit_diff));
  // log_bessel_i_series combines 3 block_math approximations with ~2.30x
  // cancellation at (v=0.9, z=1.1) (80-digit truth -0.34400543472442740);
  // CLANGARM64 Windows ARM64 rounds to 3 ULP, well inside the 10-ULP contract.
  g_val_ulps = 4;
  g_grad_ulps = 16;
  check_fn("log_modified_bessel_first_kind", OP_LOG_MODIFIED_BESSEL_1, ps, qs,
           F(log_modified_bessel_first_kind));
  g_val_ulps = 0;
  g_grad_ulps = 0;
  // Exercise the !A0 && A1 derivative-only fast path and series boundaries:
  // v -> -1+, negative-order stationary point (near-zero derivative),
  // factorial table edges (2, 20, 21), z = 100 / 100.1 boundary,
  // tiny/subnormal z (<= 1e-150, 1e-315, denorm_min), huge v, and
  // negative/tiny/huge seeds.
  {
    const std::pair<double, double> cases[] = {
        {-0.999, 0.5},  {-0.9, 1e-6},
        {-0.5, 2.0},    {-0.5, 0.771702},
        {2.0, 0.25},    {2.0, 10.0},
        {10.0, 5.0},    {20.0, 12.0},
        {21.0, 12.0},   {3.5, 100.0},
        {3.5, 100.1},   {2.0, 1e-150},
        {2.0, 1e-151},  {2.0, 1e-300},
        {2.0, 1e-315},  {2.0, std::numeric_limits<double>::denorm_min()},
        {1000.0, 50.0}, {10.0, 1e-12},
        {0.5, 99.9},    {1.5, 1.0 + 1e-9}};
    for (auto [v, z] : cases) {
      const std::string tag =
          "bessel_edge(" + std::to_string(v) + "," + std::to_string(z) + ")";
      // Forward value vs Stan Math (strict non-finite class/sign, <= 16 ULP
      // near extreme v -> -1+ / huge v, <= 2 ULP elsewhere).
      const double want_v = stan::math::log_modified_bessel_first_kind(v, z);
      double got_v = 0.0;
      stanli::KernelCtx fctx;
      fctx.n_in = 2;
      fctx.in[0] = {&v, 1};
      fctx.in[1] = {&z, 1};
      fctx.out = {&got_v, 1};
      stanli::kernel(OP_LOG_MODIFIED_BESSEL_1).forward(fctx);
      g_val_ulps = (v < 0.0 || v >= 20.0 || z >= 99.0) ? 16 : 2;
      expect_val(tag + " val", got_v, want_v);
      g_val_ulps = 0;

      // Compare !A0 && A1 (fast series) directly against A0 && A1 (dual path).
      double dz_only = 0.0, dv_both = 0.0, dz_both = 0.0, out = 0.0;
      stanli::KernelCtx b1;
      b1.n_in = 2;
      b1.in[0] = {&v, 1};
      b1.in[1] = {&z, 1};
      b1.in_adj[0] = {nullptr, 1};
      b1.in_adj[1] = {&dz_only, 1};
      b1.out = {&out, 1};
      b1.out_adj = 1.0;
      stanli::kernel(OP_LOG_MODIFIED_BESSEL_1).backward(b1);

      stanli::KernelCtx b2 = b1;
      b2.in_adj[0] = {&dv_both, 1};
      b2.in_adj[1] = {&dz_both, 1};
      stanli::kernel(OP_LOG_MODIFIED_BESSEL_1).backward(b2);

      // Finite, non-subnormal boundary cases agree tightly with A0 && A1.
      if (std::isfinite(dz_both) && std::isfinite(dz_only)) {
        const double denom = std::max(1.0, std::fabs(dz_both));
        expect_true(tag + " dv_only vs both",
                    std::fabs(dz_only - dz_both) <= 1e-12 * denom);
      } else {
        expect_true(tag + " dv_only nonfinite agrees",
                    (std::isnan(dz_only) && std::isnan(dz_both)) ||
                        (std::isinf(dz_only) && std::isinf(dz_both) &&
                         std::signbit(dz_only) == std::signbit(dz_both)));
      }
    }
    // Check negative / large seeds through !A0 && A1 (bypassing dual path when
    // z > 1e-150) and tiny z (falling back to dual path when z <= 1e-150).
    for (double seed : {-3.5, 1e-200, 1e200}) {
      g_grad_ulps = 16;
      check_seeded_scalar<false, true>(
          "bessel_dv_seed(" + std::to_string(seed) + ")",
          OP_LOG_MODIFIED_BESSEL_1, 5.0, 2.5, seed, false,
          F(log_modified_bessel_first_kind));
      check_seeded_scalar<false, true>(
          "bessel_dv_tiny(" + std::to_string(seed) + ")",
          OP_LOG_MODIFIED_BESSEL_1, 2.0, 1e-151, seed, false,
          F(log_modified_bessel_first_kind));
      g_grad_ulps = 0;
    }
  }
  check_fn("log_rising_factorial", OP_LOG_RISING_FACTORIAL, ps, qs,
           F(log_rising_factorial));
  check_fn("owens_t", OP_OWENS_T, xs, ys, F(owens_t));
#undef F

  // All affected functions, all activity masks, non-unit/non-finite seeds.
  // Some functions reject this common input: rejection and tape recovery
  // must agree too. The in-support shape checks above remain independent.
#define SEEDED(code, name, fn)                                                 \
  g_grad_ulps = code == OP_LOG_MODIFIED_BESSEL_1 ? 16 : 0;                     \
  check_seeds(#name, code, 1.5, 0.5, [](const auto& a, const auto& b) -> var { \
    return stan::math::fn(a, b);                                               \
  });                                                                          \
  g_grad_ulps = 0;
  STANLI_SCALAR_BINARY_LIST(SEEDED)
#undef SEEDED
  // Non-unit seeds must reach shared broadcast vars in reverse lane order.
  // Selection functions can return that same var directly for several lanes;
  // these weights distinguish reverse accumulation from a forward loop.
  const std::vector<double> weights{1e16, 1.0, -1e16, 0.5};
  const auto maximum = [](const auto& a, const auto& b) -> var {
    return stan::math::fmax(a, b);
  };
  const auto lmultiply = [](const auto& a, const auto& b) -> var {
    return stan::math::lmultiply(a, b);
  };
  check_weighted_shape<true, false>("fmax shared output", OP_FMAX, {2.0},
                                    {-1.0, -2.0, -3.0, -4.0}, weights, maximum);
  check_weighted_shape<false, true>("fmax shared right", OP_FMAX,
                                    {-1.0, -2.0, -3.0, -4.0}, {2.0}, weights,
                                    maximum);
  check_weighted_shape<true, true>("lmultiply broadcast", OP_LMULTIPLY, {1.5},
                                   {0.5, 1.0, 2.0, 3.0}, weights, lmultiply);
  check_weighted_shape<true, false>("lmultiply data", OP_LMULTIPLY,
                                    {1.5, 1.0, 2.0, 0.5}, {2.0}, weights,
                                    lmultiply);
  check_weighted_shape<false, true>("lmultiply parameter", OP_LMULTIPLY,
                                    {1.5, 1.0, 2.0, 0.5}, {2.0}, weights,
                                    lmultiply);
  check_weighted_shape<true, true>("empty output", OP_LMULTIPLY, {}, {}, {},
                                   lmultiply);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& values :
       std::vector<std::pair<double, double>>{{0.5, std::nextafter(1.0, 0.0)},
                                              {0.5, std::nextafter(-1.0, 0.0)},
                                              {0.5, 1.0},
                                              {0.5, -1.0},
                                              {0.5, 1.1},
                                              {0.5, -1.1},
                                              {0.5, inf},
                                              {0.5, nan},
                                              {nan, 0.25},
                                              {0.0, 0.0},
                                              {-2.0, 0.25}}) {
    check_seeds("hypergeometric_1F0 edge", OP_HYPERGEOMETRIC_1F0, values.first,
                values.second, [](const auto& a, const auto& b) -> var {
                  return stan::math::hypergeometric_1F0(a, b);
                });
  }
  for (const auto& values :
       std::vector<std::pair<double, double>>{{0.0, 0.0},
                                              {-0.0, 0.0},
                                              {1.0, 0.0},
                                              {1.0, inf},
                                              {inf, 2.0},
                                              {nan, 2.0},
                                              {2.0, nan},
                                              {2.0, -1.0}}) {
    check_seeds("lmultiply edge", OP_LMULTIPLY, values.first, values.second,
                [](const auto& a, const auto& b) -> var {
                  return stan::math::lmultiply(a, b);
                });
    check_seeds("fmax edge", OP_FMAX, values.first, values.second,
                [](const auto& a, const auto& b) -> var {
                  return stan::math::fmax(a, b);
                });
  }

  // fmax/fmin route adjoints without a tape (scalar_binary.cpp,
  // extremum_bwd). Their oracle is stan-math's own overload for each
  // activity mask: ties, signed zeros and NaN on either or both sides, with
  // finite, signed-zero and non-finite seeds and aliased adjoint slots.
  const auto minimum = [](const auto& a, const auto& b) -> var {
    return stan::math::fmin(a, b);
  };
  for (const auto& values :
       std::vector<std::pair<double, double>>{{0.0, -0.0},
                                              {-0.0, 0.0},
                                              {-0.0, -0.0},
                                              {2.0, 2.0},
                                              {-inf, -inf},
                                              {inf, inf},
                                              {nan, nan},
                                              {nan, -inf},
                                              {inf, nan}}) {
    check_seeds("fmax extremum", OP_FMAX, values.first, values.second, maximum);
    check_seeds("fmin extremum", OP_FMIN, values.first, values.second, minimum);
  }
  for (const auto& values : std::vector<std::pair<double, double>>{
           {0.0, 0.0}, {1.0, 0.0}, {nan, 2.0}, {2.0, nan}, {2.0, -1.0}})
    check_seeds("fmin edge", OP_FMIN, values.first, values.second, minimum);
  // Broadcast and elementwise shapes for every activity mask. Each vector
  // mixes a tie with the scalar, a NaN, a winner and a loser, so a broadcast
  // operand's sum depends on the lane order and on which overload breaks
  // the tie. The signed-zero vectors check that a -0.0 seed or lane cannot
  // leak into an adjoint that the tape would leave at +0.0.
  {
    const std::vector<std::pair<std::vector<double>, std::vector<double>>>
        cases{{{2.0}, {2.0, nan, 3.0, 1.0}},
              {{nan}, {1.0, nan, -1.0, 2.0}},
              {{0.0}, {-0.0, 0.0, -0.0, 1.0}},
              {{-0.0}, {0.0, -0.0, nan, -1.0}},
              {{2.0, nan, 3.0, -0.0}, {2.0, nan, nan, 0.0}}};
    const std::vector<std::vector<double>> seed_sets{
        weights, {-0.0, 1.0, -0.0, -1.0}, {1.0, nan, inf, -0.0}};
    int k = 0;
    for (const auto& [x, y] : cases) {
      for (const auto& seeds : seed_sets) {
        const std::string tag = "extremum shape " + std::to_string(k++);
        for (const bool flip : {false, true}) {
          const auto& a = flip ? y : x;
          const auto& b = flip ? x : y;
          const std::string t = tag + (flip ? " flip" : "");
          check_weighted_shape<true, true>(t + " fmax vv", OP_FMAX, a, b, seeds,
                                           maximum);
          check_weighted_shape<true, false>(t + " fmax vd", OP_FMAX, a, b,
                                            seeds, maximum);
          check_weighted_shape<false, true>(t + " fmax dv", OP_FMAX, a, b,
                                            seeds, maximum);
          check_weighted_shape<true, true>(t + " fmin vv", OP_FMIN, a, b, seeds,
                                           minimum);
          check_weighted_shape<true, false>(t + " fmin vd", OP_FMIN, a, b,
                                            seeds, minimum);
          check_weighted_shape<false, true>(t + " fmin dv", OP_FMIN, a, b,
                                            seeds, minimum);
        }
      }
    }
    check_weighted_shape<true, true>("fmax empty", OP_FMAX, {2.0}, {}, {},
                                     maximum);
    check_weighted_shape<true, true>("fmin empty", OP_FMIN, {}, {}, {},
                                     minimum);
  }
  // Every backward in the list is a closed-form rule now.
  expect_true("fmax mechanism",
              std::string(stanli::kernel(OP_FMAX).derivative_mechanism) ==
                  "closed form");
  expect_true("fmin mechanism",
              std::string(stanli::kernel(OP_FMIN).derivative_mechanism) ==
                  "closed form");
  expect_true("fdim mechanism",
              std::string(stanli::kernel(OP_FDIM).derivative_mechanism) ==
                  "closed form");

  // The int-argument functions. Domains: the second-kind Bessels and
  // lmgamma need a positive argument (lmgamma a positive one past
  // (k-1)/2), binary_log_loss a probability and a 0/1 outcome, and both
  // factorials a nonnegative count.
#define FI(fn) [](const var& x, int k) -> var { return stan::math::fn(k, x); }
  const std::vector<int> orders{0, 1, 2, 3};
  check_int_fn("bessel_first_kind", OP_BESSEL_1, true, xs, orders,
               FI(bessel_first_kind));
  check_int_fn("bessel_second_kind", OP_BESSEL_2, true, ps, orders,
               FI(bessel_second_kind));
  check_int_fn("modified_bessel_first_kind", OP_MODIFIED_BESSEL_1, true, xs,
               orders, FI(modified_bessel_first_kind));
  check_int_fn("modified_bessel_second_kind", OP_MODIFIED_BESSEL_2, true, ps,
               orders, FI(modified_bessel_second_kind));
  check_int_fn("binary_log_loss", OP_BINARY_LOG_LOSS, true,
               {0.2, 0.6, 0.35, 0.8}, {0, 1, 1, 0}, FI(binary_log_loss));
  check_int_fn("lmgamma", OP_LMGAMMA, true, {0.9, 1.7, 1.35, 2.4}, {1, 2, 1, 2},
               FI(lmgamma));
#undef FI
#define FI(fn) [](const var& x, int k) -> var { return stan::math::fn(x, k); }
  const std::vector<int> counts{0, 1, 2, 3};
  check_int_fn("falling_factorial", OP_FALLING_FACTORIAL, false, ps, counts,
               FI(falling_factorial));
  check_int_fn("rising_factorial", OP_RISING_FACTORIAL, false, ps, counts,
               FI(rising_factorial));
  check_int_fn("ldexp", OP_LDEXP, false, xs, {-2, 0, 1, 5}, FI(ldexp));
#undef FI

  // A matrix against an int array pairs n[i][j] with m(i, j), which is not
  // the flat pairing: the matrix is column-major and the array's trailing
  // extents are row-major. The lowering hands the kernel the leaf's rows
  // and cols to undo that (IntLane in kernels/scalar_binary.cpp). Distinct
  // exponents make a swapped pairing a factor of two, and the oracle is
  // stan-math's own (matrix, nested int vector) overload.
  {
    const std::vector<double> mcol{0.5, -1.25, 2.5, 0.75};  // column-major
    const std::vector<double> nrow{1, 3, -2, 4};            // row-major
    auto r = stanli::testutil::run_op_sum(OP_LDEXP, 4, {mcol, nrow},
                                          {true, false}, {2, 2});
    Eigen::Matrix<var, -1, -1> m(2, 2);
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) m(i, j) = mcol[j * 2 + i];
    const std::vector<std::vector<int>> nn{{1, 3}, {-2, 4}};
    auto out = stan::math::ldexp(m, nn);
    // Column-major, the order the graph's OP_SUM_VEC walks its lanes.
    var lp = 0.0;
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) lp += out(i, j);
    lp.grad();
    expect_eq("ldexp matrix-int lp", r.value, lp.val());
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i)
        expect_eq("ldexp matrix-int g" + std::to_string(j * 2 + i),
                  r.grad[j * 2 + i], m(i, j).adj());
    stan::math::recover_memory();
  }

  // A data argument must reach stan-math as a double, not a promoted var:
  // the var,double overloads of fmax and fmin give TIES to the var side,
  // and the var,var overloads give them to b. The conformance sweep hit
  // this through int arrays (int slots are always data) probed at exact
  // ties: fmax(2 + eps*theta, 2) at theta = 0.
  {
    auto r =
        stanli::testutil::run_op_sum(OP_FMAX, 1, {{2.0}, {2.0}}, {true, false});
    var a = 2.0;
    var lp = stan::math::fmax(a, 2.0);
    lp.grad();
    expect_eq("fmax tie-vs-data lp", r.value, lp.val());
    expect_eq("fmax tie-vs-data g0", r.grad[0], a.adj());
    stan::math::recover_memory();
  }
  {
    auto r =
        stanli::testutil::run_op_sum(OP_FMIN, 1, {{2.0}, {2.0}}, {true, false});
    var a = 2.0;
    var lp = stan::math::fmin(a, 2.0);
    lp.grad();
    expect_eq("fmin tie-vs-data lp", r.value, lp.val());
    expect_eq("fmin tie-vs-data g0", r.grad[0], a.adj());
    stan::math::recover_memory();
  }
  {
    // Data on the left, parameter on the right: dv overloads.
    auto r =
        stanli::testutil::run_op_sum(OP_FMAX, 1, {{2.0}, {2.0}}, {false, true});
    var b = 2.0;
    var lp = stan::math::fmax(2.0, b);
    lp.grad();
    expect_eq("fmax data-tie-v lp", r.value, lp.val());
    expect_eq("fmax data-tie-v g0", r.grad[0], b.adj());
    stan::math::recover_memory();
  }

  // Exhaustive Stan Math var oracle comparison for closed-form
  // OP_LOG_INV_LOGIT_DIFF backward across all edge cases (a == b, a < b,
  // a > b, +/-750, +/-inf, NaN, active lhs/rhs/both, and broadcast shapes).
  {
    auto expect_same = [](const std::string& label, double got, double want) {
      if (std::isnan(got) && std::isnan(want)) return;
      if (got == 0.0 && want == 0.0) return;
      expect_eq(label, got, want);
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> edges = {-inf, -750.0, -50.0, -2.0,  -1e-8, 0.0,
                                       1e-8, 2.0,    50.0,  750.0, inf,   qnan};
    for (double av : edges) {
      for (double bv : edges) {
        for (int mask = 1; mask <= 3; ++mask) {
          const bool act_a = (mask & 1) != 0;
          const bool act_b = (mask & 2) != 0;
          auto r = stanli::testutil::run_op_sum(OP_LOG_INV_LOGIT_DIFF, 1,
                                                {{av}, {bv}}, {act_a, act_b});
          var va = av, vb = bv;
          var lp = (act_a && act_b)
                       ? stan::math::log_inv_logit_diff(va, vb)
                       : (act_a ? stan::math::log_inv_logit_diff(va, bv)
                                : stan::math::log_inv_logit_diff(av, vb));
          lp.grad();
          const std::string tag = "log_inv_logit_diff(" + std::to_string(av) +
                                  "," + std::to_string(bv) +
                                  ") m=" + std::to_string(mask);
          expect_same(tag + " val", r.value, lp.val());
          size_t gi = 0;
          if (act_a) expect_same(tag + " ga", r.grad[gi++], va.adj());
          if (act_b) expect_same(tag + " gb", r.grad[gi++], vb.adj());
          stan::math::recover_memory();
        }
      }
    }
    // Broadcast scalar-vs-vector and vector-vs-scalar shapes
    const std::vector<double> va_vec = {3.5, 0.2, -1.5, 10.0, 0.0, -750.0};
    const std::vector<double> vb_vec = {1.2, -0.5, -3.0, 9.9, 0.0, -751.0};
    for (int shape = 0; shape < 3; ++shape) {
      const std::vector<double> lhs =
          (shape == 1) ? std::vector<double>{2.5} : va_vec;
      const std::vector<double> rhs =
          (shape == 2) ? std::vector<double>{-1.0} : vb_vec;
      const int64_t n = static_cast<int64_t>(va_vec.size());
      auto r = stanli::testutil::run_op_sum(OP_LOG_INV_LOGIT_DIFF, n,
                                            {lhs, rhs}, {true, true});
      std::vector<var> a_vars(lhs.begin(), lhs.end());
      std::vector<var> b_vars(rhs.begin(), rhs.end());
      var lp = 0.0;
      for (int64_t i = 0; i < n; ++i)
        lp += stan::math::log_inv_logit_diff(
            a_vars[lhs.size() == 1 ? 0 : (size_t)i],
            b_vars[rhs.size() == 1 ? 0 : (size_t)i]);
      lp.grad();
      const std::string tag =
          "log_inv_logit_diff bcast=" + std::to_string(shape);
      expect_same(tag + " val", r.value, lp.val());
      size_t gi = 0;
      for (size_t i = 0; i < a_vars.size(); ++i)
        expect_same(tag + " ga" + std::to_string(i), r.grad[gi++],
                    a_vars[i].adj());
      for (size_t i = 0; i < b_vars.size(); ++i)
        expect_same(tag + " gb" + std::to_string(i), r.grad[gi++],
                    b_vars[i].adj());
      stan::math::recover_memory();
    }
  }

  return finish("test_scalar_binary");
}
