// The Wiener first-passage densities of runtime/kernels/wiener_math.hpp:
// the fixed hcubature, the classic density's analytic gradient, and the
// seven-parameter lane, each against Stan Math; then both kernels through an
// op list (shapes, activity, propto, argument checks).
#include "expect.hpp"
#include "oplist.hpp"

#include "../runtime/kernels/wiener_math.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace w = stanli::wiener;
using stan::math::var;
using stanli::OP_WIENER_LPDF;
using stanli::OP_WIENER_PACKED_LPDF;

// ---- hcubature -------------------------------------------------------------

// prod_i 1 / (1 + c x_i^2) on [0, 1]^dim; the integral is (atan(sqrt c) /
// sqrt c)^dim. The first rule misses a relative tolerance of 1e-6.
struct Bump {
  template <typename X>
  double operator()(const X& x, double c) const {
    if constexpr (std::is_arithmetic_v<std::decay_t<X>>) {
      return 1.0 / (1.0 + c * x * x);
    } else {
      double f = 1.0;
      for (Eigen::Index i = 0; i < x.size(); ++i) f /= 1.0 + c * x[i] * x[i];
      return f;
    }
  }
};
// 1 + x_0 x_1 (+ x_0 in one dimension): both rules are exact.
struct Bilinear {
  template <typename X>
  double operator()(const X& x, double c) const {
    if constexpr (std::is_arithmetic_v<std::decay_t<X>>)
      return 1.0 + c * x;
    else
      return 1.0 + c * x[0] * x[1];
  }
};

// lo for x_0 <= c, hi above. With c = k / 64 every box ends exact after a few
// splits, so every error estimate is exactly 0.
struct Step {
  template <typename X>
  double operator()(const X& x, double c, double lo, double hi) const {
    double x0;
    if constexpr (std::is_arithmetic_v<std::decay_t<X>>)
      x0 = x;
    else
      x0 = x[0];
    return x0 > c ? hi : lo;
  }
};

template <typename F>
static double upstream_hcubature(const F& f, int dim, double rel,
                                 int64_t* evals, int max_eval = 6000) {
  const auto counted = [&](const auto& x, double c) {
    ++*evals;
    return f(x, c);
  };
  return stan::math::hcubature(counted, std::make_tuple(25.0), dim,
                               Eigen::VectorXd(Eigen::VectorXd::Zero(dim)),
                               Eigen::VectorXd(Eigen::VectorXd::Ones(dim)),
                               max_eval, 0.0, rel);
}

static void test_hcubature() {
  for (int dim : {1, 2}) {
    const std::string d = " dim " + std::to_string(dim);
    const int per_box = dim == 1 ? 15 : 17;
    const Eigen::VectorXd a = Eigen::VectorXd::Zero(dim);
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(dim);
    const double exact = std::pow(std::atan(5.0) / 5.0, dim);

    // The pinned Stan Math tests copies of the error and value that its loop
    // never updates, so any integral that subdivides runs to max_eval. When
    // Stan Math fixes that, this fails: drop wiener::hcubature for it.
    int64_t up_evals = 0;
    const double up = upstream_hcubature(Bump{}, dim, 1e-6, &up_evals);
    expect_true("upstream hcubature runs to the cap" + d,
                up_evals > 6000 - 2 * per_box);
    expect_true("upstream hcubature converges too" + d,
                std::fabs(up - exact) <= 1e-6 * exact);

    // Stops once the error estimate meets the tolerance.
    w::CubatureStats fixed;
    const double got = w::hcubature(Bump{}, std::make_tuple(25.0), dim, a, b,
                                    6000, 0.0, 1e-6, &fixed);
    expect_true("hcubature meets its tolerance" + d,
                std::fabs(got - exact) <= 1e-6 * exact);
    expect_true("hcubature stops before the cap" + d,
                fixed.capped == 0 && fixed.calls == 1 &&
                    fixed.evaluations < up_evals / 2);
    std::printf("hcubature%s: %lld evaluations (upstream %lld), error %.3g\n",
                d.c_str(), (long long)fixed.evaluations, (long long)up_evals,
                std::fabs(got - exact) / exact);

    // An integral that the first rule meets: upstream's value, bitwise.
    w::CubatureStats first;
    int64_t first_up = 0;
    expect_eq("hcubature first rule matches upstream" + d,
              w::hcubature(Bilinear{}, std::make_tuple(25.0), dim, a, b, 6000,
                           0.0, 1e-6, &first),
              upstream_hcubature(Bilinear{}, dim, 1e-6, &first_up));
    expect_true("hcubature first rule: one box" + d,
                first.evaluations == per_box && first_up == per_box);

    // An unreachable tolerance stops at max_eval.
    w::CubatureStats capped;
    w::hcubature(Bump{}, std::make_tuple(25.0), dim, a, b, 600, 0.0, 1e-300,
                 &capped);
    expect_true("hcubature honours max_eval" + d,
                capped.capped == 1 && capped.evaluations <= 600 + 2 * per_box);
  }
}

// Steps whose boxes all end with an error estimate of exactly 0, while
// rounding leaves the running error a little above a tolerance of 0. The loop
// then splits a box with error 0 again. A copy that zeroed split boxes and
// kept them in the list picked the zeroed root box (index 0) and added its
// region a second time: the 2-D step at c = 0.109375 gave 26.70.
static void test_hcubature_exact_boxes() {
  struct Case {
    int dim;
    double c, lo, rel;
  };
  const Case cases[] = {
      {2, 0.109375, 0.0, 0.0},  // abs = rel = 0
      {2, 0.46875, 0.0, 0.0},
      {2, 0.265625, -(1 - 0.265625) / 0.265625, 1e-6},  // integral 0
      // Which signed steps go wrong depends on rounding. The tests build with
      // -ffp-contract=off, and there this one did (0.140625 did with FMA).
      {1, 0.796875, -(1 - 0.796875) / 0.796875, 1e-6},
  };
  for (const Case& k : cases) {
    const Eigen::VectorXd a = Eigen::VectorXd::Zero(k.dim);
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(k.dim);
    const double exact = k.lo * k.c + (1 - k.c);
    w::CubatureStats stats;
    const double got = w::hcubature(Step{}, std::make_tuple(k.c, k.lo, 1.0),
                                    k.dim, a, b, 6000, 0.0, k.rel, &stats);
    char name[96];
    std::snprintf(name, sizeof name, "hcubature step dim %d c %g rel %g", k.dim,
                  k.c, k.rel);
    expect_true(name, std::fabs(got - exact) <= 1e-12);
    if (std::fabs(got - exact) > 1e-12)
      std::printf("  %s: got %.17g, exact %.17g\n", name, got, exact);
    // Once every estimate is 0 the loop stops, instead of splitting exact
    // boxes until max_eval.
    expect_true(std::string(name) + " stops early",
                stats.capped == 0 && stats.evaluations < 1000);
    std::printf("%s: %lld evaluations\n", name, (long long)stats.evaluations);
  }
}

// ---- the classic four-parameter density -----------------------------------

struct Classic {
  double y, a, t, b, d;
};

// Stan Math's taped value and gradient.
static double classic_tape(const Classic& c, double* g) {
  stan::math::nested_rev_autodiff nested;
  var v[5] = {c.y, c.a, c.t, c.b, c.d};
  var lp = stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4]);
  stan::math::grad(lp.vi_);
  for (int k = 0; k < 5; ++k) g[k] = v[k].adj();
  return lp.val();
}

// The untruncated series and its derivatives (as wiener_math.hpp writes
// them), with far more terms than either series needs: the small-time series
// for x < 1, the large-time one above.
static void classic_untruncated(const Classic& c, double* g) {
  const double pi = stan::math::pi();
  const double x = (c.y - c.t) / (c.a * c.a), u = 1 - c.b;
  double s = 0, s_u = 0, s_x = 0, t_x, t_u;
  if (x < 1) {
    for (int k = -40; k <= 40; ++k) {
      const double z = u + 2.0 * k, e = std::exp(-z * z / (2 * x));
      s += z * e;
      s_u += (1 - z * z / x) * e;
      s_x += z * z * z * e / (2 * x * x);
    }
    t_x = s_x / s - 1.5 / x;
    t_u = s_u / s;
  } else {
    for (int k = 1; k <= 200; ++k) {
      const double e = std::exp(-k * k * pi * pi * x / 2);
      s += k * e * std::sin(k * pi * u);
      s_x -= k * k * k * pi * pi / 2 * e * std::sin(k * pi * u);
      s_u += k * k * pi * e * std::cos(k * pi * u);
    }
    t_x = s_x / s;
    t_u = s_u / s;
  }
  g[0] = t_x / (c.a * c.a) - c.d * c.d / 2;
  g[1] = c.d * u - 2 / c.a - 2 * x * t_x / c.a;
  g[2] = -g[0];
  g[3] = -c.d * c.a - t_u;
  g[4] = c.a * u - c.d * (c.y - c.t);
}

// Random points over both series and the switch between them: standardized
// time x = (y - t) / a^2 log-uniform on [1e-3, 50] (dense on [0.3, 1.5],
// where the series switch), beta in [0.01, 0.99], drift in [-6, 6].
static std::vector<Classic> classic_points(int n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u01(0, 1);
  std::vector<Classic> out;
  for (int i = 0; i < n; ++i) {
    const double a = std::exp(-1.5 + 3 * u01(rng));
    const double t = 0.05 + 0.5 * u01(rng);
    const double x = i % 2 ? std::exp(std::log(1e-3) + std::log(5e4) * u01(rng))
                           : 0.3 + 1.2 * u01(rng);
    out.push_back(
        {t + x * a * a, a, t, 0.01 + 0.98 * u01(rng), -6 + 12 * u01(rng)});
  }
  return out;
}

static void test_classic_series() {
  double worst_ulp = 0, worst_trunc = 0, worst_trunc_switch = 0;
  int compared = 0;
  for (const Classic& c : classic_points(40000, 11)) {
    double g[5], tape[5], exact[5];
    const double lp = w::wiener4_lpdf<true>(c.y, c.a, c.t, c.b, c.d, g);
    const double want = classic_tape(c, tape);
    // The same truncated sum in the same order: the same value.
    if (!same_bits(lp, want)) {
      expect_eq("classic value", lp, want);
      continue;
    }
    expect_eq("classic value only",
              w::wiener4_lpdf<false>(c.y, c.a, c.t, c.b, c.d, nullptr), lp);
    // The gradient differs from the tape's by rounding. Both lose the bits
    // of y - t that cancel, so the difference is measured in ULP of the
    // largest partial times kappa = y / (y - t).
    double largest = 0;
    for (double v : tape) largest = std::max(largest, std::fabs(v));
    const double kappa = c.y / (c.y - c.t);
    const double spacing = std::nextafter(largest, 1e308) - largest;
    for (int k = 0; k < 5; ++k)
      worst_ulp =
          std::max(worst_ulp, std::fabs(g[k] - tape[k]) / (spacing * kappa));
    ++compared;
    // Truncation: the derivative of the truncated sum against the
    // derivative of the series. Stan Math picks the term count for the
    // density's error, 1e-6; the derivative terms carry extra powers of k.
    classic_untruncated(c, exact);
    const double x = (c.y - c.t) / (c.a * c.a);
    for (int k = 0; k < 5; ++k) {
      const double e = std::fabs(g[k] - exact[k]) / std::max(1.0, largest);
      worst_trunc = std::max(worst_trunc, e);
      if (x > 0.5 && x < 0.8)
        worst_trunc_switch = std::max(worst_trunc_switch, e);
    }
  }
  // Measured 44.5 on x86-64 Linux (GCC). Against a long double
  // evaluation of the same truncated sum (random points, x in [1e-3, 50]),
  // the tape is off by up to 280 ULP of the largest partial and this gradient
  // by up to 349, this one being the closer of the two on 62% of partials.
  print_ulp_measure("test_wiener",
                    "classic gradient vs tape, ulp of largest times kappa",
                    worst_ulp, 64);
  expect_true("classic gradient within 64 kappa ulp of the largest partial",
              worst_ulp <= 64);
  expect_true("classic gradient compared on every point", compared == 40000);
  std::printf(
      "classic truncation: worst |error| / max(1, largest partial) %.3g "
      "(near the switch, x in (0.5, 0.8): %.3g)\n",
      worst_trunc, worst_trunc_switch);
  // Stan Math's own truncation error (the tape differentiates the same
  // truncated sum): measured 7.4e-6 for beta in [0.01, 0.99], worst on the
  // small-time side of the switch with beta near 0.
  expect_true(
      "classic derivative truncation below 1e-5 for beta in "
      "[0.01, 0.99]",
      worst_trunc < 1e-5);
}

// ---- the seven-parameter density ------------------------------------------

using Lane = std::array<double, 9>;  // y a t0 w v sv sw st0 precision

// Stan Math's hcubature, counting integrand evaluations.
struct UpstreamCubature {
  w::CubatureStats* stats = nullptr;
  template <typename F, typename P>
  double operator()(int, const F& f, const P& pars, int dim,
                    const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                    int max_eval, double abs_err, double rel_err) const {
    int64_t n = 0;
    const auto counted = [&](auto&&... args) {
      ++n;
      return f(args...);
    };
    const double r = stan::math::hcubature(counted, pars, dim, a, b, max_eval,
                                           abs_err, rel_err);
    if (stats) {
      stats->calls += 1;
      stats->evaluations += n;
      stats->capped += n > (dim == 1 ? 15 : 17);
    }
    return r;
  }
};
// The fixed hcubature converged far past the requested tolerance.
struct TightCubature {
  template <typename F, typename P>
  double operator()(int, const F& f, const P& pars, int dim,
                    const Eigen::VectorXd& a, const Eigen::VectorXd& b, int,
                    double abs_err, double rel_err) const {
    return w::hcubature(f, pars, dim, a, b, 2000000, abs_err, rel_err * 1e-4);
  }
};

static double full_tape(const Lane& l, double* g) {
  stan::math::nested_rev_autodiff nested;
  var v[8];
  for (int k = 0; k < 8; ++k) v[k] = l[k];
  var lp = stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4], v[5],
                                          v[6], v[7], l[8]);
  stan::math::grad(lp.vi_);
  for (int k = 0; k < 8; ++k) g[k] = v[k].adj();
  return lp.val();
}

// The conformance suite's centre, at both of its precisions, and lanes that
// subdivide: sw only, st0 only, both, and cm_ddm's worst (st0 reaching past
// y - t0, where the error estimate was 100 times too small).
static const Lane kConformance{1.5, 1.2, 0.2, 0.45, 0.1, 0.1, 0.1, 0.05, 1e-5};
static const std::vector<Lane> kLanes{
    kConformance,
    {1.5, 1.2, 0.2, 0.45, 0.1, 0.1, 0.1, 0.05, 1e-4},
    {0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0.7, 0, 1e-3},
    {0.62, 1.1, 0.3, 0.55, 2.1, 0.3, 0, 0.29, 1e-4},
    {1.3, 2.2, 0.15, 0.35, 1.4, 0.8, 0.5, 0.6, 1e-3},
    {0.202694, 0.763248, 1e-10, 0.6589, -1.502, 0.2178, 0.5449, 5.491, 1e-3},
};

static void test_full_lane() {
  for (size_t i = 0; i < kLanes.size(); ++i) {
    const Lane& l = kLanes[i];
    const std::string tag = "lane " + std::to_string(i);
    // With Stan Math's hcubature the lane is Stan Math's density.
    // Except sw's partial when st0 reaches past y - t0: Stan Math integrates
    // it over [0, 1] in time, past the support, and the lane stops at it.
    double up[8], tape[8];
    w::CubatureStats up_stats;
    const double up_lp = w::wiener7_lpdf_lane(l.data(), l[8], 0xffu, up,
                                              UpstreamCubature{&up_stats});
    expect_eq(tag + " upstream cubature: value", up_lp, full_tape(l, tape));
    const bool clipped = l[6] != 0 && l[7] > l[0] - l[2];
    for (int k = 0; k < 8; ++k)
      if (!(clipped && k == w::kSw))
        expect_eq(tag + " upstream cubature: partial " + std::to_string(k),
                  up[k], tape[k]);

    // The fixed one: within `precision` of a converged reference, in log p
    // and in every partial (relative to the larger of the partial and 1).
    double got[8], tight[8];
    w::CubatureStats stats;
    const double lp = w::wiener7_lpdf_lane(l.data(), l[8], 0xffu, got,
                                           w::FixedCubature{&stats});
    const double ref =
        w::wiener7_lpdf_lane(l.data(), l[8], 0xffu, tight, TightCubature{});
    expect_true(tag + " log p within precision", std::fabs(lp - ref) <= l[8]);
    for (int k = 0; k < 8; ++k)
      expect_true(tag + " partial " + std::to_string(k) + " within precision",
                  std::fabs(got[k] - tight[k]) <=
                      l[8] * std::max(1.0, std::fabs(tight[k])));
    expect_true(tag + " no more evaluations than upstream",
                stats.evaluations <= up_stats.evaluations);
    std::printf(
        "%s: evaluations %lld (capped %lld) against upstream %lld (capped "
        "%lld); |log p - reference| %.3g, upstream %.3g\n",
        tag.c_str(), (long long)stats.evaluations, (long long)stats.capped,
        (long long)up_stats.evaluations, (long long)up_stats.capped,
        std::fabs(lp - ref), std::fabs(up_lp - ref));

    // The value alone integrates the density only.
    w::CubatureStats value_stats;
    expect_eq(tag + " value only",
              w::wiener7_lpdf_lane(l.data(), l[8], 0, nullptr,
                                   w::FixedCubature{&value_stats}),
              lp);
    expect_true(tag + " value only integrates less",
                value_stats.calls < stats.calls);

    // One active argument: its partial, bitwise, zero elsewhere, and fewer
    // integrals (t0 shares y's).
    for (int k = 0; k < 8; ++k) {
      double one[8];
      w::CubatureStats one_stats;
      expect_eq(tag + " mask value",
                w::wiener7_lpdf_lane(l.data(), l[8], 1u << k, one,
                                     w::FixedCubature{&one_stats}),
                lp);
      for (int j = 0; j < 8; ++j)
        expect_eq(tag + " mask " + std::to_string(k) + " partial " +
                      std::to_string(j),
                  one[j], j == k ? got[j] : 0.0);
      expect_true(tag + " mask " + std::to_string(k) + " integrates less",
                  one_stats.calls < stats.calls);
    }
  }
  // Where the first rule meets the tolerance, upstream's result bitwise: the
  // conformance points do.
  double up[8], got[8];
  const double up_lp = w::wiener7_lpdf_lane(kConformance.data(), 1e-5, 0xffu,
                                            up, UpstreamCubature{});
  expect_eq("conformance lane value",
            w::wiener7_lpdf_lane(kConformance.data(), 1e-5, 0xffu, got), up_lp);
  for (int k = 0; k < 8; ++k)
    expect_eq("conformance lane partial " + std::to_string(k), got[k], up[k]);
}

// The partials of sw and st0 where Stan Math's formulas lose accuracy.
static void test_full_lane_small_variability() {
  const auto lane = [](const Lane& l, double* g, auto cubature) {
    return w::wiener7_lpdf_lane(l.data(), l[8], 0xffu, g, cubature);
  };
  // st0 near 0. Stan Math subtracts two integrals of order 1 / st0; at
  // st0 = 1e-10 with sw = 0.8 that gave 2.4392 for 2.4674. As st0 goes to
  // 0, d log p / d st0 goes to -(1/2) d log p / dy.
  for (const Lane& l :
       {Lane{2.2, 1, 0.2, 0.5, 0, 0, 0.8, 1e-10, 1e-4},
        Lane{2.2, 1, 0.2, 0.5, 0, 0, 0, 1e-10, 1e-4},
        Lane{0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0.3, 1e-7, 1e-3}}) {
    double g[8];
    lane(l, g, w::FixedCubature{});
    char tag[96];
    std::snprintf(tag, sizeof tag, "small st0 %g (sw %g)", l[7], l[6]);
    expect_true(std::string(tag) + ": partial of st0 near -(1/2) partial of y",
                std::fabs(g[w::kSt0] + 0.5 * g[w::kY]) <= l[8]);
    std::printf("%s: d/d st0 %.9g, -(1/2) d/dy %.9g\n", tag, g[w::kSt0],
                -0.5 * g[w::kY]);
  }
  // The analytic value at the first lane (Codex's reference).
  double g[8];
  lane({2.2, 1, 0.2, 0.5, 0, 0, 0.8, 1e-10, 1e-4}, g, w::FixedCubature{});
  expect_true("small st0: analytic value 2.4674011",
              std::fabs(g[w::kSt0] - 2.4674011) <= 1e-6);

  // sw near 0. The density is even in sw about 0, so its partial is
  // c sw + d sw^3: at sw = 1e-10 far inside precision, and its ratio to sw
  // is c. At sw = 0.01 (Stan Math's formula) the ratio is c + d 1e-4, which
  // is up to 6e-5 from c on these lanes. Stan Math's formula left errors up
  // to 0.03 at sw = 1e-10.
  for (const Lane& l :
       {Lane{2.2, 1, 0.2, 0.5, 0, 0, 1e-10, 0, 1e-4},
        Lane{2.2, 1, 0.2, 0.5, 0, 0, 1e-10, 0.1, 1e-4},
        Lane{0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 1e-10, 0.1, 1e-3},
        Lane{0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 1e-6, 0.3, 1e-3}}) {
    Lane wide = l;
    wide[w::kSw] = 0.01;
    double got[8], at_wide[8];
    lane(l, got, w::FixedCubature{});
    lane(wide, at_wide, w::FixedCubature{});
    const double slope = got[w::kSw] / l[w::kSw];
    const double wide_slope = at_wide[w::kSw] / wide[w::kSw];
    char tag[96];
    std::snprintf(tag, sizeof tag, "small sw %g (st0 %g)", l[6], l[7]);
    expect_true(std::string(tag) + ": partial of sw / sw as at sw = 0.01",
                std::fabs(slope - wide_slope) <= 2e-4);
    std::printf("%s: d/d sw / sw %.9g, at sw = 0.01 %.9g\n", tag, slope,
                wide_slope);
  }

  // On both sides of the switch between the two formulas, the partials
  // agree to well within precision.
  for (int k : {w::kSw, w::kSt0}) {
    const double at = k == w::kSw ? w::kSmallSw : w::kSmallSt0;
    Lane below{0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0.3, 0.2, 1e-5};
    below[k] = at * (1 - 1e-12);
    Lane above = below;
    above[k] = at;
    double gb[8], ga[8];
    lane(below, gb, w::FixedCubature{});
    lane(above, ga, w::FixedCubature{});
    const std::string tag = std::string("switch at ") +
                            (k == w::kSw ? "sw" : "st0") + ": partials agree";
    expect_true(tag, std::fabs(gb[k] - ga[k]) <= 0.1 * below[8]);
    std::printf("%s: %.12g and %.12g\n", tag.c_str(), gb[k], ga[k]);
  }

  // sw's partial when st0 reaches far past y - t0: the support in time
  // ends at 0.001 of the box, below the first Gauss-Kronrod node on
  // [0, 1] (0.00427), where Stan Math's integral is 0 and the partial -2.
  {
    const Lane l{1.2, 1, 0.2, 0.5, 0, 0, 0.5, 1000, 1e-4};
    double got[8], tight[8], tape[8];
    lane(l, got, w::FixedCubature{});
    lane(l, tight, TightCubature{});
    full_tape(l, tape);
    expect_true("clipped st0: partial of sw within precision",
                std::fabs(got[w::kSw] - tight[w::kSw]) <= l[8]);
    expect_true("clipped st0: partial of sw near 0.003568",
                std::fabs(got[w::kSw] - 0.003568) <= 1e-5);
    std::printf("clipped st0: d/d sw %.9g (Stan Math %.9g)\n", got[w::kSw],
                tape[w::kSw]);
  }
}

// ---- the kernels ----------------------------------------------------------

static std::string error_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

static void test_classic_kernel() {
  using stanli::testutil::run_one_op;
  using V = std::vector<double>;
  // Shapes: all scalar, a vector outcome over scalars, all vectors.
  const std::vector<std::vector<V>> shapes{
      {{1.45}, {1.15}, {0.15}, {0.40}, {0.05}},
      {{1.45, 0.31, 3.2}, {1.15}, {0.15}, {0.40}, {0.05}},
      {{1.45, 0.31, 3.2},
       {1.15, 0.6, 2.0},
       {0.15, 0.1, 0.3},
       {0.4, 0.8, 0.2},
       {0.05, -2.0, 3.0}}};
  for (size_t s = 0; s < shapes.size(); ++s) {
    const auto& vals = shapes[s];
    for (unsigned active : {0x1fu, 0x1eu, 0x10u}) {
      for (bool propto : {false, true}) {
        std::vector<bool> params;
        for (int k = 0; k < 5; ++k) params.push_back((active >> k) & 1u);
        const auto r = run_one_op(
            OP_WIENER_LPDF, vals, params, {},
            stanli::DensityMode{(uint8_t)active, false, propto}.byte());
        // Stan Math, as the kernel calls it: scalars when every argument has
        // one element, otherwise vectors, a length-1 argument spread as one
        // shared var.
        stan::math::nested_rev_autodiff nested;
        size_t n = 1;
        for (const V& x : vals) n = std::max(n, x.size());
        std::vector<Eigen::Matrix<var, -1, 1>> v;
        for (const V& x : vals) {
          Eigen::Matrix<var, -1, 1> e(x.size());
          for (size_t i = 0; i < x.size(); ++i) e((Eigen::Index)i) = x[i];
          v.push_back(e);
        }
        const auto spread = [&](int k) {
          return Eigen::Matrix<var, -1, 1>(
              v[k].size() == 1 ? Eigen::Matrix<var, -1, 1>::Constant(
                                     (Eigen::Index)n, v[k](0))
                               : v[k]);
        };
        var lp =
            n == 1 ? stan::math::wiener_lpdf<false>(v[0](0), v[1](0), v[2](0),
                                                    v[3](0), v[4](0))
                   : stan::math::wiener_lpdf<false>(
                         spread(0), spread(1), spread(2), spread(3), spread(4));
        stan::math::grad(lp.vi_);
        const std::string tag = "classic kernel shape " + std::to_string(s) +
                                " active " + std::to_string(active) +
                                (propto ? " propto" : "");
        expect_eq(tag + " value", r.value, lp.val());
        std::vector<double> want;
        double largest = 0;
        for (int k = 0; k < 5; ++k)
          if ((active >> k) & 1u)
            for (Eigen::Index i = 0; i < v[k].size(); ++i) {
              want.push_back(v[k](i).adj());
              largest = std::max(largest, std::fabs(want.back()));
            }
        for (size_t i = 0; i < want.size(); ++i)
          expect_ulp_of(tag + " partial " + std::to_string(i), r.grad[i],
                        want[i], largest, 8);
      }
    }
  }
  // The kernel, built optimized, with every partial: Stan Math's value
  // bitwise. This file builds at -O0, where Clang does not merge sin and cos
  // into one call; the kernel builds at -O3, where Clang on Apple arm64 did,
  // and the value then differed from Stan Math's by 1 or 2 ULP on these 9 of
  // the 40,000 random points.
  for (const Classic& c : std::vector<Classic>{
           {1.3553868926117203, 1.0690000943283031, 0.12782699924530466,
            0.79416378743526839, -3.3755780546111804},
           {0.24385842305958583, 0.29685603413797362, 0.10911407182985852,
            0.79809828740919964, -1.0090814909261292},
           {0.51883388043544054, 0.30935772189491917, 0.3964785919849475,
            0.76071412876261379, -1.0628989508842537},
           {0.96790275142658366, 0.36598190104604333, 0.51114921402828717,
            0.75891267423678066, 4.4560110478421748},
           {1.4911582745656884, 1.0921344971356974, 0.10109751268100915,
            0.85766126072507765, 0.75593233532337578},
           {10.57033784467159, 2.9757672906864254, 0.52177479419767969,
            0.75905341585853492, -0.32811886709655802},
           {1.131604905189223, 0.8151267054859338, 0.36453705156895505,
            0.76056822189080142, -0.40610109931872351},
           {0.38958514052714222, 0.30170968435871803, 0.29014422061535394,
            0.75352539301068477, 4.8385877836700004},
           {0.86587798979873665, 0.65527472859146818, 0.28835637299035022,
            0.80674618533373244, -0.32234589997120899}}) {
    const auto r =
        run_one_op(OP_WIENER_LPDF, {{c.y}, {c.a}, {c.t}, {c.b}, {c.d}},
                   std::vector<bool>(5, true), {},
                   stanli::DensityMode::all_active(5).byte());
    double tape[5];
    expect_eq("classic kernel value with partials, large-time series", r.value,
              classic_tape(c, tape));
  }
  // Data only under propto: no term, but the arguments are still checked.
  const auto data_only =
      run_one_op(OP_WIENER_LPDF, {{1.45}, {1.15}, {0.15}, {0.40}, {0.05}},
                 {false, false, false, false, false}, {},
                 stanli::DensityMode{0, false, true}.byte());
  expect_eq("classic kernel propto data only", data_only.value, 0.0);

  // Stan Math's checks and messages, through the taped fallback. Where
  // several elements are invalid, Stan Math checks one argument over every
  // element before the next argument, so the message names the first
  // argument in that order, not the first element. Data only under propto,
  // the kernel still evaluates, and Stan Math still checks.
  const std::vector<std::vector<V>> invalid{
      {{0.1}, {1.15}, {0.15}, {0.40}, {0.05}},          // y <= tau
      {{1.45}, {-1.0}, {0.15}, {0.40}, {0.05}},         // alpha < 0
      {{1.45}, {1.15}, {0.15}, {1.5}, {0.05}},          // beta > 1
      {{1.45, 1.2}, {1.15}, {0.15}, {0.40}, {NAN}},     // drift NaN
      {{1.45, 1.2}, {1.15, -2.0}, {0.15}, {0.4}, {0}},  // alpha[2] < 0
      // beta[1] > 1 and alpha[2] < 0: alpha is checked first.
      {{1.45, 1.2}, {1.15, -2.0}, {0.15}, {1.5, 0.4}, {0}},
      // drift[1] NaN, tau[2] < 0 and beta[2] < 0: tau is checked first.
      {{1.45, 1.2}, {1.15}, {0.15, -0.1}, {0.4, -0.2}, {NAN, 0}},
  };
  for (size_t i = 0; i < invalid.size(); ++i) {
    const auto& vals = invalid[i];
    size_t n = 1;
    for (const V& x : vals) n = std::max(n, x.size());
    std::vector<Eigen::VectorXd> e;
    for (const V& x : vals)
      e.push_back(x.size() == 1
                      ? Eigen::VectorXd(
                            Eigen::VectorXd::Constant((Eigen::Index)n, x[0]))
                      : Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(
                            x.data(), (Eigen::Index)x.size())));
    for (bool propto : {false, true}) {
      const std::string got = error_of([&] {
        run_one_op(OP_WIENER_LPDF, vals, std::vector<bool>(5, !propto), {},
                   propto ? stanli::DensityMode{0, false, true}.byte()
                          : stanli::DensityMode::all_active(5).byte());
      });
      const std::string want = error_of([&] {
        if (n == 1 && propto)
          stan::math::wiener_lpdf<true>(vals[0][0], vals[1][0], vals[2][0],
                                        vals[3][0], vals[4][0]);
        else if (n == 1)
          stan::math::wiener_lpdf<false>(vals[0][0], vals[1][0], vals[2][0],
                                         vals[3][0], vals[4][0]);
        else if (propto)
          stan::math::wiener_lpdf<true>(e[0], e[1], e[2], e[3], e[4]);
        else
          stan::math::wiener_lpdf<false>(e[0], e[1], e[2], e[3], e[4]);
      });
      expect_true("classic kernel error " + std::to_string(i) +
                      (propto ? " propto data only" : "") + ": '" + got +
                      "' vs '" + want + "'",
                  !want.empty() && got.find(want) != std::string::npos);
    }
  }
  // The series sum is subnormal (exp(-720) at y - tau = 1/5760): the value
  // is finite, but the tape's log() divides by the sum and gives NaN for
  // the partial of y. The kernel takes the taped path and agrees.
  {
    const Classic c{1 + 1.0 / 5760, 1, 1, 0.5, 0};
    double g[5];
    w::wiener4_lpdf<true>(c.y, c.a, c.t, c.b, c.d, g);
    expect_true("classic subnormal sum: NaN partials send it to the tape",
                std::isnan(g[0]));
    for (unsigned active : {0x1fu, 0x01u}) {
      std::vector<bool> params;
      for (int k = 0; k < 5; ++k) params.push_back((active >> k) & 1u);
      const auto r = run_one_op(
          OP_WIENER_LPDF, {{c.y}, {c.a}, {c.t}, {c.b}, {c.d}}, params, {},
          stanli::DensityMode{(uint8_t)active, false, false}.byte());
      double tape[5];
      const double want = classic_tape(c, tape);
      expect_eq("classic subnormal sum value", r.value, want);
      expect_true("classic subnormal sum: the tape's partial of y is NaN",
                  std::isnan(tape[0]));
      for (int k = 0, j = 0; k < 5; ++k)
        if ((active >> k) & 1u)
          expect_eq_or_both_nan(
              "classic subnormal sum partial " + std::to_string(k), r.grad[j++],
              tape[k]);
    }
  }
  // Near the edges of the domain: beta within 1e-7 of 0 or 1, tiny and
  // large standardized times. Where the value or a partial is not finite the
  // kernel takes the taped path, so it has Stan Math's infinities and NaNs.
  for (double beta : {1e-7, 0.5, 1 - 1e-7})
    for (double x : {1e-5, 1e-4, 1e-3, 30.0, 100.0})
      for (double drift : {-4.0, 0.0, 4.0}) {
        const Classic c{0.2 + x * 1.3 * 1.3, 1.3, 0.2, beta, drift};
        const auto r =
            run_one_op(OP_WIENER_LPDF, {{c.y}, {c.a}, {c.t}, {c.b}, {c.d}},
                       std::vector<bool>(5, true), {},
                       stanli::DensityMode::all_active(5).byte());
        double tape[5];
        const double want = classic_tape(c, tape);
        char tag[96];
        std::snprintf(tag, sizeof tag, "classic kernel edge beta %g x %g v %g",
                      beta, x, drift);
        expect_eq_or_both_nan(std::string(tag) + " value", r.value, want);
        double largest = 0;
        bool finite = std::isfinite(want);
        for (double g : tape) {
          finite = finite && std::isfinite(g);
          largest = std::max(largest, std::fabs(g));
        }
        for (int k = 0; k < 5; ++k) {
          const std::string what =
              std::string(tag) + " partial " + std::to_string(k);
          if (finite)
            expect_ulp_of(what, r.grad[k], tape[k], largest, 128);
          else
            expect_eq_or_both_nan(what, r.grad[k], tape[k]);
        }
      }
  // beta on the boundary takes the fallback path: Stan Math's value and
  // wiener4_lpdf<true> analytic partials (within a few ULP on finite beta=0
  // partials; exact NaN/-inf on beta=1).
  for (double beta : {0.0, 1.0}) {
    const auto r =
        run_one_op(OP_WIENER_LPDF, {{1.45}, {1.15}, {0.15}, {beta}, {0.05}},
                   std::vector<bool>(5, true), {},
                   stanli::DensityMode::all_active(5).byte());
    double tape[5];
    const double want = classic_tape({1.45, 1.15, 0.15, beta, 0.05}, tape);
    expect_eq_or_both_nan("classic kernel beta edge value", r.value, want);
    for (int k = 0; k < 5; ++k) {
      if (std::isfinite(tape[k]))
        expect_ulp_of("classic kernel beta edge partial", r.grad[k], tape[k],
                      std::fabs(tape[k]), 4);
      else
        expect_eq_or_both_nan("classic kernel beta edge partial", r.grad[k],
                              tape[k]);
    }
  }
}

static void test_full_kernel() {
  using stanli::testutil::run_one_op;
  // Two lanes, argument-major: the conformance centre and a lane with
  // sw = st0 = 0, which Stan Math sends to the five-parameter density.
  const Lane& c = kConformance;
  const Lane five{0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0, 0, 1e-5};
  std::vector<double> packed;
  for (int k = 0; k < 8; ++k) {
    packed.push_back(c[k]);
    packed.push_back(five[k]);
  }
  for (unsigned active : {0xffu, 0xfeu, 0x48u}) {
    const auto r =
        run_one_op(OP_WIENER_PACKED_LPDF, {packed, {1e-5}}, {true, false},
                   {8, 2, (int)active, 0, (int)stanli::WienerKind::Lpdf}, 1);
    stan::math::nested_rev_autodiff nested;
    std::vector<Eigen::Matrix<var, -1, 1>> v(8, Eigen::Matrix<var, -1, 1>(2));
    for (int k = 0; k < 8; ++k)
      for (int i = 0; i < 2; ++i) v[k](i) = packed[2 * k + i];
    var lp = stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4], v[5],
                                            v[6], v[7], 1e-5);
    stan::math::grad(lp.vi_);
    const std::string tag = "full kernel active " + std::to_string(active);
    expect_eq(tag + " value", r.value, lp.val());
    for (int k = 0; k < 8; ++k)
      for (int i = 0; i < 2; ++i)
        expect_eq(
            tag + " partial " + std::to_string(k) + "." + std::to_string(i),
            r.grad[2 * k + i], (active >> k) & 1u ? v[k](i).adj() : 0.0);
  }
  // propto with nothing active drops the term but keeps the checks.
  const auto dropped =
      run_one_op(OP_WIENER_PACKED_LPDF, {packed, {1e-5}}, {true, false},
                 {8, 2, 0, 1, (int)stanli::WienerKind::Lpdf}, 0);
  expect_eq("full kernel propto data only", dropped.value, 0.0);

  // Stan Math's checks and messages. Bad entries in both lanes: Stan Math
  // checks one argument over every lane before the next argument. Data only
  // under propto the kernel still evaluates, and gives the same message.
  struct Bad {
    int arg, lane;
    double value;
  };
  const std::vector<std::vector<Bad>> bads{
      {{0, 0, 0.1}},
      {{3, 0, 0.04}},
      {{6, 0, 1.2}},
      {{7, 0, -1.0}},
      {{1, 0, NAN}},
      // w in the first lane, a in the second: a is checked first.
      {{3, 0, 0.04}, {1, 1, -1.0}},
      // st0 in the first lane, t0 in the second: t0 is checked first.
      {{7, 0, -1.0}, {2, 1, -0.5}},
      // sw in the second lane, sv NaN in the first: sv is checked first.
      {{6, 1, 1.2}, {5, 0, NAN}},
  };
  for (size_t b = 0; b < bads.size(); ++b) {
    std::vector<double> p = packed;
    for (const Bad& bad : bads[b]) p[2 * bad.arg + bad.lane] = bad.value;
    std::vector<Eigen::VectorXd> e(8, Eigen::VectorXd(2));
    for (int k = 0; k < 8; ++k)
      for (int i = 0; i < 2; ++i) e[k](i) = p[2 * k + i];
    const std::string want = error_of([&] {
      stan::math::wiener_lpdf<false>(e[0], e[1], e[2], e[3], e[4], e[5], e[6],
                                     e[7], 1e-5);
    });
    for (bool propto : {false, true}) {
      const std::string got = error_of([&] {
        run_one_op(OP_WIENER_PACKED_LPDF, {p, {1e-5}}, {true, false},
                   {8, 2, propto ? 0 : 0xff, propto ? 1 : 0,
                    (int)stanli::WienerKind::Lpdf},
                   propto ? 0 : 1);
      });
      expect_true("full kernel error " + std::to_string(b) +
                      (propto ? " propto data only" : "") + ": '" + got +
                      "' vs '" + want + "'",
                  !want.empty() && got.find(want) != std::string::npos);
    }
  }
}

// One lane: the kernel evaluates a vector of one, and Stan Math's message
// for a vector names the element ("Boundary separation[1]"). A one-lane call
// that throws is checked again with double arguments, so it gives the scalar
// call's message. Several cases have more than one invalid argument, which
// pins the order of the checks.
static void test_packed_one_lane_errors() {
  using stanli::WienerKind;
  using stanli::testutil::run_one_op;
  namespace sm = stan::math;
  struct Case {
    WienerKind kind;
    std::vector<double> args;  // y, a, t0, w, v[, sv][, sw, st0]
  };
  const std::vector<Case> cases{
      {WienerKind::Lpdf, {1.0, -1.0, 0.2, 0.5, 0.3, 0.1}},
      {WienerKind::Lpdf, {1.0, 1.2, 0.2, 1.5, 0.3, 0.1}},
      {WienerKind::Lpdf, {1.0, -1.0, 0.2, 1.5, 0.3, 0.1}},
      {WienerKind::Lpdf, {0.1, 1.2, 0.2, 0.45, 0.1, 0.1}},
      {WienerKind::Lpdf, {1.5, 1.2, 0.2, 0.45, 0.1, 0.1, 1.2, 0.05}},
      {WienerKind::Lpdf, {0.1, 1.2, 0.2, 0.45, 0.1, 0.1, 0.1, -0.05}},
      {WienerKind::Lpdf, {1.5, 1.2, 0.2, 0.45, NAN, 0.1, 0.1, 0.05}},
      {WienerKind::Lcdf, {1.0, -1.0, 0.2, 0.5, 0.3}},
      {WienerKind::Lcdf, {1.0, 1.2, 0.2, -0.1, 0.3}},
      {WienerKind::Lcdf, {1.0, 1.2, 0.2, 0.5, 0.3, 0.1, 0.1, -0.05}},
      {WienerKind::Lccdf, {1.0, 1.2, -0.2, 0.5, 0.3}},
      {WienerKind::Lccdf, {1.0, 1.2, -0.2, 1.5, 0.3}},
      {WienerKind::Lccdf, {1.0, 1.2, 0.2, 0.5, 0.3, -1.0, 1.2, 0.05}},
  };
  const double precision = 1e-5;
  for (size_t c = 0; c < cases.size(); ++c) {
    const std::vector<double>& x = cases[c].args;
    const WienerKind kind = cases[c].kind;
    const int nargs = (int)x.size();
    const std::string want = error_of([&] {
      if (kind == WienerKind::Lpdf && nargs == 6)
        sm::wiener_lpdf<false>(x[0], x[1], x[2], x[3], x[4], x[5], precision);
      else if (kind == WienerKind::Lpdf)
        sm::wiener_lpdf<false>(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7],
                               precision);
      else if (kind == WienerKind::Lcdf && nargs == 5)
        sm::wiener_lcdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], precision);
      else if (kind == WienerKind::Lcdf)
        sm::wiener_lcdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                      x[7], precision);
      else if (nargs == 5)
        sm::wiener_lccdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], precision);
      else
        sm::wiener_lccdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                       x[7], precision);
    });
    for (bool propto : {false, true}) {
      const std::string got = error_of([&] {
        run_one_op(OP_WIENER_PACKED_LPDF, {x, {precision}}, {true, false},
                   {nargs, 1, propto ? 0 : (1 << nargs) - 1, propto ? 1 : 0,
                    (int)kind},
                   propto ? 0 : 1);
      });
      expect_true("one-lane error " + std::to_string(c) +
                      (propto ? " propto data only" : "") + ": '" + got +
                      "' vs '" + want + "'",
                  !want.empty() && want.find("[1]") == std::string::npos &&
                      got.find(want) != std::string::npos);
    }
  }
}

// ---- the other packed functions --------------------------------------------

// Stan Math's function of (kind, nargs) on arguments of type T (var, double,
// or a vector of either): y, a, t0, w, v[, sv][, sw, st0].
template <typename T>
static auto stan_wiener(stanli::WienerKind kind, int nargs, const T* x,
                        double precision) {
  using stanli::WienerKind;
  namespace sm = stan::math;
  using R = decltype(sm::wiener_lcdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4],
                                                   precision));
  if (kind == WienerKind::Lpdf && nargs == 6)
    return R(
        sm::wiener_lpdf<false>(x[0], x[1], x[2], x[3], x[4], x[5], precision));
  if (kind == WienerKind::Lpdf)
    return R(sm::wiener_lpdf<false>(x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                    x[7], precision));
  if (kind == WienerKind::Lcdf && nargs == 5)
    return R(
        sm::wiener_lcdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], precision));
  if (kind == WienerKind::Lcdf)
    return R(sm::wiener_lcdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], x[5],
                                           x[6], x[7], precision));
  if (nargs == 5)
    return R(sm::wiener_lccdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4],
                                            precision));
  return R(sm::wiener_lccdf_unnorm<false>(x[0], x[1], x[2], x[3], x[4], x[5],
                                          x[6], x[7], precision));
}

// One lane on the tape: the value and every partial.
static double stan_tape_lane(stanli::WienerKind kind, int nargs,
                             const double* x, double precision, double* g) {
  stan::math::nested_rev_autodiff nested;
  var v[8];
  for (int k = 0; k < nargs; ++k) v[k] = x[k];
  var lp = stan_wiener(kind, nargs, v, precision);
  stan::math::grad(lp.vi_);
  for (int k = 0; k < nargs; ++k) g[k] = v[k].adj();
  return lp.val();
}

// The lane of wiener_math.hpp that the kernel picks for one observation.
static double lane_of(stanli::WienerKind kind, int nargs, const double* x,
                      double precision, unsigned active, double* g) {
  using stanli::WienerKind;
  const bool reduced =
      nargs < 8 || (x[w::kSw] == 0 && x[w::kSt0] == 0 &&
                    (kind == WienerKind::Lpdf || x[w::kSv] == 0));
  if (kind == WienerKind::Lpdf)
    return reduced ? w::wiener5_lpdf_lane(x, precision, active, g)
                   : w::wiener7_lpdf_lane(x, precision, active, g);
  if (kind == WienerKind::Lcdf)
    return reduced ? w::wiener4_cdf_lane<false>(x, precision, active, g)
                   : w::wiener7_cdf_lane<false>(x, precision, active, g);
  return reduced ? w::wiener4_cdf_lane<true>(x, precision, active, g)
                 : w::wiener7_cdf_lane<true>(x, precision, active, g);
}

struct WienerCase {
  stanli::WienerKind kind;
  std::vector<double> x;  // y, a, t0, w, v[, sv][, sw, st0]
  double precision;
};

// Lanes for every branch of the lanes: sv, sw and st0 apart and together,
// the shortcuts for sw alone and st0 alone, st0 reaching past y - t0, and
// small and large decision times.
static std::vector<WienerCase> wiener_cases() {
  using stanli::WienerKind;
  std::vector<WienerCase> cases;
  for (WienerKind kind : {WienerKind::Lcdf, WienerKind::Lccdf}) {
    for (double p : {1e-4, 1e-6}) {
      cases.push_back({kind, {1.0, 1.2, 0.2, 0.45, 0.3}, p});
      cases.push_back({kind, {0.32, 0.8, 0.3, 0.6, -1.5}, p});
      cases.push_back({kind, {3.5, 2.0, 0.1, 0.3, 2.0}, p});
    }
    cases.push_back({kind, {1.0, 1.2, 0.2, 0.45, 0.3, 0.7, 0, 0}, 1e-5});
    cases.push_back({kind, {1.0, 1.2, 0.2, 0.45, 0.3, 0, 0.2, 0}, 1e-5});
    cases.push_back({kind, {1.0, 1.2, 0.2, 0.45, 0.3, 0, 0, 0.1}, 1e-5});
    cases.push_back({kind, {1.5, 1.2, 0.2, 0.45, 0.1, 0.1, 0.1, 0.05}, 1e-5});
    cases.push_back({kind, {0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0.7, 0}, 1e-3});
    cases.push_back({kind, {0.62, 1.1, 0.3, 0.55, 2.1, 0, 0.3, 0.29}, 1e-4});
    cases.push_back({kind, {0.4, 1.1, 0.3, 0.55, 0.4, 0.2, 0, 0.29}, 1e-4});
  }
  for (double p : {1e-4, 1e-6}) {
    cases.push_back({WienerKind::Lpdf, {1.0, 1.2, 0.2, 0.45, 0.3, 0.0}, p});
    cases.push_back({WienerKind::Lpdf, {1.0, 1.2, 0.2, 0.45, 0.3, 0.7}, p});
    cases.push_back({WienerKind::Lpdf, {0.35, 0.8, 0.3, 0.6, -1.5, 1.2}, p});
    cases.push_back({WienerKind::Lpdf, {3.5, 2.0, 0.1, 0.3, 2.0, 0.5}, p});
  }
  cases.push_back(
      {WienerKind::Lpdf, {0.9, 1.6, 0.25, 0.4, -1.2, 0.6, 0, 0}, 1e-5});
  // Seven-parameter densities that take the fixed cubature.
  cases.push_back(
      {WienerKind::Lpdf, {1.0, 1.2, 0.2, 0.45, 0.3, 0.7, 0.2, 0.1}, 1e-5});
  cases.push_back(
      {WienerKind::Lpdf, {0.62, 1.1, 0.3, 0.55, 2.1, 0, 0.3, 0.29}, 1e-4});
  return cases;
}

// Each lane against Stan Math on the tape, bitwise: the value and every
// partial, and with one argument active, its partial alone. The
// seven-parameter density with sw or st0 takes the fixed cubature, not Stan
// Math's; test_full_lane covers its accuracy and test_other_kernels the
// kernel's use of it.
static void test_other_lanes() {
  const auto cases = wiener_cases();
  for (size_t c = 0; c < cases.size(); ++c) {
    const WienerCase& wc = cases[c];
    const int nargs = (int)wc.x.size();
    if (wc.kind == stanli::WienerKind::Lpdf && nargs == 8 &&
        (wc.x[w::kSw] != 0 || wc.x[w::kSt0] != 0))
      continue;
    const std::string tag = "lane case " + std::to_string(c);
    // The kernel starts each lane's partials at zero; the tape adds each
    // partial to a zero adjoint, so -0 comes back as +0.
    double tape[8], got[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const double want =
        stan_tape_lane(wc.kind, nargs, wc.x.data(), wc.precision, tape);
    const double lp = lane_of(wc.kind, nargs, wc.x.data(), wc.precision,
                              (1u << nargs) - 1, got);
    expect_eq(tag + " value", lp, want);
    for (int k = 0; k < nargs; ++k)
      expect_eq(tag + " partial " + std::to_string(k), got[k] + 0.0, tape[k]);
    expect_eq(tag + " value only",
              lane_of(wc.kind, nargs, wc.x.data(), wc.precision, 0, nullptr),
              want);
    for (int k = 0; k < nargs; ++k) {
      double one[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      lane_of(wc.kind, nargs, wc.x.data(), wc.precision, 1u << k, one);
      for (int j = 0; j < nargs; ++j)
        expect_eq(tag + " mask " + std::to_string(k) + " partial " +
                      std::to_string(j),
                  one[j], j == k ? got[j] : 0.0);
    }
  }
}

// Several lanes through the kernel against Stan Math's vector call on the
// tape: the value bitwise, the partials of the active arguments and zero for
// the others. The seven-parameter calls mix lanes that Stan Math sends to
// the four- or five-parameter function.
static void test_other_kernels() {
  using stanli::WienerKind;
  using stanli::testutil::run_one_op;
  const auto cases = wiener_cases();
  struct Call {
    WienerKind kind;
    int nargs;
  };
  for (const Call call :
       {Call{WienerKind::Lpdf, 6}, Call{WienerKind::Lcdf, 5},
        Call{WienerKind::Lccdf, 5}, Call{WienerKind::Lcdf, 8},
        Call{WienerKind::Lccdf, 8}, Call{WienerKind::Lpdf, 8}}) {
    // The lanes of this function, at one precision; for eight arguments a
    // reduced lane in the middle.
    std::vector<std::vector<double>> lanes;
    for (const WienerCase& wc : cases)
      if (wc.kind == call.kind && (int)wc.x.size() == call.nargs &&
          lanes.size() < 3)
        lanes.push_back(wc.x);
    if (call.nargs == 8) {
      std::vector<double> reduced = lanes[0];
      reduced[5] = call.kind == WienerKind::Lpdf ? 0.3 : 0.0;
      reduced[6] = reduced[7] = 0.0;
      lanes.insert(lanes.begin() + 1, reduced);
    }
    const int n = (int)lanes.size();
    const double precision = 1e-5;
    std::vector<double> packed;
    for (int k = 0; k < call.nargs; ++k)
      for (int i = 0; i < n; ++i) packed.push_back(lanes[i][k]);
    const unsigned all = (1u << call.nargs) - 1;
    for (unsigned active : {all, all & 0x96u, 0x1u}) {
      const auto r = run_one_op(
          OP_WIENER_PACKED_LPDF, {packed, {precision}}, {true, false},
          {call.nargs, n, (int)active, 0, (int)call.kind}, 1);
      stan::math::nested_rev_autodiff nested;
      std::vector<Eigen::Matrix<var, -1, 1>> v(call.nargs,
                                               Eigen::Matrix<var, -1, 1>(n));
      for (int k = 0; k < call.nargs; ++k)
        for (int i = 0; i < n; ++i) v[k](i) = packed[k * n + i];
      var lp = stan_wiener(call.kind, call.nargs, v.data(), precision);
      stan::math::grad(lp.vi_);
      const std::string tag = "packed kind " + std::to_string((int)call.kind) +
                              " nargs " + std::to_string(call.nargs) +
                              " active " + std::to_string(active);
      // The seven-parameter lpdf takes the fixed cubature, not Stan
      // Math's: test_full_lane covers its accuracy. Here the kernel must
      // give each lane's result bitwise, with the reduced lanes summed
      // apart from the others.
      if (call.kind == WienerKind::Lpdf && call.nargs == 8) {
        expect_true(tag + " value near Stan Math",
                    std::fabs(r.value - lp.val()) <= 1e-5);
        double reduced = 0, rest = 0;
        for (int i = 0; i < n; ++i) {
          double g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          const double* x = lanes[i].data();
          const double li = lane_of(call.kind, 8, x, precision, active, g);
          (x[w::kSw] == 0 && x[w::kSt0] == 0 ? reduced : rest) += li;
          for (int k = 0; k < 8; ++k)
            expect_eq(tag + " lane partial " + std::to_string(k) + "." +
                          std::to_string(i),
                      r.grad[k * n + i] + 0.0, g[k] + 0.0);
        }
        expect_eq(tag + " value", r.value, reduced + rest);
        continue;
      }
      expect_eq(tag + " value", r.value, lp.val());
      for (int k = 0; k < call.nargs; ++k)
        for (int i = 0; i < n; ++i)
          expect_eq(
              tag + " partial " + std::to_string(k) + "." + std::to_string(i),
              r.grad[k * n + i], (active >> k) & 1u ? v[k](i).adj() : 0.0);
    }
  }
}

// Invalid arguments in calls of two lanes: Stan Math's vector message for
// every function, the first failing check over all lanes, whatever the
// activity.
static void test_packed_vector_errors() {
  using stanli::WienerKind;
  using stanli::testutil::run_one_op;
  struct Bad {
    int arg, lane;
    double value;
  };
  const std::vector<std::vector<Bad>> bads{
      {{0, 1, 0.1}},                         // y below t0
      {{0, 0, INFINITY}},                    // y
      {{1, 1, -1.0}},                        // a
      {{4, 0, NAN}},                         // v
      {{3, 1, 1.0}},                         // w
      {{3, 0, 0.0}},                         // w
      {{2, 1, -0.1}},                        // t0
      {{3, 0, 1.5}, {1, 1, -1.0}},           // a before w
      {{2, 0, NAN}, {4, 1, NAN}},            // v before t0
      {{5, 0, -0.5}},                        // sv
      {{6, 1, 1.2}},                         // sw
      {{6, 0, 0.95}},                        // sw past 2 w
      {{6, 1, 0.98}},                        // sw past 2 (1 - w)
      {{7, 0, -1.0}},                        // st0
      {{7, 1, INFINITY}, {5, 0, INFINITY}},  // sv before st0
  };
  struct Call {
    WienerKind kind;
    int nargs;
  };
  const double precision = 1e-5;
  for (const Call call :
       {Call{WienerKind::Lpdf, 6}, Call{WienerKind::Lcdf, 5},
        Call{WienerKind::Lccdf, 5}, Call{WienerKind::Lcdf, 8},
        Call{WienerKind::Lccdf, 8}, Call{WienerKind::Lpdf, 8}}) {
    const double lane0[8] = {1.5, 1.2, 0.2, 0.45, 0.1, 0.1, 0.1, 0.05};
    const double lane1[8] = {1.0, 1.6, 0.25, 0.52, -1.2, 0.6, 0.3, 0.1};
    for (size_t b = 0; b < bads.size(); ++b) {
      std::vector<double> packed;
      for (int k = 0; k < call.nargs; ++k) {
        packed.push_back(lane0[k]);
        packed.push_back(lane1[k]);
      }
      bool applies = true;
      for (const Bad& bad : bads[b]) {
        applies = applies && bad.arg < call.nargs;
        if (bad.arg < call.nargs) packed[2 * bad.arg + bad.lane] = bad.value;
      }
      if (!applies) continue;
      std::vector<Eigen::Matrix<var, -1, 1>> v(call.nargs,
                                               Eigen::Matrix<var, -1, 1>(2));
      stan::math::nested_rev_autodiff nested;
      for (int k = 0; k < call.nargs; ++k)
        for (int i = 0; i < 2; ++i) v[k](i) = packed[2 * k + i];
      const std::string want = error_of(
          [&] { stan_wiener(call.kind, call.nargs, v.data(), precision); });
      const unsigned all = (1u << call.nargs) - 1;
      for (bool propto : {false, true}) {
        const std::string got = error_of([&] {
          run_one_op(OP_WIENER_PACKED_LPDF, {packed, {precision}},
                     {true, false},
                     {call.nargs, 2, propto ? 0 : (int)all, propto ? 1 : 0,
                      (int)call.kind},
                     propto ? 0 : 1);
        });
        expect_true("vector error kind " + std::to_string((int)call.kind) +
                        " nargs " + std::to_string(call.nargs) + " case " +
                        std::to_string(b) + (propto ? " propto" : "") + ": '" +
                        got + "' vs '" + want + "'",
                    !want.empty() && got.find(want) != std::string::npos);
      }
    }
  }
}

int main() {
  test_hcubature();
  test_hcubature_exact_boxes();
  test_classic_series();
  test_full_lane();
  test_full_lane_small_variability();
  test_classic_kernel();
  test_full_kernel();
  test_packed_one_lane_errors();
  test_other_lanes();
  test_other_kernels();
  test_packed_vector_errors();
  if (failures) {
    std::printf("test_wiener: %d failures\n", failures);
    return 1;
  }
  std::printf("test_wiener: ok\n");
  return 0;
}
