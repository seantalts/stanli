// Wiener first-passage densities in double, with their partials.
//
// wiener4_lpdf: the classic four-parameter density (Navarro & Fuss), the
// series of Stan Math's stan/math/prim/prob/wiener_lpdf.hpp. Stan Math
// evaluates that series in var. Its term counts come from ceil and floor, so
// its taped gradient is the exact derivative of the truncated sum. This file
// computes the same truncated sum and its derivative term by term in double:
// the same branch, the same term count and the same order of operations for
// the value.
//
// wiener7_lpdf_lane: one observation of the seven-parameter density, the loop
// body of stan/math/prim/prob/wiener_full_lpdf.hpp with two changes. It
// integrates with the hcubature below, at tighter tolerances (see
// FixedCubature), and it integrates a partial only when its argument is
// active.
//
// hcubature: Stan Math's adaptive cubature driver with its stopping test
// fixed. Upstream (hcubature.hpp, at the pinned Stan Math) copies the error
// and the value into `error` and `val` once, before the subdivision loop, and
// tests those copies in the loop condition. The loop updates only `err` and
// `result`, so an integral that misses its tolerance on the first rule
// subdivides until it reaches max_eval. Here the loop tests the running
// error and value. It also replaces a split box by its halves, where upstream
// keeps the box with its value and error set to 0 and can later split it
// again, and it stops once every box's error estimate is exactly 0 (see the
// loop).
#ifndef STANLI_KERNELS_WIENER_MATH_HPP
#define STANLI_KERNELS_WIENER_MATH_HPP

#include <stan/math/prim/functor/hcubature.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <stan/math/prim/prob/wiener_full_lpdf.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
namespace wiener {
namespace {

// Counts integrand evaluations, for tests and probes.
struct CubatureStats {
  int64_t calls = 0;        // hcubature calls
  int64_t evaluations = 0;  // integrand evaluations
  int64_t capped = 0;       // calls that stopped at max_eval
};

// Stan Math's hcubature (see the top of this file) for double limits and
// tolerances. Apart from the stopping tests and the split boxes, the
// arithmetic is upstream's: a call that converges on its first rule returns
// the same value.
template <typename F, typename ParsTuple>
double hcubature(const F& integrand, const ParsTuple& pars, const int dim,
                 const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                 const int max_eval, const double reqAbsError,
                 const double reqRelError, CubatureStats* stats = nullptr) {
  namespace smi = stan::math::internal;
  const int maxEval = max_eval <= 0 ? 1000000 : max_eval;
  double result;
  double err;
  int kdivide = 0;
  std::tuple<std::array<Eigen::MatrixXd, 4>, Eigen::Matrix<double, 5, 1>,
             Eigen::Matrix<double, 4, 1>>
      genz_malik;
  if (dim == 1) {
    std::tie(result, err) = smi::gauss_kronrod(integrand, a[0], b[0], pars);
  } else {
    genz_malik = smi::make_GenzMalik(dim);
    std::tie(result, err, kdivide) =
        smi::integrate_GenzMalik(integrand, genz_malik, dim, a, b, pars);
  }
  const int evals_per_box =
      (dim == 1) ? 15 : 1 + 4 * dim + 2 * dim * (dim - 1) + (1 << dim);
  int numevals = evals_per_box;
  int64_t boxes = 1;
  auto done = [&](double e, double v) {
    return e <= std::fmax(reqRelError * std::fabs(v), reqAbsError);
  };
  auto finish = [&](double value) {
    if (stats) {
      stats->calls += 1;
      stats->evaluations += boxes * evals_per_box;
      if (numevals >= maxEval) stats->capped += 1;
    }
    return value;
  };
  if (done(err, result) || numevals >= maxEval) return finish(result);
  numevals += 2 * evals_per_box;
  using box_t = smi::Box<double, double>;
  std::vector<box_t> ms;
  ms.reserve(numevals);
  ms.emplace_back(a, b, result, kdivide);
  std::vector<double> err_vec;
  err_vec.reserve(numevals);
  err_vec.push_back(err);
  // The running sums drift from the sums of the boxes by rounding. When they
  // claim convergence, recompute them from the boxes before stopping.
  auto converged = [&] {
    if (!done(err, result)) return false;
    double r = 0.0, e = 0.0;
    for (const box_t& box : ms) r += box.I_;
    for (double e_i : err_vec) e += e_i;
    result = r;
    err = e;
    return done(err, result);
  };
  while (numevals < maxEval && !converged() &&
         std::fabs(result) < stan::math::INFTY) {
    const auto err_idx = std::distance(
        err_vec.begin(), std::max_element(err_vec.begin(), err_vec.end()));
    // Every box's error estimate is 0, so the error is 0 and meets any
    // tolerance; only rounding in the running `err` kept the loop going.
    // Splitting further would spend the rest of max_eval on exact boxes.
    // max_element can pass over a NaN estimate, so a largest estimate of 0
    // alone does not show that every estimate is 0.
    if (err_vec[err_idx] == 0 && std::all_of(err_vec.begin(), err_vec.end(),
                                             [](double e) { return e == 0; }))
      break;
    const box_t& box = ms[err_idx];
    const double w = (box.b_[box.kdiv_] - box.a_[box.kdiv_]) / 2;
    Eigen::VectorXd ma = box.a_;
    ma[box.kdiv_] += w;
    Eigen::VectorXd mb = box.b_;
    mb[box.kdiv_] -= w;
    int kdivide_1 = 0;
    int kdivide_2 = 0;
    double result_1, result_2, err_1, err_2;
    if (dim == 1) {
      std::tie(result_1, err_1) =
          smi::gauss_kronrod(integrand, ma[0], box.b_[0], pars);
      std::tie(result_2, err_2) =
          smi::gauss_kronrod(integrand, box.a_[0], mb[0], pars);
    } else {
      std::tie(result_1, err_1, kdivide_1) = smi::integrate_GenzMalik(
          integrand, genz_malik, dim, ma, box.b_, pars);
      std::tie(result_2, err_2, kdivide_2) = smi::integrate_GenzMalik(
          integrand, genz_malik, dim, box.a_, mb, pars);
    }
    box_t box1(std::move(ma), box.b_, result_1, kdivide_1);
    box_t box2(box.a_, std::move(mb), result_2, kdivide_2);
    result += result_1 + result_2 - box.I_;
    err += err_1 + err_2 - err_vec[err_idx];
    // Replace the split box by its halves. Upstream sets the box's value and
    // error to 0 and keeps it. Once every error estimate is exactly 0 while
    // rounding keeps `err` above a tolerance of 0, max_element then picks
    // the zeroed box at index 0, the root, and its halves add its region a
    // second time. `box` refers to ms[err_idx] and is not used after this.
    ms[err_idx] = std::move(box1);
    err_vec[err_idx] = err_1;
    ms.push_back(std::move(box2));
    err_vec.push_back(err_2);
    numevals += 2 * evals_per_box;
    boxes += 2;
  }
  result = 0.0;
  for (const box_t& box : ms) result += box.I_;
  return finish(result);
}

// ---- the classic four-parameter density ----------------------------------

// std::cos in a call that the compiler cannot inline. When one function calls
// both sin(x) and cos(x), Clang on Apple arm64 merges them into one call to
// __sincos_stret, whose sine can differ from sin(x) by 1 or 2 ULP. The value
// must use the same sin(x) as Stan Math, with or without the gradient.
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
double cos_apart_from_sin(double x) {
  return std::cos(x);
}

// Partials are written in argument order: y, alpha, tau, beta, delta.
// Returns the log density; the caller checks the arguments first, as Stan
// Math does (y > tau > 0, alpha > 0, 0 <= beta <= 1, all finite).
template <bool Grad>
double wiener4_lpdf(double y, double alpha, double tau, double beta,
                    double delta, double* grad) {
  using stan::math::LOG_PI;
  using stan::math::LOG_SQRT_PI;
  using stan::math::LOG_TEN;
  using stan::math::LOG_TWO;
  using stan::math::pi;
  using stan::math::SQRT_PI;
  using stan::math::SQRT_TWO_PI;
  // The constants of wiener_lpdf.hpp.
  static constexpr double WIENER_ERR = 0.000001;
  static constexpr double PI_TIMES_WIENER_ERR = pi() * WIENER_ERR;
  static constexpr double LOG_PI_LOG_WIENER_ERR = LOG_PI - 6 * LOG_TEN;
  static constexpr double TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR =
      2.0 * SQRT_TWO_PI * WIENER_ERR;
  static constexpr double LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI =
      LOG_TWO / 2 + LOG_SQRT_PI;
  static constexpr double SQUARE_PI_OVER_TWO = (pi() * pi()) / 2;
  static constexpr double TWO_TIMES_LOG_SQRT_PI = 2.0 * LOG_SQRT_PI;

  const double one_minus_beta = 1.0 - beta;
  const double alpha2 = alpha * alpha;
  const double x = (y - tau) / alpha2;
  double kl, ks, tmp = 0;
  const double sqrt_x = std::sqrt(x);
  const double log_x = std::log(x);
  const double one_over_pi_times_sqrt_x = 1.0 / pi() * sqrt_x;
  if (PI_TIMES_WIENER_ERR * x < 1) {
    kl = std::sqrt(-2.0 * SQRT_PI * (LOG_PI_LOG_WIENER_ERR + log_x)) / sqrt_x;
    kl = (kl > one_over_pi_times_sqrt_x) ? kl : one_over_pi_times_sqrt_x;
  } else {
    kl = one_over_pi_times_sqrt_x;
  }
  const double tmp_expr0 = TWO_TIMES_SQRT_TWO_PI_TIMES_WIENER_ERR * sqrt_x;
  if (tmp_expr0 < 1) {
    ks = 2.0 + sqrt_x * std::sqrt(-2 * std::log(tmp_expr0));
    const double sqrt_x_plus_one = sqrt_x + 1.0;
    ks = (ks > sqrt_x_plus_one) ? ks : sqrt_x_plus_one;
  } else {
    ks = 2.0;
  }
  // d tmp / dx and d tmp / d(1 - beta), and the sum whose log is taken.
  double tmp_x = 0, tmp_u = 0, series = 0;
  if (ks < kl) {
    // Small t: S = sum_k z_k exp(-z_k^2 / 2x), z_k = (1 - beta) + 2k, and
    // tmp = log S - log(sqrt(2 pi)) - 1.5 log x.
    const double K = std::ceil(ks);
    const double tmp_expr1 = (K - 1.0) / 2.0;
    const double tmp_expr2 = std::ceil(tmp_expr1);
    double s_u = 0, s_x = 0;
    for (double k = -std::floor(tmp_expr1); k <= tmp_expr2; k++) {
      const double z = one_minus_beta + 2.0 * k;
      const double z2 = z * z;
      const double e = std::exp(-(z2) * 0.5 / x);
      tmp += z * e;
      if constexpr (Grad) {
        s_u += (1.0 - z2 / x) * e;  // d(z e)/dz
        s_x += z * z2 * e;          // 2 x^2 d(z e)/dx
      }
    }
    if constexpr (Grad) {
      tmp_u = s_u / tmp;
      tmp_x = s_x / (2.0 * x * x) / tmp - 1.5 / x;
    }
    series = tmp;
    tmp = std::log(tmp) - LOG_TWO_OVER_TWO_PLUS_LOG_SQRT_PI - 1.5 * log_x;
  } else {
    // Large t: L = sum_k k exp(-k^2 pi^2 x / 2) sin(k pi (1 - beta)), and
    // tmp = log L + log pi.
    const double K = std::ceil(kl);
    double l_u = 0, l_x = 0;
    for (double k = 1; k <= K; ++k) {
      const double e = std::exp(-(k * k) * (SQUARE_PI_OVER_TWO * x));
      const double arg = k * pi() * one_minus_beta;
      const double sin_arg = std::sin(arg);
      tmp += k * e * sin_arg;
      if constexpr (Grad) {
        l_x += k * k * k * e * sin_arg;
        l_u += k * k * e * cos_apart_from_sin(arg);
      }
    }
    if constexpr (Grad) {
      tmp_x = -SQUARE_PI_OVER_TWO * l_x / tmp;
      tmp_u = pi() * l_u / tmp;
    }
    series = tmp;
    tmp = std::log(tmp) + TWO_TIMES_LOG_SQRT_PI;
  }
  const double lp = delta * alpha * one_minus_beta -
                    delta * delta * x * alpha2 / 2.0 - std::log(alpha2) + tmp;
  if constexpr (Grad) {
    // lp = delta alpha u - delta^2 (y - tau) / 2 - 2 log alpha + tmp(x, u)
    // with u = 1 - beta and x = (y - tau) / alpha^2.
    const double d_y = tmp_x / alpha2 - delta * delta / 2.0;
    grad[0] = d_y;
    grad[1] = delta * one_minus_beta - 2.0 / alpha - 2.0 * x * tmp_x / alpha;
    grad[2] = -d_y;
    grad[3] = -delta * alpha - tmp_u;
    grad[4] = alpha * one_minus_beta - delta * (y - tau);
    // Stan Math's tape divides the adjoint by the sum at log(). Where the sum
    // is subnormal, that quotient can overflow, and the tape then gives NaN
    // or infinite partials where these are finite. Return NaN, so that the
    // caller takes the taped path and gets Stan Math's partials.
    if (!(series >= std::numeric_limits<double>::min()))
      for (int k = 0; k < 5; ++k)
        grad[k] = std::numeric_limits<double>::quiet_NaN();
  }
  return lp;
}

// ---- the seven-parameter density -----------------------------------------

using stan::math::internal::GradientCalc;

enum Wiener7Arg { kY, kA, kT0, kW, kV, kSv, kSw, kSt0 };
// The integrals of one lane: the density, or the partial of an argument (kY
// stands for the shared partial of y and t0). `cubature` receives one of
// these with every call.
constexpr int kDensity = 8;

// The cubature that wiener7_lpdf_lane uses: the hcubature above, with the
// relative tolerance that Stan Math asks for scaled by 0.01 for the density
// and by 0.1 for the partials. Tests pass one that wraps Stan Math's
// hcubature instead, to count its evaluations and to check that the rest of
// the lane matches Stan Math exactly.
//
// Why the scaling: the Genz-Malik error estimate (the difference of the
// degree-7 and degree-5 rules) can be 10 to 100 times too small for these
// integrands, worst where st0 reaches past y - t0 and the decision time goes
// to 0 inside the box. Upstream's loop never stopped early, so it never
// relied on the estimate. Measured against a reference converged to 1e-4 of
// the tolerance (itself within 5e-10 of nested Gauss-Kronrod), over the 272
// distinct lanes of cm_ddm's benchmark points and 600 random lanes (sw only,
// st0 only, both; precision 1e-3, 1e-4, 1e-5): at the requested tolerance,
// 29 cm_ddm lanes missed `precision` in log p or a partial, by up to 0.035;
// with these scales no set has more misses than upstream (2 on cm_ddm, from
// partials near 1e-3 that upstream misses too), the worst log p error is
// 1.4e-5, and cm_ddm takes 2.9 million integrand evaluations against
// upstream's 11.3 million. Where the first rule meets the tighter tolerance
// too (the conformance points), the result is upstream's, bitwise.
struct FixedCubature {
  static constexpr double kDensityScale = 0.01;
  static constexpr double kPartialScale = 0.1;
  CubatureStats* stats = nullptr;
  template <typename F, typename ParsTuple>
  double operator()(int site, const F& integrand, const ParsTuple& pars,
                    int dim, const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                    int max_eval, double abs_err, double rel_err) const {
    const double scale = site == kDensity ? kDensityScale : kPartialScale;
    return wiener::hcubature(integrand, pars, dim, a, b, max_eval, abs_err,
                             rel_err * scale, stats);
  }
};

// The integrand's weight in wiener7_integrate: 1, as in Stan Math.
struct Unweighted {
  template <typename X>
  double operator()(const X&) const {
    return 1.0;
  }
};

// wiener7_integrate from wiener_full_lpdf.hpp, on `cubature`, with the
// integrand multiplied by weight(x) at the point x of the unit box.
template <GradientCalc GradSW, GradientCalc GradW7 = GradientCalc::OFF,
          typename Weight = Unweighted, typename Cubature,
          typename Wiener7FunctorT, typename... TArgs>
double wiener7_integrate(const Cubature& cubature, int site,
                         const Wiener7FunctorT& wiener7_functor,
                         double hcubature_err, TArgs&&... args) {
  const auto functor = [&wiener7_functor, &cubature,
                        site](auto&&... integration_args) {
    return cubature(
        site,
        [&wiener7_functor](auto&& x, auto&& y, auto&& a, auto&& v, auto&& w,
                           auto&& t0, auto&& sv, auto&& sw, auto&& st0,
                           auto&& log_error) {
          stan::scalar_seq_view<decltype(x)> x_vec(x);
          const auto sw_val = GradSW ? 0 : sw;
          const auto new_t0 = t0 + st0 * x_vec[(sw_val != 0) ? 1 : 0];
          if (y - new_t0 <= 0) return 0.0;
          const auto new_w = w + sw_val * (x_vec[0] - 0.5);
          const double value =
              double(stan::math::internal::conditionally_grad_sw<GradSW>(
                  wiener7_functor, y - new_t0, a, v, new_w, sv, sw, log_error));
          if constexpr (std::is_same_v<Weight, Unweighted>) {
            return value;
          } else {
            return Weight{}(x_vec, sw_val != 0) * value;
          }
        },
        integration_args...);
  };
  return stan::math::internal::estimate_with_err_check<0, 8, GradW7,
                                                       GradientCalc::ON>(
      functor, hcubature_err, args...);
}

// Weights for the partials of sw and st0 in the coordinates of the unit box
// (x[0] for w when sw != 0, the last x for t0). The density is
//   p = integral of p5(y - t0 - st0 x_t, w + sw (x_w - 1/2)) over the box,
// so
//   dp/dsw  = integral of (x_w - 1/2) dp5/dw,
//   dp/dst0 = integral of -x_t dp5/dy.
// (Where y < t0 + st0 the box is clipped at p5 = 0, so the moving edge adds
// nothing.)
struct SwWeight {
  template <typename X>
  double operator()(const X& x, bool) const {
    return x[0] - 0.5;
  }
};
struct St0Weight {
  template <typename X>
  double operator()(const X& x, bool has_sw) const {
    return -x[has_sw ? 1 : 0];
  }
};

// Below these values of sw and st0, their partials are integrated with the
// weights above. From these values up, they take Stan Math's formulas, which
// differentiate the limits of the integral. For st0 that is
//   d log p / d st0 = -1 / st0 + p(t0 + st0) / (st0 p):
// two terms of order 1 / st0 that cancel to the partial, so the error of
// the two integrals is multiplied by 1 / st0 (by 1 / sw for sw). At
// st0 = 1e-10 Stan Math gives 2.4392 for 2.4674, and at sw = 1e-10 it is
// off by up to 0.03. Measured against a reference integrated to 1e-2 of the
// tolerance on five lanes, with the other variability 0 or 0.1, Stan
// Math's formulas are off by at most 2.3e-7 at 0.01 (2.3e-6 at 0.001,
// precision 1e-4), and the weighted integrals by at most 5.7e-8 at any
// value from 0.001 to 0.3. The conformance points (sw = 0.1, st0 = 0.05)
// stay on Stan Math's formulas, and so give its result bitwise.
constexpr double kSmallSw = 0.01;
constexpr double kSmallSt0 = 0.01;

// One observation of wiener_lpdf(y | a, t0, w, v, sv, sw, st0, precision)
// with sw != 0 or st0 != 0 (the caller sends the others to the
// five-parameter density, as Stan Math does). Returns log(density) and, when
// `grad` is set, writes the partial of every argument whose bit is set in
// `active` (argument order y, a, t0, w, v, sv, sw, st0) and zero for the
// others. The caller has checked the arguments.
template <typename Cubature = FixedCubature>
double wiener7_lpdf_lane(const double* arg, double precision, unsigned active,
                         double* grad, const Cubature& cubature = {}) {
  namespace smi = stan::math::internal;
  using stan::math::LOG_TWO;
  const double y_value = arg[kY], a_value = arg[kA], t0_value = arg[kT0],
               w_value = arg[kW], v_value = arg[kV], sv_value = arg[kSv],
               sw_value = arg[kSw], st0_value = arg[kSt0];
  const double log_error_density = std::log(1e-6);
  const double error_bound = precision;
  const double log_error_derivative = std::log(error_bound);
  const double absolute_error_hcubature = 0.0;
  const double relative_error_hcubature = .9 * error_bound;
  const double log_error_absolute = std::log(1e-12);
  const int maximal_evaluations_hcubature = 6000;
  const int dim = (sw_value != 0) + (st0_value != 0);
  Eigen::VectorXd xmin = Eigen::VectorXd::Zero(dim);
  Eigen::VectorXd xmax = Eigen::VectorXd::Ones(dim);
  if (st0_value != 0)
    xmax[dim - 1] = std::fmin(1.0, (y_value - t0_value) / st0_value);
  double hcubature_err = log_error_absolute - log_error_density + LOG_TWO + 1;
  const auto params =
      std::make_tuple(y_value, a_value, v_value, w_value, t0_value, sv_value,
                      sw_value, st0_value, log_error_absolute - LOG_TWO);
  auto integrate = [&](int site, auto&& f) {
    return wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
        cubature, site, f, hcubature_err, params, dim, xmin, xmax,
        maximal_evaluations_hcubature, absolute_error_hcubature,
        relative_error_hcubature / 2);
  };
  const double density = integrate(kDensity, [](auto&&... args) {
    return smi::wiener5_density<GradientCalc::ON>(args...);
  });
  const double log_density = std::log(density);
  if (!grad) return log_density;
  for (int k = 0; k < 8; ++k) grad[k] = 0.0;
  hcubature_err = log_error_absolute - log_error_derivative +
                  std::log(std::fabs(density)) + LOG_TWO + 1;
  const auto is_active = [&](int k) { return (active >> k) & 1u; };
  if (is_active(kY) || is_active(kT0)) {
    const double deriv_t_7 =
        integrate(kY,
                  [](auto&&... args) {
                    return smi::wiener5_grad_t<GradientCalc::ON>(args...);
                  }) /
        density;
    if (is_active(kY)) grad[kY] = deriv_t_7;
    if (is_active(kT0)) grad[kT0] = -deriv_t_7;
  }
  if (is_active(kA))
    grad[kA] =
        integrate(kA,
                  [](auto&&... args) {
                    return smi::wiener5_grad_a<GradientCalc::ON>(args...);
                  }) /
        density;
  if (is_active(kW))
    grad[kW] = wiener7_integrate<GradientCalc::OFF, GradientCalc::ON>(
                   cubature, kW,
                   [](auto&&... args) {
                     return smi::wiener5_grad_w<GradientCalc::ON>(args...);
                   },
                   hcubature_err, params, dim, xmin, xmax,
                   maximal_evaluations_hcubature, absolute_error_hcubature,
                   relative_error_hcubature / 2) /
               density;
  if (is_active(kV))
    grad[kV] =
        integrate(kV,
                  [](auto&&... args) {
                    return smi::wiener5_grad_v<GradientCalc::ON>(args...);
                  }) /
        density;
  if (is_active(kSv))
    grad[kSv] =
        integrate(kSv,
                  [](auto&&... args) {
                    return smi::wiener5_grad_sv<GradientCalc::ON>(args...);
                  }) /
        density;
  if (is_active(kSw) && sw_value != 0 && sw_value < kSmallSw) {
    grad[kSw] =
        wiener7_integrate<GradientCalc::OFF, GradientCalc::ON, SwWeight>(
            cubature, kSw,
            [](auto&&... args) {
              return smi::wiener5_grad_w<GradientCalc::ON>(args...);
            },
            hcubature_err, params, dim, xmin, xmax,
            maximal_evaluations_hcubature, absolute_error_hcubature,
            relative_error_hcubature / 2) /
        density;
  } else if (is_active(kSw) && sw_value != 0) {
    double derivative;
    if (st0_value == 0) {
      derivative = smi::estimate_with_err_check<6, 0, GradientCalc::OFF,
                                                GradientCalc::ON>(
          [](auto&&... args) { return smi::wiener7_grad_sw(args...); },
          hcubature_err, y_value - t0_value, a_value, v_value, w_value,
          sv_value, sw_value, log_error_absolute - LOG_TWO);
    } else {
      // One dimension, nondecision time. Stan Math integrates it over
      // [0, 1], past the support when y < t0 + st0: then the integrand is
      // zero at every node that lies above xmax[1].
      const Eigen::VectorXd tmin = Eigen::VectorXd::Zero(1);
      const Eigen::VectorXd tmax = Eigen::VectorXd::Constant(1, xmax[1]);
      derivative = wiener7_integrate<GradientCalc::ON, GradientCalc::OFF>(
          cubature, kSw,
          [](auto&&... args) { return smi::wiener7_grad_sw(args...); },
          hcubature_err, params, 1, tmin, tmax, maximal_evaluations_hcubature,
          absolute_error_hcubature, relative_error_hcubature / 2);
    }
    grad[kSw] = derivative / density - 1.0 / sw_value;
  }
  if (is_active(kSt0) && st0_value != 0) {
    if (y_value - (t0_value + st0_value) <= 0) {
      grad[kSt0] = -1 / st0_value;
    } else if (st0_value < kSmallSt0) {
      grad[kSt0] =
          wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF, St0Weight>(
              cubature, kSt0,
              [](auto&&... args) {
                return smi::wiener5_grad_t<GradientCalc::ON>(args...);
              },
              hcubature_err, params, dim, xmin, xmax,
              maximal_evaluations_hcubature, absolute_error_hcubature,
              relative_error_hcubature / 2) /
          density;
    } else {
      const double t0_st0 = t0_value + st0_value;
      double f;
      if (sw_value == 0) {
        f = smi::estimate_with_err_check<5, 0, GradientCalc::OFF,
                                         GradientCalc::ON>(
            [](auto&&... args) {
              return smi::wiener5_density<GradientCalc::ON>(args...);
            },
            log_error_derivative + std::log(st0_value), y_value - t0_st0,
            a_value, v_value, w_value, sv_value, log_error_absolute - LOG_TWO);
      } else {
        const double new_error = log_error_absolute - LOG_TWO;
        auto params_st =
            std::make_tuple(y_value, a_value, v_value, w_value, t0_st0,
                            sv_value, sw_value, 0.0, new_error);
        f = wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
            cubature, kSt0,
            [](auto&&... args) {
              return smi::wiener5_density<GradientCalc::ON>(args...);
            },
            hcubature_err, params_st, 1, xmin, xmax,
            maximal_evaluations_hcubature, absolute_error_hcubature,
            relative_error_hcubature / 2.0);
      }
      grad[kSt0] = -1 / st0_value + f / st0_value / density;
    }
  }
  return log_density;
}

// The argument checks of wiener_full_lpdf.hpp as one predicate. False when
// Stan Math would throw (the caller then lets Stan Math throw its message).
inline bool wiener7_arguments_valid(const double* arg) {
  const double y = arg[kY], a = arg[kA], t0 = arg[kT0], w = arg[kW],
               v = arg[kV], sv = arg[kSv], sw = arg[kSw], st0 = arg[kSt0];
  const auto finite = [](double x) { return std::isfinite(x); };
  return y > 0 && finite(y) && a > 0 && finite(a) && finite(v) && w < 1 &&
         w > 0 && t0 >= 0 && finite(t0) && sv >= 0 && finite(sv) && sw >= 0 &&
         sw <= 1 && st0 >= 0 && finite(st0) && y > t0 && w - .5 * sw > 0 &&
         w + .5 * sw < 1;
}

}  // namespace
}  // namespace wiener
}  // namespace stanli

#endif
