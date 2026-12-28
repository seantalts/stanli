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

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/ceil.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/cos.hpp>
#include <stan/math/prim/fun/eval.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/fmax.hpp>
#include <stan/math/prim/fun/fmin.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_Phi.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/sign.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/hcubature.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
// Stan Math's wiener4 headers call these without including them.
#include <stan/math/prim/prob/std_normal_lcdf.hpp>
#include <stan/math/prim/prob/std_normal_lpdf.hpp>
// wiener5_lpdf.hpp and wiener_full_lpdf.hpp include the
// <stan/math/prim/fun.hpp> umbrella even though they only use the scalar/matrix
// headers included above. Guard it out so unity_matrix_gp.cpp avoids parsing
// hundreds of unrelated special-function headers.
#ifdef STAN_MATH_PRIM_FUN_HPP
#include <stan/math/prim/prob/wiener4_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener4_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <stan/math/prim/prob/wiener_full_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lpdf.hpp>
#else
#define STAN_MATH_PRIM_FUN_HPP
#include <stan/math/prim/prob/wiener4_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener4_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <stan/math/prim/prob/wiener_full_lccdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lcdf_unnorm.hpp>
#include <stan/math/prim/prob/wiener_full_lpdf.hpp>
#undef STAN_MATH_PRIM_FUN_HPP
#endif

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

// ---- one integrand type for every seven-parameter integral --------------
//
// Stan Math passes each integrand to hcubature as its own lambda, so every
// integral instantiates the cubature drivers (hcubature, integrate_GenzMalik
// and gauss_kronrod) again: about 60 copies and 1 MB of code in this
// file's kernel, and about 16 s of GCC time. Here every integrand has the
// type Integrand7, a function pointer and the spec of one integral, so each
// driver is compiled once. The arithmetic of each integrand is Stan Math's,
// in the same order, so a call gives the same bits.

// The integrand's arguments after the point x, as Stan Math packs them:
// y, a, v, w, t0, sv, sw, st0, log_error.
using Pars7 = std::tuple<double, double, double, double, double, double, double,
                         double, double>;

struct Integrand7 {
  double (*fn)(const void* spec, const double* x, const double* pars);
  const void* spec;
  // x is a double (gauss_kronrod) or an Eigen expression of at most three
  // coordinates (integrate_GenzMalik). Both are read into an array.
  template <typename X>
  double operator()(const X& x, double y, double a, double v, double w,
                    double t0, double sv, double sw, double st0,
                    double log_error) const {
    double xs[3] = {0.0, 0.0, 0.0};
    if constexpr (std::is_arithmetic_v<X>) {
      xs[0] = x;
    } else {
      for (Eigen::Index i = 0; i < x.size() && i < 3; ++i) xs[i] = x(i);
    }
    const double pars[9] = {y, a, v, w, t0, sv, sw, st0, log_error};
    return fn(spec, xs, pars);
  }
};

// The Stan Math functions under the integrals.
enum class Fn7 {
  W5Density,    // wiener5_density<ON>
  W5GradT,      // wiener5_grad_t<ON>
  W5GradA,      // wiener5_grad_a<ON>
  W5GradW,      // wiener5_grad_w<ON>
  W5GradV,      // wiener5_grad_v<ON>
  W5GradSv,     // wiener5_grad_sv<ON>
  W7GradSw,     // wiener7_grad_sw
  W4Dist,       // wiener4_distribution<ON>
  W4CdfGradA,   // wiener4_cdf_grad_a
  W4CdfGradW,   // wiener4_cdf_grad_w
  W4CdfGradV,   // wiener4_cdf_grad_v
  W4Ccdf,       // wiener4_ccdf
  W4CcdfGradA,  // wiener4_ccdf_grad_a
  W4CcdfGradW,  // wiener4_ccdf_grad_w
  W4CcdfGradV,  // wiener4_ccdf_grad_v
};

// Exact-bit helper matching stan::math::log_sum_exp(a, b) while skipping
// exp+log1p when exp(-|a - b|) is strictly below half an ULP of max(a, b).
[[gnu::always_inline]] inline bool wiener_neg_exp_negligible(
    double hi, double d) noexcept {
  return (d < -38.0 && std::fabs(hi) >= 1.0) ||
         (d < -44.0 && std::fabs(hi) >= 1e-2) || (d < -746.0 && hi != 0.0);
}

[[gnu::always_inline]] inline double wiener_lse_exact(double a,
                                                      double b) noexcept {
  const double neg_inf = -std::numeric_limits<double>::infinity();
  if (a <= neg_inf) return b;
  if (b <= neg_inf) return a;
  const double hi = a > b ? a : b;
  const double d = a > b ? b - a : a - b;
  if (wiener_neg_exp_negligible(hi, d)) return hi;
  return hi + std::log1p(std::exp(d));
}

[[gnu::always_inline]] inline double wiener_lde_exact(double hi,
                                                      double lo) noexcept {
  const double d = lo - hi;
  if (std::isfinite(hi) && wiener_neg_exp_negligible(hi, d)) return hi;
  if (d > stan::math::LOG_HALF) return hi + std::log(-std::expm1(d));
  return hi + std::log1p(-std::exp(d));
}

inline const double* wiener_log_int_table() noexcept {
  static constexpr int kN = 128;
  static const double* table = []() {
    static double t[kN];
    t[0] = -std::numeric_limits<double>::infinity();
    for (int k = 1; k < kN; ++k) t[k] = std::log(static_cast<double>(k));
    return t;
  }();
  return table;
}

[[gnu::always_inline]] inline bool wiener_can_skip(double hi,
                                                   double term_ub) noexcept {
  return std::isfinite(hi) && wiener_neg_exp_negligible(hi, term_ub - hi);
}

struct Wiener5Base {
  double y, a, y_asq, one_m_w, log_a, two_log_a, log_y, log_y_asq;
  double log_error_term;
};

[[gnu::always_inline]] inline Wiener5Base wiener5_make_base(
    double y, double a, double v, double w, double sv) noexcept {
  const double one_m_w = 1.0 - w;
  const double neg_v = -v;
  const double sv_sqr = sv * sv;
  const double one_plus_svsqr_y = 1.0 + sv_sqr * y;
  const double two_avw = 2.0 * a * neg_v * one_m_w;
  const double log_a = std::log(a);
  const double two_log_a = 2.0 * log_a;
  const double log_y = std::log(y);
  const double a_omw = a * one_m_w;
  const double log_error_term =
      (sv_sqr * (a_omw * a_omw) - two_avw - (neg_v * neg_v) * y) / 2.0 /
          one_plus_svsqr_y -
      two_log_a - 0.5 * std::log(one_plus_svsqr_y);
  return {y,         a,     y / (a * a),       one_m_w,       log_a,
          two_log_a, log_y, log_y - two_log_a, log_error_term};
}

[[gnu::always_inline]] inline double wiener5_n_small_fast(
    const Wiener5Base& b, bool density, bool grad_w, double error) noexcept {
  static constexpr double kDC = stan::math::LOG_TWO + stan::math::LOG_PI;
  static const double kGC = std::log(8.0) - std::log(27.0) + stan::math::LOG_PI;
  const bool dg = density || grad_w;
  const double n1 =
      (std::sqrt((density ? 2.0 : 3.0) * b.y_asq) + b.one_m_w) * 0.5;
  const double u = std::fmin(
      dg ? -1.0 : -3.0,
      (dg ? kDC : kGC) + (dg ? 2.0 : 4.0) * b.log_y_asq + 2.0 * error);
  const double arg =
      -(dg ? 1.0 : 3.0) * b.y_asq * (u - std::sqrt(-2.0 * u - 2.0));
  if (arg <= 0.0) return std::ceil(n1);
  const double n2 = 0.5 * (std::sqrt(arg) + (grad_w ? b.one_m_w : -b.one_m_w));
  return std::ceil(std::fmax(n1, n2));
}

[[gnu::always_inline]] inline double wiener5_n_large_fast(
    const Wiener5Base& b, bool density, bool grad_w, double error) noexcept {
  static constexpr double kPi = stan::math::pi();
  static constexpr double kPiSq = kPi * kPi;
  if (density) {
    const double n1 = 1.0 / (kPi * std::sqrt(b.y_asq));
    const double two_l = -2.0 * (stan::math::LOG_PI + b.log_y_asq + error);
    const double n2 = two_l >= 0.0 ? std::sqrt(two_l / (kPiSq * b.y_asq)) : 0.0;
    return std::ceil(std::fmax(n1, n2));
  }
  static const double kWC =
      std::log(4.0) - std::log(9.0) + 2.0 * stan::math::LOG_PI;
  static const double kGC = std::log(3.0) - std::log(5.0) + stan::math::LOG_PI;
  const double n1 = std::sqrt((grad_w ? 2.0 : 3.0) / b.y_asq) / kPi;
  const double u =
      std::fmin(-1.0, grad_w ? (kWC + 3.0 * b.log_y_asq + 2.0 * error)
                             : (kGC + 2.0 * b.log_y_asq + error));
  const double d = -(u - std::sqrt(-2.0 * u - 2.0));
  const double arg = grad_w ? d : (2.0 / kPiSq / b.y_asq) * d;
  const double n2 =
      arg > 0.0 ? (grad_w ? std::sqrt(arg / b.y_asq) / kPi : std::sqrt(arg))
                : n1;
  return std::ceil(std::fmax(n1, n2));
}

// Evaluates small-t series in factored linear space (exp(t0) * (sp - sn)) to
// avoid per-term std::log/std::log1p/log_diff_exp when well-conditioned.
// With both n_d > 0 and n_g > 0, shares each exp factor between mult=1 and
// mult=3. Returns false to fall back to the exact log-space loop.
inline bool wiener5_small_t_linear(double y_asq, double q, double n_d,
                                   double n_g, double& t0_out, double& lin_d,
                                   double& lin_g) noexcept {
  const double n_max = std::fmax(n_d, n_g);
  if (!(q >= 1e-10 && q < 1.0 && n_max >= 1.0 && n_max < 1e4 &&
        n_max == std::floor(n_max)))
    return false;
  const double s = 1.0 / (2.0 * y_asq);
  if (!(s > 0.0 && std::isfinite(s))) return false;
  const double q2 = q * q;
  double sp1 = n_d > 0.0 ? q : 0.0, sn1 = 0.0;
  double sp3 = n_g > 0.0 ? (q * q2) : 0.0, sn3 = 0.0;
  bool p_done = false, m_done = false;
  const double x_peak = std::sqrt((n_g > 0.0 ? 3.0 : 1.0) / (2.0 * s));
  auto can_prune = [&](double w, double d) {
    if (d < -746.0) return true;
    if (!(w > x_peak && d < -50.0)) return false;
    const double sref = (n_d > 0.0 && n_g > 0.0) ? std::fmin(sp1, sp3)
                        : n_d > 0.0              ? sp1
                                                 : sp3;
    const double poly = n_g > 0.0 ? (w * w * w) : w;
    return poly <= 1e4 * sref;
  };
  for (double k = 1.0; k <= n_max && !(p_done && m_done); k += 1.0) {
    if (!p_done) {
      const double wp = q + 2.0 * k, dp = -4.0 * k * (k + q) * s;
      if (can_prune(wp, dp)) {
        p_done = true;
      } else {
        const double ep = std::exp(dp);
        if (k <= n_d) sp1 += wp * ep;
        if (k <= n_g) sp3 += (wp * wp * wp) * ep;
      }
    }
    if (!m_done) {
      const double wm = 2.0 * k - q, dm = -4.0 * k * (k - q) * s;
      if (can_prune(wm, dm)) {
        m_done = true;
      } else {
        const double em = std::exp(dm);
        if (k <= n_d) sn1 += wm * em;
        if (k <= n_g) sn3 += (wm * wm * wm) * em;
      }
    }
  }
  const bool ok_d = n_d <= 0.0 || (std::isfinite(sp1) && std::isfinite(sn1) &&
                                   sp1 > 2.0 * sn1);
  const bool ok_g = n_g <= 0.0 || (std::isfinite(sp3) && std::isfinite(sn3) &&
                                   sp3 > 2.0 * sn3);
  if (!ok_d || !ok_g) return false;
  t0_out = -q2 * s;
  lin_d = sp1 - sn1;
  lin_g = sp3 - sn3;
  return true;
}

// Mirrors immutable deps/math wiener5_lpdf.hpp's wiener5_log_sum_exp to skip
// negligible exp+log1p terms via wiener_lse_exact while matching bit-for-bit.
[[gnu::noinline]] inline std::pair<double, int> wiener5_log_sum_exp_fast_impl(
    bool density, double y_asq, double one_m_w, double n_terms_small_t,
    double n_terms_large_t) noexcept {
  const bool small_t = density ? (2.0 * n_terms_small_t <= n_terms_large_t)
                               : (2.0 * n_terms_small_t < n_terms_large_t);
  const double scaling = small_t ? 1.0 / (2.0 * y_asq) : y_asq * 0.5;
  const double mult = density ? 1.0 : 3.0;
  double fplus = -std::numeric_limits<double>::infinity();
  double fminus = -std::numeric_limits<double>::infinity();
  if (small_t) {
    constexpr int kMaxBuf = 64;
    bool used_fast = false;
    if (one_m_w > 0.0 && one_m_w < 1.0 && scaling > 0.0 &&
        std::isfinite(scaling) && n_terms_small_t >= 1.0 &&
        n_terms_small_t < 1e9 &&
        n_terms_small_t == std::floor(n_terms_small_t)) {
      const double x_peak = std::sqrt(mult / (2.0 * scaling));
      const double t0 = mult * std::log(one_m_w) - one_m_w * one_m_w * scaling;
      double p_hi = t0, m_hi = -std::numeric_limits<double>::infinity();
      double tp_buf[kMaxBuf], tm_buf[kMaxBuf];
      int np = 0, nm = 0;
      bool p_done = false, m_done = false, overflow = false;
      for (double k = 1.0; k <= n_terms_small_t && !(p_done && m_done);
           k += 1.0) {
        if (!p_done) {
          const double wp = one_m_w + 2.0 * k;
          const double tp = mult * std::log(wp) - wp * wp * scaling;
          if (wp > x_peak && wiener_can_skip(p_hi, tp)) {
            p_done = true;
          } else if (np < kMaxBuf) {
            tp_buf[np++] = tp;
            if (tp > p_hi) p_hi = tp;
          } else {
            overflow = true;
            break;
          }
        }
        if (!m_done) {
          const double neg_wm = 2.0 * k - one_m_w;
          const double tm = mult * std::log(neg_wm) - neg_wm * neg_wm * scaling;
          if (neg_wm > x_peak && wiener_can_skip(m_hi, tm)) {
            m_done = true;
          } else if (nm < kMaxBuf) {
            tm_buf[nm++] = tm;
            if (tm > m_hi) m_hi = tm;
          } else {
            overflow = true;
            break;
          }
        }
      }
      if (!overflow) {
        for (int i = np - 1; i >= 0; --i)
          fplus = wiener_lse_exact(fplus, tp_buf[i]);
        for (int i = nm - 1; i >= 0; --i)
          fminus = wiener_lse_exact(fminus, tm_buf[i]);
        fplus = wiener_lse_exact(fplus, t0);
        used_fast = true;
      }
    }
    if (!used_fast) {
      for (double k = n_terms_small_t; k >= 1.0; k -= 1.0) {
        const double wp = one_m_w + 2.0 * k, wm = one_m_w - 2.0 * k;
        fplus =
            wiener_lse_exact(fplus, mult * std::log(wp) - wp * wp * scaling);
        fminus =
            wiener_lse_exact(fminus, mult * std::log(-wm) - wm * wm * scaling);
      }
      fplus = wiener_lse_exact(
          fplus, mult * std::log(one_m_w) - one_m_w * one_m_w * scaling);
    }
  } else {
    constexpr double kPi = 3.1415926535897932384626433832795;
    const double* log_tab = wiener_log_int_table();
    for (double k = n_terms_large_t; k >= 1.0; k -= 1.0) {
      const double pi_k = k * kPi;
      const int ki = static_cast<int>(k);
      const double log_k =
          (k >= 1.0 && k < 128.0 && static_cast<double>(ki) == k) ? log_tab[ki]
                                                                  : std::log(k);
      const double base_term = mult * log_k - pi_k * pi_k * scaling;
      if (wiener_can_skip(fplus, base_term) &&
          wiener_can_skip(fminus, base_term))
        continue;
      const double check = std::sin(pi_k * one_m_w);
      if (check > 0.0)
        fplus = wiener_lse_exact(fplus, base_term + std::log(check));
      else if (check < 0.0)
        fminus = wiener_lse_exact(fminus, base_term + std::log(-check));
    }
  }
  const int current_sign = (fplus < fminus) ? -1 : 1;
  const double neg_inf = -std::numeric_limits<double>::infinity();
  if (fplus == neg_inf) return {fminus, current_sign};
  if (fminus == neg_inf) return {fplus, current_sign};
  if (fplus > fminus) return {wiener_lde_exact(fplus, fminus), 1};
  if (fplus < fminus) return {wiener_lde_exact(fminus, fplus), -1};
  return {neg_inf, current_sign};
}

template <bool NaturalScale>
inline double wiener5_density_fast_pre(const Wiener5Base& b, double log_err,
                                       bool fast_small_t = false) noexcept {
  const double log_error = log_err - b.log_error_term;
  const double n_small = wiener5_n_small_fast(b, true, false, log_error);
  const double n_large = wiener5_n_large_fast(b, true, false, log_error);
  const bool is_small = 2.0 * n_small <= n_large;
  const double pref = is_small ? (b.log_error_term - 0.5 * stan::math::LOG_TWO -
                                  stan::math::LOG_SQRT_PI - 1.5 * b.log_y_asq)
                               : (b.log_error_term + stan::math::LOG_PI);
  double t0, lin_d, lin_g;
  if (fast_small_t && is_small &&
      wiener5_small_t_linear(b.y_asq, b.one_m_w, n_small, 0.0, t0, lin_d,
                             lin_g)) {
    const double ld_base = pref + t0;
    if constexpr (NaturalScale)
      if (ld_base > -700.0 && ld_base < 700.0) return lin_d * std::exp(ld_base);
    const double ld = ld_base + std::log(lin_d);
    return NaturalScale ? std::exp(ld) : ld;
  }
  const double res =
      wiener5_log_sum_exp_fast_impl(true, b.y_asq, b.one_m_w, n_small, n_large)
          .first;
  const double ld =
      is_small ? (pref + res) : (b.log_error_term + res + stan::math::LOG_PI);
  return NaturalScale ? std::exp(ld) : ld;
}

template <bool NaturalScale>
inline double wiener5_density_fast(double y, double a, double v, double w,
                                   double sv, double log_err,
                                   bool fast_small_t = false) noexcept {
  return wiener5_density_fast_pre<NaturalScale>(
      wiener5_make_base(y, a, v, w, sv), log_err, fast_small_t);
}

// Unified gradient w.r.t. t (IsT=true) or a (IsT=false).
template <bool IsT, bool WrtLog>
inline double wiener5_grad_ta_fast(double y, double a, double v, double w,
                                   double sv, double log_err,
                                   bool fast_small_t = false) noexcept {
  const Wiener5Base b = wiener5_make_base(y, a, v, w, sv);
  const double sv_sqr = sv * sv, one_plus = 1.0 + sv_sqr * b.y;
  const double a_omw = b.a * b.one_m_w;
  const double dp1 =
      IsT ? (-0.5 *
             (sv_sqr * sv_sqr * (b.y + a_omw * a_omw) +
              sv_sqr * (1.0 - 2.0 * b.a * (-v) * b.one_m_w) + v * v) /
             (one_plus * one_plus))
          : ((v * b.one_m_w + sv_sqr * (b.one_m_w * b.one_m_w) * b.a) /
             one_plus);
  const double log_error = IsT ? ((log_err - b.log_error_term) + b.two_log_a)
                               : (log_err - b.log_error_term + 3.0 * b.log_a -
                                  b.log_y - stan::math::LOG_TWO);
  const double n_small = wiener5_n_small_fast(b, false, false, log_error);
  const double n_large = wiener5_n_large_fast(b, false, false, log_error);
  const double lead = IsT ? (dp1 - 1.5 / b.y) : (dp1 + 1.0 / b.a);
  const double err_ld = std::log(
      std::fmax(std::fabs(lead), std::fabs(IsT ? dp1 : (dp1 - 2.0 / b.a))));
  const double lg_s =
      IsT ? (b.log_error_term - b.two_log_a - 1.5 * stan::math::LOG_TWO -
             stan::math::LOG_SQRT_PI - 3.5 * b.log_y_asq)
          : (-0.5 * stan::math::LOG_TWO - stan::math::LOG_SQRT_PI -
             2.5 * b.log_y + 2.0 * b.two_log_a + b.log_error_term);
  if constexpr (WrtLog) {
    if (fast_small_t && 2.0 * n_small < n_large) {
      const double ld_err = (log_err - err_ld) - b.log_error_term;
      const double n_sd = wiener5_n_small_fast(b, true, false, ld_err);
      const double n_ld = wiener5_n_large_fast(b, true, false, ld_err);
      double t0, lin_d, lin_g;
      if (2.0 * n_sd <= n_ld &&
          wiener5_small_t_linear(b.y_asq, b.one_m_w, n_sd, n_small, t0, lin_d,
                                 lin_g)) {
        const double ld_b = b.log_error_term - 0.5 * stan::math::LOG_TWO -
                            stan::math::LOG_SQRT_PI - 1.5 * b.log_y_asq + t0;
        const double lg_b = lg_s + t0;
        if (ld_b > -700.0 && ld_b < 700.0 && lg_b > -700.0 && lg_b < 700.0) {
          const double term = lin_g * std::exp(lg_b);
          return lead * (lin_d * std::exp(ld_b)) + (IsT ? term : -term);
        }
      }
    }
  }
  const auto res = wiener5_log_sum_exp_fast_impl(false, b.y_asq, b.one_m_w,
                                                 n_small, n_large);
  const double ld = wiener5_density_fast_pre<false>(b, log_err - err_ld);
  const double ans =
      (2.0 * n_small < n_large)
          ? lead + (IsT ? res.second : -res.second) *
                       std::exp(lg_s + res.first - ld)
          : (IsT ? dp1 : (dp1 - 2.0 / b.a)) +
                (IsT ? -res.second : res.second) *
                    std::exp(
                        (IsT ? (b.log_error_term - b.two_log_a +
                                3.0 * stan::math::LOG_PI - stan::math::LOG_TWO)
                             : (b.log_y + b.log_error_term -
                                3.0 * (b.log_a - stan::math::LOG_PI))) +
                        res.first - ld);
  return WrtLog ? ans * std::exp(ld) : ans;
}

inline double wiener5_grad_w_fast_base(const Wiener5Base& b, double v,
                                       double sv, double log_err) noexcept {
  const double q = b.one_m_w, sv_sqr = sv * sv;
  const double pref_grad_w =
      (-b.a * v - (b.a * b.a) * sv_sqr * q) / (1.0 + sv_sqr * b.y);
  const double log_error = log_err - b.log_error_term;
  const double n_sd = wiener5_n_small_fast(b, true, false, log_error);
  const double n_ld = wiener5_n_large_fast(b, true, false, log_error);
  double raw = 0.0, draw_dw = 0.0;
  if (2.0 * n_sd <= n_ld) {
    const int n_small = static_cast<int>(
        std::fmax(n_sd, wiener5_n_small_fast(b, false, true, log_error)));
    const double two_y = 2.0 * b.y_asq, max_log = -(q * q) / two_y;
    for (int k = -n_small; k <= n_small; ++k) {
      const double z = q + 2.0 * static_cast<double>(k), z2 = z * z;
      const double d = -z2 / two_y - max_log;
      if (d < -746.0) continue;
      const double e = std::exp(d);
      raw += z * e;
      draw_dw += (z2 / b.y_asq - 1.0) * e;
    }
  } else {
    const int n_large = static_cast<int>(
        std::fmax(n_ld, wiener5_n_large_fast(b, false, true, log_error)));
    static constexpr double kPi = stan::math::pi();
    const double half_pi2_y = 0.5 * (kPi * kPi) * b.y_asq;
    for (int k = 1; k <= n_large; ++k) {
      const double kd = static_cast<double>(k), kd2 = kd * kd;
      const double d = -(kd2 - 1.0) * half_pi2_y;
      if (d < -746.0) break;
      const double exp_term = std::exp(d), angle = kd * kPi * q;
      raw += kd * std::sin(angle) * exp_term;
      draw_dw += -kd2 * kPi * std::cos(angle) * exp_term;
    }
  }
  return pref_grad_w + draw_dw / raw;
}

// fn(y, a, v, w, s, log_error), where s is sv for the wiener5 functions and
// the four-parameter cdf for the cdf partials.
inline double call6(Fn7 fn, double y, double a, double v, double w, double s,
                    double log_error, bool fast_small_t = false) {
  namespace smi = stan::math::internal;
  switch (fn) {
    case Fn7::W5Density:
      return wiener5_density_fast<true>(y, a, v, w, s, log_error, fast_small_t);
    case Fn7::W5GradT:
      return wiener5_grad_ta_fast<true, true>(y, a, v, w, s, log_error,
                                              fast_small_t);
    case Fn7::W5GradA:
      return wiener5_grad_ta_fast<false, true>(y, a, v, w, s, log_error,
                                               fast_small_t);
    case Fn7::W5GradW: {
      const Wiener5Base b = wiener5_make_base(y, a, v, w, s);
      return wiener5_grad_w_fast_base(b, v, s, log_error) *
             wiener5_density_fast_pre<true>(b, log_error, fast_small_t);
    }
    case Fn7::W5GradV: {
      const Wiener5Base b = wiener5_make_base(y, a, v, w, s);
      return smi::wiener5_grad_v<false>(y, a, v, w, s, log_error) *
             wiener5_density_fast_pre<true>(b, log_error, fast_small_t);
    }
    case Fn7::W5GradSv: {
      const Wiener5Base b = wiener5_make_base(y, a, v, w, s);
      return smi::wiener5_grad_sv<false>(y, a, v, w, s, log_error) *
             wiener5_density_fast_pre<true>(b, log_error, fast_small_t);
    }
    case Fn7::W4CdfGradA:
      return smi::wiener4_cdf_grad_a(y, a, v, w, s, log_error);
    case Fn7::W4CdfGradW:
      return smi::wiener4_cdf_grad_w(y, a, v, w, s, log_error);
    case Fn7::W4CdfGradV:
      return smi::wiener4_cdf_grad_v(y, a, v, w, s, log_error);
    case Fn7::W4CcdfGradA:
      return smi::wiener4_ccdf_grad_a(y, a, v, w, s, log_error);
    case Fn7::W4CcdfGradW:
      return smi::wiener4_ccdf_grad_w(y, a, v, w, s, log_error);
    case Fn7::W4CcdfGradV:
      return smi::wiener4_ccdf_grad_v(y, a, v, w, s, log_error);
    default:
      return std::numeric_limits<double>::quiet_NaN();
  }
}
// fn(y, a, v, w, log_error): the four-parameter distribution and ccdf.
inline double call5(Fn7 fn, double y, double a, double v, double w,
                    double log_error) {
  namespace smi = stan::math::internal;
  if (fn == Fn7::W4Ccdf) return smi::wiener4_ccdf(y, a, v, w, log_error);
  return smi::wiener4_distribution<GradientCalc::ON>(y, a, v, w, log_error);
}

// The integrand of wiener7_integrate (wiener_full_lpdf.hpp), multiplied by a
// weight at the point x of the unit box (see SwWeight below).
enum class Weight7 { None, Sw, St0 };
struct LpdfSpec {
  Fn7 fn;
  bool grad_sw;  // GradSW: wiener7_grad_sw, which takes sw as well
  Weight7 weight;
  bool fast_small_t = false;
};
inline double lpdf_integrand(const void* spec, const double* x,
                             const double* p) {
  const LpdfSpec& s = *static_cast<const LpdfSpec*>(spec);
  const double y = p[0], a = p[1], v = p[2], w = p[3], t0 = p[4], sv = p[5],
               sw = p[6], st0 = p[7], log_error = p[8];
  const double sw_val = s.grad_sw ? 0 : sw;
  const double new_t0 = t0 + st0 * x[(sw_val != 0) ? 1 : 0];
  if (y - new_t0 <= 0) return 0.0;
  const double new_w = w + sw_val * (x[0] - 0.5);
  const double value =
      s.grad_sw
          ? stan::math::internal::wiener7_grad_sw(y - new_t0, a, v, new_w, sv,
                                                  sw, log_error)
          : call6(s.fn, y - new_t0, a, v, new_w, sv, log_error, s.fast_small_t);
  switch (s.weight) {
    case Weight7::Sw:
      return (x[0] - 0.5) * value;
    case Weight7::St0:
      return -x[sw_val != 0 ? 1 : 0] * value;
    default:
      return value;
  }
}

// The integrand of wiener7_integrate_cdf (wiener_full_lcdf_unnorm.hpp), its
// template flags as fields.
struct CdfSpec {
  Fn7 fn;
  bool distribution = false;  // Distribution: the cdf itself
  bool grad_sv = false;       // GradSV
  bool grad_sw = false;       // GradSW
  bool grad_t = false;        // GradT
  bool cond_cdf = true;       // Conditionally_cdf: fn takes the cdf
};
inline double cdf_integrand(const void* spec, const double* x,
                            const double* p) {
  using stan::math::LOG_SQRT_PI;
  using stan::math::LOG_TWO;
  const CdfSpec& s = *static_cast<const CdfSpec*>(spec);
  const double y = p[0], a = p[1], v = p[2], w = p[3], t0 = p[4], sv = p[5],
               sw = p[6], st0 = p[7], lerr = p[8];
  const double temp = (sv == 0) ? 0 : stan::math::square(x[0]);
  const double factor = (sv == 0) ? 0 : x[0] / (1 - temp);
  const double new_v = (sv == 0) ? v : v + sv * factor;
  const double new_w = (sw == 0) ? w : w + sw * (x[sv == 0 ? 0 : 1] - 0.5);
  const int idx = (sv == 0 && sw == 0) ? 0 : (sv != 0 && sw != 0) ? 2 : 1;
  const double new_t0 = (st0 == 0) ? t0 : t0 + st0 * x[idx];
  if (y - new_t0 <= 0) return 0.0;
  // Stan Math evaluates the distribution unless GradT is set; it is read
  // only for the cdf itself and by the partials that take the cdf.
  const double dist =
      !s.grad_t && (s.distribution || s.cond_cdf)
          ? stan::math::internal::wiener4_distribution<GradientCalc::ON>(
                y - new_t0, a, new_v, new_w, lerr)
          : 0.0;
  const double temp2 = (sv == 0)
                           ? 0
                           : -0.5 * stan::math::square(factor) - LOG_SQRT_PI -
                                 0.5 * LOG_TWO + stan::math::log1p(temp) -
                                 2.0 * stan::math::log1m(temp);
  const double factor_sv = s.grad_sv ? factor : 1;
  const double factor_sw =
      s.grad_sw ? ((sv == 0) ? (x[0] - 0.5) : (x[1] - 0.5)) : 1;
  double integrand;
  if (s.distribution) {
    integrand = dist;
  } else if (s.grad_t) {
    integrand = s.cond_cdf ? call6(s.fn, y - new_t0, a, v, new_w, sv, lerr)
                           : call5(s.fn, y - new_t0, a, v, new_w, lerr);
  } else {
    integrand =
        factor_sv * factor_sw *
        (s.cond_cdf ? call6(s.fn, y - new_t0, a, new_v, new_w, dist, lerr)
                    : call5(s.fn, y - new_t0, a, new_v, new_w, lerr));
  }
  return integrand * stan::math::exp(temp2);
}

// Calls cubature(site, integrand, pars, dim, a, b, max_eval, abs, rel), as
// the lambda that Stan Math hands to estimate_with_err_check does. One type
// for every integral.
template <typename Cubature>
struct CubatureCall {
  const Cubature* cubature;
  int site;
  Integrand7 integrand;
  double operator()(const Pars7& pars, int dim, const Eigen::VectorXd& a,
                    const Eigen::VectorXd& b, int max_eval, double abs_err,
                    double rel_err) const {
    return (*cubature)(site, integrand, pars, dim, a, b, max_eval, abs_err,
                       rel_err);
  }
};

// estimate_with_err_check<0, 8, GradW7, ON> around one integral: it
// integrates again with a tighter log error (the last parameter) when the
// result is smaller than the requested error.
template <typename Cubature>
double integrate7(const Cubature& cubature, int site, Integrand7 integrand,
                  bool grad_w7, double hcubature_err, const Pars7& pars,
                  int dim, const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                  int max_eval, double abs_err, double rel_err) {
  namespace smi = stan::math::internal;
  const CubatureCall<Cubature> call{&cubature, site, integrand};
  if (grad_w7)
    return smi::estimate_with_err_check<0, 8, GradientCalc::ON,
                                        GradientCalc::ON>(
        call, hcubature_err, pars, dim, a, b, max_eval, abs_err, rel_err);
  return smi::estimate_with_err_check<0, 8, GradientCalc::OFF,
                                      GradientCalc::ON>(
      call, hcubature_err, pars, dim, a, b, max_eval, abs_err, rel_err);
}

// wiener7_integrate from wiener_full_lpdf.hpp, on `cubature`, with the
// integrand multiplied by a weight at the point x of the unit box.
template <typename Cubature>
double wiener7_integrate(const Cubature& cubature, int site,
                         const LpdfSpec& spec, bool grad_w7,
                         double hcubature_err, const Pars7& pars, int dim,
                         const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                         int max_eval, double abs_err, double rel_err) {
  return integrate7(cubature, site, Integrand7{lpdf_integrand, &spec}, grad_w7,
                    hcubature_err, pars, dim, a, b, max_eval, abs_err, rel_err);
}

// Weights for the partials of sw and st0 in the coordinates of the unit box
// (x[0] for w when sw != 0, the last x for t0): Weight7::Sw and
// Weight7::St0. The density is
//   p = integral of p5(y - t0 - st0 x_t, w + sw (x_w - 1/2)) over the box,
// so
//   dp/dsw  = integral of (x_w - 1/2) dp5/dw,
//   dp/dst0 = integral of -x_t dp5/dy.
// (Where y < t0 + st0 the box is clipped at p5 = 0, so the moving edge adds
// nothing.)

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
  const Pars7 params{y_value,  a_value,   v_value,
                     w_value,  t0_value,  sv_value,
                     sw_value, st0_value, log_error_absolute - LOG_TWO};
  constexpr bool kFastSmallT = std::is_same_v<Cubature, FixedCubature>;
  const auto integrate = [&](int site, Fn7 fn, bool grad_w7 = false,
                             Weight7 weight = Weight7::None) {
    const LpdfSpec spec{fn, false, weight, kFastSmallT};
    return wiener7_integrate(
        cubature, site, spec, grad_w7, hcubature_err, params, dim, xmin, xmax,
        maximal_evaluations_hcubature, absolute_error_hcubature,
        relative_error_hcubature / 2);
  };
  const double density = integrate(kDensity, Fn7::W5Density);
  const double log_density = std::log(density);
  if (!grad) return log_density;
  for (int k = 0; k < 8; ++k) grad[k] = 0.0;
  hcubature_err = log_error_absolute - log_error_derivative +
                  std::log(std::fabs(density)) + LOG_TWO + 1;
  const auto is_active = [&](int k) { return (active >> k) & 1u; };
  if (is_active(kY) || is_active(kT0)) {
    const double deriv_t_7 = integrate(kY, Fn7::W5GradT) / density;
    if (is_active(kY)) grad[kY] = deriv_t_7;
    if (is_active(kT0)) grad[kT0] = -deriv_t_7;
  }
  if (is_active(kA)) grad[kA] = integrate(kA, Fn7::W5GradA) / density;
  if (is_active(kW)) grad[kW] = integrate(kW, Fn7::W5GradW, true) / density;
  if (is_active(kV)) grad[kV] = integrate(kV, Fn7::W5GradV) / density;
  if (is_active(kSv)) grad[kSv] = integrate(kSv, Fn7::W5GradSv) / density;
  if (is_active(kSw) && sw_value != 0 && sw_value < kSmallSw) {
    grad[kSw] = integrate(kSw, Fn7::W5GradW, true, Weight7::Sw) / density;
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
      const LpdfSpec spec{Fn7::W7GradSw, true, Weight7::None};
      derivative = wiener7_integrate(
          cubature, kSw, spec, false, hcubature_err, params, 1, tmin, tmax,
          maximal_evaluations_hcubature, absolute_error_hcubature,
          relative_error_hcubature / 2);
    }
    grad[kSw] = derivative / density - 1.0 / sw_value;
  }
  if (is_active(kSt0) && st0_value != 0) {
    if (y_value - (t0_value + st0_value) <= 0) {
      grad[kSt0] = -1 / st0_value;
    } else if (st0_value < kSmallSt0) {
      grad[kSt0] = integrate(kSt0, Fn7::W5GradT, false, Weight7::St0) / density;
    } else {
      const double t0_st0 = t0_value + st0_value;
      double f;
      if (sw_value == 0) {
        f = smi::estimate_with_err_check<5, 0, GradientCalc::OFF,
                                         GradientCalc::ON>(
            [](auto&&... args) { return wiener5_density_fast<true>(args...); },
            log_error_derivative + std::log(st0_value), y_value - t0_st0,
            a_value, v_value, w_value, sv_value, log_error_absolute - LOG_TWO);
      } else {
        const double new_error = log_error_absolute - LOG_TWO;
        const Pars7 params_st{y_value,  a_value,  v_value, w_value,  t0_st0,
                              sv_value, sw_value, 0.0,     new_error};
        const LpdfSpec spec{Fn7::W5Density, false, Weight7::None, kFastSmallT};
        f = wiener7_integrate(
            cubature, kSt0, spec, false, hcubature_err, params_st, 1, xmin,
            xmax, maximal_evaluations_hcubature, absolute_error_hcubature,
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

// The argument checks of wiener5_lpdf.hpp (y, a, t0, w, v, sv) and, without
// sv, of wiener4_lcdf_unnorm.hpp and wiener4_lccdf_unnorm.hpp, as one
// predicate. False when Stan Math would throw.
inline bool wiener5_arguments_valid(const double* arg, bool has_sv) {
  const double y = arg[kY], a = arg[kA], t0 = arg[kT0], w = arg[kW],
               v = arg[kV];
  const auto finite = [](double x) { return std::isfinite(x); };
  const bool sv_ok = !has_sv || (arg[kSv] >= 0 && finite(arg[kSv]));
  return y > 0 && finite(y) && a > 0 && finite(a) && finite(v) && w < 1 &&
         w > 0 && t0 >= 0 && finite(t0) && sv_ok && y > t0;
}

// ---- the other packed functions, one observation at a time ---------------
//
// The loop bodies of Stan Math's wiener_lpdf(y | a, t0, w, v, sv)
// (wiener5_lpdf.hpp), of the four-parameter lcdf and lccdf
// (wiener4_lcdf_unnorm.hpp, wiener4_lccdf_unnorm.hpp) and of the
// seven-parameter lcdf and lccdf (wiener_full_lcdf_unnorm.hpp,
// wiener_full_lccdf_unnorm.hpp), in double. Stan Math computes these
// partials in double too; on the tape it only stores them. Each function
// returns the log value and, when `grad` is set, writes the partial of every
// argument whose bit is set in `active` (argument order y, a, t0, w, v[, sv,
// sw, st0]) and zero for the others. The arithmetic and the order of
// operations are Stan Math's, so value and partials are its bits. The
// caller has checked the arguments.

inline double wiener5_lpdf_lane(const double* arg, double precision,
                                unsigned active, double* grad) {
  namespace smi = stan::math::internal;
  using stan::math::LOG_TWO;
  const double y_value = arg[kY], a_value = arg[kA], t0_value = arg[kT0],
               w_value = arg[kW], v_value = arg[kV], sv_value = arg[kSv];
  const double log_error_density = std::log(1e-6);
  const double log_error_derivative = std::log(precision);
  const double log_error_absolute = std::log(1e-12);
  const double LOG_FOUR = std::log(4.0);
  const double l_density =
      smi::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::OFF>(
          [](auto&&... args) { return wiener5_density_fast<false>(args...); },
          log_error_density - LOG_TWO, y_value - t0_value, a_value, v_value,
          w_value, sv_value, log_error_absolute);
  if (!grad) return l_density;
  for (int k = 0; k < 6; ++k) grad[k] = 0.0;
  const auto is_active = [&](int k) { return (active >> k) & 1u; };
  const double new_est_err = l_density + log_error_derivative - LOG_FOUR;
  const auto partial = [&](auto f) {
    return smi::estimate_with_err_check<5, 0, GradientCalc::OFF,
                                        GradientCalc::ON>(
        f, new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
        log_error_absolute);
  };
  if (is_active(kY) || is_active(kT0)) {
    const double deriv_y = partial([](auto&&... args) {
      return wiener5_grad_ta_fast<true, false>(args...);
    });
    if (is_active(kY)) grad[kY] = deriv_y;
    if (is_active(kT0)) grad[kT0] = -deriv_y;
  }
  if (is_active(kA))
    grad[kA] = partial([](auto&&... args) {
      return wiener5_grad_ta_fast<false, false>(args...);
    });
  if (is_active(kW))
    grad[kW] = partial(
        [](double y, double a, double v, double w, double sv, double log_err) {
          return wiener5_grad_w_fast_base(wiener5_make_base(y, a, v, w, sv), v,
                                          sv, log_err);
        });
  if (is_active(kV))
    grad[kV] = smi::wiener5_grad_v<GradientCalc::OFF>(
        y_value - t0_value, a_value, v_value, w_value, sv_value,
        log_error_absolute);
  if (is_active(kSv))
    grad[kSv] = smi::wiener5_grad_sv<GradientCalc::OFF>(
        y_value - t0_value, a_value, v_value, w_value, sv_value,
        log_error_absolute);
  return l_density;
}

// The four-parameter lcdf (Ccdf false) or lccdf (Ccdf true).
template <bool Ccdf>
double wiener4_cdf_lane(const double* arg, double precision, unsigned active,
                        double* grad) {
  namespace smi = stan::math::internal;
  using stan::math::LOG_TWO;
  const double y_value = arg[kY], a_value = arg[kA], t0_value = arg[kT0],
               w_value = arg[kW], v_value = arg[kV];
  const double log_error_cdf = std::log(1e-6);
  const double log_error_derivative = std::log(precision);
  const double log_error_absolute = std::log(1e-12);
  const double LOG_FOUR = std::log(4.0);
  const auto is_active = [&](int k) { return (active >> k) & 1u; };
  if constexpr (!Ccdf) {
    const double log_cdf = smi::estimate_with_err_check<4, 0, GradientCalc::OFF,
                                                        GradientCalc::OFF>(
        [](auto&&... args) {
          return smi::wiener4_distribution<GradientCalc::OFF>(args...);
        },
        log_error_cdf - LOG_TWO, y_value - t0_value, a_value, v_value, w_value,
        log_error_absolute);
    if (!grad) return log_cdf;
    for (int k = 0; k < 5; ++k) grad[k] = 0.0;
    const double cdf = std::exp(log_cdf);
    const double new_est_err = log_cdf + log_error_derivative - LOG_FOUR;
    if (is_active(kY) || is_active(kT0)) {
      const double deriv_y = smi::estimate_with_err_check<
          5, 0, GradientCalc::OFF, GradientCalc::ON>(
          [](auto&&... args) { return wiener5_density_fast<true>(args...); },
          new_est_err, y_value - t0_value, a_value, v_value, w_value, 0,
          log_error_absolute);
      if (is_active(kY)) grad[kY] = deriv_y / cdf;
      if (is_active(kT0)) grad[kT0] = -deriv_y / cdf;
    }
    const auto partial = [&](auto f) {
      return smi::estimate_with_err_check<5, 0, GradientCalc::OFF,
                                          GradientCalc::ON>(
          f, new_est_err, y_value - t0_value, a_value, v_value, w_value, cdf,
          log_error_absolute);
    };
    if (is_active(kA))
      grad[kA] = partial([](auto&&... args) {
                   return smi::wiener4_cdf_grad_a(args...);
                 }) /
                 cdf;
    if (is_active(kW))
      grad[kW] = partial([](auto&&... args) {
                   return smi::wiener4_cdf_grad_w(args...);
                 }) /
                 cdf;
    if (is_active(kV))
      grad[kV] = smi::wiener4_cdf_grad_v(y_value - t0_value, a_value, v_value,
                                         w_value, cdf, log_error_absolute) /
                 cdf;
    return log_cdf;
  } else {
    const double cdf = smi::estimate_with_err_check<4, 0, GradientCalc::OFF,
                                                    GradientCalc::OFF>(
        [](auto&&... args) {
          return smi::wiener4_distribution<GradientCalc::ON>(args...);
        },
        log_error_cdf - LOG_TWO, y_value - t0_value, a_value, v_value, w_value,
        log_error_absolute);
    const double prob_hit_upper =
        std::exp(smi::log_wiener_prob_hit_upper(a_value, v_value, w_value));
    const double ccdf = prob_hit_upper - cdf;
    const double log_ccdf = std::log(ccdf);
    if (!grad) return log_ccdf;
    for (int k = 0; k < 5; ++k) grad[k] = 0.0;
    const double new_est_err = log_ccdf + log_error_derivative - LOG_FOUR;
    if (is_active(kY) || is_active(kT0)) {
      const double deriv_y = smi::estimate_with_err_check<5, 0>(
          [](auto&&... args) { return wiener5_density_fast<true>(args...); },
          new_est_err, y_value - t0_value, a_value, v_value, w_value, 0.0,
          log_error_absolute);
      if (is_active(kY)) grad[kY] = -deriv_y / ccdf;
      if (is_active(kT0)) grad[kT0] = deriv_y / ccdf;
    }
    const auto partial = [&](auto f) {
      return smi::estimate_with_err_check<5, 0>(
          f, new_est_err, y_value - t0_value, a_value, v_value, w_value, cdf,
          log_error_absolute);
    };
    if (is_active(kA))
      grad[kA] = partial([](auto&&... args) {
                   return smi::wiener4_ccdf_grad_a(args...);
                 }) /
                 ccdf;
    if (is_active(kW))
      grad[kW] = partial([](auto&&... args) {
                   return smi::wiener4_ccdf_grad_w(args...);
                 }) /
                 ccdf;
    if (is_active(kV))
      grad[kV] = smi::wiener4_ccdf_grad_v(y_value - t0_value, a_value, v_value,
                                          w_value, cdf, log_error_absolute) /
                 ccdf;
    return log_ccdf;
  }
}

// Stan Math's hcubature, for the seven-parameter cdf integrals: they keep
// Stan Math's results.
struct StanCubature {
  double operator()(int, const Integrand7& integrand, const Pars7& pars,
                    int dim, const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                    int max_eval, double abs_err, double rel_err) const {
    return stan::math::hcubature(integrand, pars, dim, a, b, max_eval, abs_err,
                                 rel_err);
  }
};

// The seven-parameter lcdf (Ccdf false) or lccdf (Ccdf true) of one
// observation with sv, sw or st0 nonzero (the caller sends the others to
// wiener4_cdf_lane, as Stan Math does).
template <bool Ccdf, typename Cubature = StanCubature>
double wiener7_cdf_lane(const double* arg, double precision, unsigned active,
                        double* grad, const Cubature& cubature = {}) {
  namespace smi = stan::math::internal;
  using stan::math::LOG_TWO;
  const double y_value = arg[kY], a_value = arg[kA], t0_value = arg[kT0],
               w_value = arg[kW], v_value = arg[kV], sv_value = arg[kSv],
               sw_value = arg[kSw], st0_value = arg[kSt0];
  const double log_error_cdf = std::log(1e-6);
  const double error_bound = precision;
  const double lerror_bound = std::log(error_bound);
  const double absolute_error_hcubature = 0.0;
  const double relative_error_hcubature = .9 * error_bound;
  const double log_error_absolute = std::log(1e-12);
  const int maximal_evaluations_hcubature = 6000;
  const int dim = (sv_value != 0) + (sw_value != 0) + (st0_value != 0);
  Eigen::VectorXd xmin = Eigen::VectorXd::Zero(dim);
  Eigen::VectorXd xmax = Eigen::VectorXd::Ones(dim);
  if (sv_value != 0) {
    xmin[0] = -1;
    xmax[0] = 1;
  }
  if (st0_value != 0)
    xmax[dim - 1] = std::fmin(1.0, (y_value - t0_value) / st0_value);
  double hcubature_err = log_error_absolute - log_error_cdf + LOG_TWO + 1;
  const Pars7 params{y_value,  a_value,   v_value,
                     w_value,  t0_value,  sv_value,
                     sw_value, st0_value, log_error_absolute - LOG_TWO};
  const auto integrate = [&](int site, const CdfSpec& spec,
                             bool grad_w7 = false) {
    return integrate7(cubature, site, Integrand7{cdf_integrand, &spec}, grad_w7,
                      hcubature_err, params, dim, xmin, xmax,
                      maximal_evaluations_hcubature, absolute_error_hcubature,
                      relative_error_hcubature / 2);
  };
  // The cdf (Distribution) or the ccdf (wiener4_ccdf, Conditionally_cdf
  // off).
  CdfSpec value_spec{Fn7::W4Dist};
  if (Ccdf) {
    value_spec.fn = Fn7::W4Ccdf;
    value_spec.cond_cdf = false;
  } else {
    value_spec.distribution = true;
    value_spec.cond_cdf = false;
  }
  const double cdf = integrate(kDensity, value_spec);
  const double log_value = std::log(cdf);
  if (!grad) return log_value;
  for (int k = 0; k < 8; ++k) grad[k] = 0.0;
  hcubature_err = log_error_absolute - lerror_bound + std::log(std::fabs(cdf)) +
                  LOG_TWO + 1;
  const auto is_active = [&](int k) { return (active >> k) & 1u; };
  if (is_active(kY) || is_active(kT0)) {
    CdfSpec spec{Fn7::W5Density};
    spec.grad_t = true;
    const double integral = integrate(kY, spec);
    const double deriv_t_7 = Ccdf ? -integral / cdf : integral / cdf;
    if (is_active(kY)) grad[kY] = deriv_t_7;
    if (is_active(kT0)) grad[kT0] = -deriv_t_7;
  }
  const Fn7 grad_a = Ccdf ? Fn7::W4CcdfGradA : Fn7::W4CdfGradA;
  const Fn7 grad_w = Ccdf ? Fn7::W4CcdfGradW : Fn7::W4CdfGradW;
  const Fn7 grad_v = Ccdf ? Fn7::W4CcdfGradV : Fn7::W4CdfGradV;
  if (is_active(kA)) grad[kA] = integrate(kA, CdfSpec{grad_a}) / cdf;
  if (is_active(kW)) grad[kW] = integrate(kW, CdfSpec{grad_w}, true) / cdf;
  if (is_active(kV)) grad[kV] = integrate(kV, CdfSpec{grad_v}) / cdf;
  if (is_active(kSv) && sv_value != 0) {
    CdfSpec spec{grad_v};
    spec.grad_sv = true;
    grad[kSv] = integrate(kSv, spec) / cdf;
  }
  if (is_active(kSw) && sw_value != 0) {
    double deriv;
    if (st0_value == 0 && sv_value == 0) {
      const auto sw_partial = [&](auto f) {
        return smi::estimate_with_err_check<5, 0, GradientCalc::OFF,
                                            GradientCalc::ON>(
            f, hcubature_err, y_value - t0_value, a_value, v_value, w_value,
            sw_value, log_error_absolute - LOG_TWO);
      };
      if constexpr (Ccdf)
        deriv = sw_partial(
            [](auto&&... args) { return smi::wiener7_ccdf_grad_sw(args...); });
      else
        deriv = sw_partial(
            [](auto&&... args) { return smi::wiener7_cdf_grad_sw(args...); });
      deriv = deriv / cdf - 1 / sw_value;
    } else {
      CdfSpec spec{grad_w};
      spec.grad_sw = true;
      deriv = integrate(kSw, spec) / cdf;
    }
    grad[kSw] = deriv;
  }
  if (is_active(kSt0) && st0_value != 0) {
    if (y_value - (t0_value + st0_value) <= 0) {
      grad[kSt0] = -1 / st0_value;
    } else {
      const double t0_st0 = t0_value + st0_value;
      double deriv;
      if (sw_value == 0 && sv_value == 0) {
        if constexpr (Ccdf)
          deriv = smi::estimate_with_err_check<4, 0>(
              [](auto&&... args) { return smi::wiener4_ccdf(args...); },
              lerror_bound + std::log(st0_value), y_value - t0_st0, a_value,
              v_value, w_value, log_error_absolute - LOG_TWO);
        else
          deriv = smi::estimate_with_err_check<4, 0, GradientCalc::OFF,
                                               GradientCalc::ON>(
              [](auto&&... args) {
                return smi::wiener4_distribution<GradientCalc::ON>(args...);
              },
              lerror_bound + std::log(st0_value), y_value - t0_st0, a_value,
              v_value, w_value, log_error_absolute - LOG_TWO);
      } else {
        const int dim_st = (sv_value != 0) + (sw_value != 0);
        const double new_error = log_error_absolute - LOG_TWO;
        const Pars7 params_st{y_value,  a_value,  v_value, w_value,  t0_st0,
                              sv_value, sw_value, 0.0,     new_error};
        CdfSpec spec{Ccdf ? Fn7::W4Ccdf : Fn7::W4Dist};
        spec.cond_cdf = false;
        deriv =
            integrate7(cubature, kSt0, Integrand7{cdf_integrand, &spec}, false,
                       hcubature_err, params_st, dim_st, xmin, xmax,
                       maximal_evaluations_hcubature, absolute_error_hcubature,
                       relative_error_hcubature / 2);
      }
      grad[kSt0] = deriv / st0_value / cdf - 1 / st0_value;
    }
  }
  return log_value;
}

}  // namespace
}  // namespace wiener
}  // namespace stanli

#endif
