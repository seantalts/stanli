// Two-argument scalar math, from STANLI_SCALAR_BINARY_LIST (optable.hpp).
// The forward is the prim double call. The backward is Stan Math's own
// reverse rule for each function, transcribed onto doubles: each rule below
// repeats the arithmetic of the matching var overload's chain() (or
// callback), so the gradient agrees with CmdStan's to the last bit.
//
// The kernels also keep the shape of the var tape that they replace:
//  - each lane's output seed starts from a fresh adjoint, so the rule sees
//    0.0 + seed (a -0.0 seed becomes +0.0);
//  - each operand collects its partials in its own accumulator, which
//    starts at +0.0, and adds it to the input adjoint slot once at the end,
//    all of a's before any of b's (the two slots can be the same);
//  - lanes run in descending order, the order in which the reverse sweep
//    fired the per-element varis of stan-math's apply_scalar_binary, so a
//    broadcast operand sums its lanes in the same order as CmdStan does;
//  - a rule that assigns NaN to an adjoint (fdim, fmod, gamma_p, ...)
//    assigns it to the accumulator, not adds it;
//  - each lane first computes its value, as the var constructor did, so a
//    domain error surfaces before any adjoint changes.
//
// A data argument binds as double, not as a promoted var: stan-math's
// mixed overloads are what CmdStan's generated code calls when one side is
// data, and several of them use different arithmetic. Whether a side is
// data comes from the adjoint slot: no in_adj means nothing upstream ever
// propagates to it. Each rule therefore takes the activity of both sides as
// template arguments and follows the vv, vd or dv overload.
#include <stanli/adjoint_rules.hpp>
#include <stanli/block_math_special.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/atan2.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/boost_policy.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/fmax.hpp>
#include <stan/math/prim/fun/fmin.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/hypot.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_inv_logit_diff.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <boost/math/special_functions/bessel.hpp>
#include <boost/math/special_functions/factorials.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/math/special_functions/hypergeometric_1F0.hpp>
#include <boost/math/tools/rational.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace stanli {
namespace {

template <typename F>
void binary_fwd(KernelCtx& ctx, F&& f) {
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = f(ctx.in[0].data[s0 ? 0 : i], ctx.in[1].data[s1 ? 0 : i]);
}

// Scratch for one backward call: the lane values, then one accumulator per
// element of each operand. A scalar call stays on the stack.
class LaneScratch {
 public:
  explicit LaneScratch(size_t n) {
    if (n > kInline) {
      heap_.assign(n, 0.0);
      p_ = heap_.data();
    } else {
      for (size_t i = 0; i < n; ++i) inline_[i] = 0.0;
      p_ = inline_;
    }
  }
  double* data() { return p_; }

 private:
  static constexpr size_t kInline = 3;
  double inline_[kInline];
  std::vector<double> heap_;
  double* p_;
};

// ---------------------------------------------------------------------------
// Rules for STANLI_SCALAR_BINARY_LIST. value() is what the var overload's
// constructor computes (and may throw); chain<A0, A1>() is its reverse
// rule with g the lane's output adjoint and la, lb the accumulators.

struct Atan2Rule {
  static double value(double a, double b) { return std::atan2(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    const double a_sq_plus_b_sq = (a * a) + (b * b);
    if constexpr (A0) la += g * b / a_sq_plus_b_sq;
    if constexpr (A1) lb += -g * a / a_sq_plus_b_sq;
  }
};

struct BetaRule {
  static double value(double a, double b) { return stan::math::beta(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double val, double g, double& la,
                    double& lb) {
    using stan::math::digamma;
    if constexpr (A0 && A1) {
      const double digamma_ab = digamma(a + b);
      const double digamma_a = digamma(a) - digamma_ab;
      const double digamma_b = digamma(b) - digamma_ab;
      const double adj_val = g * val;
      la += adj_val * digamma_a;
      lb += adj_val * digamma_b;
    } else if constexpr (A0) {
      const double digamma_ab = digamma(a) - digamma(a + b);
      la += g * digamma_ab * val;
    } else {
      const double digamma_ab = (digamma(b) - digamma(a + b)) * val;
      lb += g * digamma_ab;
    }
  }
};

struct FdimRule {
  static double value(double a, double b) { return a <= b ? 0.0 : a - b; }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    // At or below the threshold the var overload returns a constant.
    if (a <= b) return;
    if (stan::math::is_any_nan(a, b)) {
      if constexpr (A0) la = stan::math::NOT_A_NUMBER;
      if constexpr (A1) lb = stan::math::NOT_A_NUMBER;
      return;
    }
    if constexpr (A0) la += g;
    if constexpr (A1) lb -= g;
  }
};

struct FmodRule {
  static double value(double a, double b) { return std::fmod(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    if (stan::math::is_any_nan(a, b)) {
      if constexpr (A0) la = stan::math::NOT_A_NUMBER;
      if constexpr (A1) lb = stan::math::NOT_A_NUMBER;
      return;
    }
    if constexpr (A0 && A1) {
      la += g;
      lb -= g * std::trunc(a / b);
    } else if constexpr (A0) {
      la += g;
    } else {
      // The dv overload truncates the quotient to an int.
      int d = static_cast<int>(std::trunc(a / b));
      lb -= g * d;
    }
  }
};

struct GammaPRule {
  static double value(double a, double b) { return stan::math::gamma_p(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    if (stan::math::is_inf(a) || stan::math::is_inf(b)) {
      if constexpr (A0) la = stan::math::NOT_A_NUMBER;
      if constexpr (A1) lb = stan::math::NOT_A_NUMBER;
      return;
    }
    // Stan Math gives no gradient at all this far into the tail.
    if (std::fabs(b / a) > 10) return;
    if constexpr (A0) la += g * stan::math::grad_reg_lower_inc_gamma(a, b);
    if constexpr (A1)
      lb += g * std::exp(-b + (a - 1.0) * std::log(b) - stan::math::lgamma(a));
  }
};

struct GammaQRule {
  static double value(double a, double b) { return stan::math::gamma_q(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    if constexpr (A0)
      la += g * stan::math::grad_reg_inc_gamma(a, b, stan::math::tgamma(a),
                                               stan::math::digamma(a));
    if constexpr (A1) lb -= g * boost::math::gamma_p_derivative(a, b);
  }
};

struct HypotRule {
  static double value(double a, double b) { return stan::math::hypot(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double val, double g, double& la,
                    double& lb) {
    if constexpr (A0) la += g * a / val;
    if constexpr (A1) {
      // The dv overload computes its value as hypot(b, a).
      const double v = A0 ? val : stan::math::hypot(b, a);
      lb += g * b / v;
    }
  }
};

struct Hypergeometric1F0Rule {
  static double value(double a, double z) {
    stanli::checks::check_less("hypergeometric_1F0", "abs(z)", std::fabs(z),
                               1.0);
    return boost::math::hypergeometric_1F0(a, z,
                                           stan::math::boost_policy_t<>());
  }
  template <bool A0, bool A1>
  static void chain(double a, double z, double rtn, double g, double& la,
                    double& lz) {
    if constexpr (A0) la += g * -rtn * stan::math::log1m(z);
    if constexpr (A1) lz += g * rtn * a * stan::math::inv(1 - z);
  }
};

struct LbetaRule {
  static double value(double a, double b) { return stan::math::lbeta(a, b); }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    using stan::math::digamma;
    if constexpr (A0 && A1) {
      const double digamma_ab = digamma(a + b);
      la += g * (digamma(a) - digamma_ab);
      lb += g * (digamma(b) - digamma_ab);
    } else if constexpr (A0) {
      la += g * (digamma(a) - digamma(a + b));
    } else {
      lb += g * (digamma(b) - digamma(a + b));
    }
  }
};

// binomial_coefficient_log is a prim template whose var instantiation
// builds a partials vari with one reverse callback per operand; the
// callbacks run in reverse, so k's partial lands before n's. Above the
// midpoint it recurses on (n, n - k), and the subtraction is a vari of its
// own that runs after the inner call's callbacks.
struct LchooseRule {
  static double value(double n, double k) {
    return stanli::cold_binomial_coefficient_log(n, k);
  }
  // Partials of the non-recursive branch, as the prim template sets them.
  static double partial_n(double n, double k) {
    if (n == -1.0) return k == 0 ? 0.0 : stan::math::NEGATIVE_INFTY;
    return stan::math::digamma(n + 1) - stan::math::digamma(n + 1 - k);
  }
  static double partial_k(double n, double k) {
    if (k == 0 && n == -1.0) return stan::math::NEGATIVE_INFTY;
    if (k == -1) return stan::math::INFTY;
    return stan::math::digamma(n + 1 - k) - stan::math::digamma(k + 1);
  }
  template <bool A0, bool A1>
  static void chain(double n, double k, double, double g, double& ln,
                    double& lk) {
    if (stan::math::is_any_nan(n, k)) return;
    if (n > -1 && k > n / 2.0 + 1e-8) {
      const double m = n - k;
      if constexpr (A0 && !A1) {
        if (k == 0.0) {
          // var - 0.0 returns the var itself, so both edges hit n.
          ln += g * partial_k(n, m);
          ln += g * partial_n(n, m);
          return;
        }
      }
      // The inner call sees n as active when it was, and n - k as active
      // whenever either side was.
      double lm = 0.0;
      lm += g * partial_k(n, m);
      if constexpr (A0) ln += g * partial_n(n, m);
      if constexpr (A0) ln += lm;
      if constexpr (A1) lk -= lm;
      return;
    }
    if constexpr (A1) lk += g * partial_k(n, k);
    if constexpr (A0) ln += g * partial_n(n, k);
  }
};

struct LmultiplyRule {
  static double value(double a, double b) {
    if (a == 0.0 && b == 0.0) return 0.0;
    return a * std::log(b);
  }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    if constexpr (A0) la += g * std::log(b);
    if constexpr (A1) lb += g * a / b;
  }
};

struct LogFallingFactorialRule {
  static double value(double a, double b) {
    if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
    stanli::checks::check_positive("log_falling_factorial", "first argument",
                                   a);
    return stan::math::lgamma(a + 1.0) - stan::math::lgamma(a - b + 1.0);
  }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    using stan::math::digamma;
    if (stan::math::is_any_nan(a, b)) {
      if constexpr (A0) la = stan::math::NOT_A_NUMBER;
      if constexpr (A1) lb = stan::math::NOT_A_NUMBER;
      return;
    }
    if constexpr (A0) la += g * (digamma(a + 1) - digamma(a - b + 1));
    if constexpr (A1) lb += g * digamma(a - b + 1);
  }
};

struct LogInvLogitDiffRule {
  static double value(double a, double b) {
    return stan::math::log_inv_logit_diff(a, b);
  }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    using stan::math::expm1;
    using stan::math::inv;
    using stan::math::inv_logit;
    if constexpr (A0) la -= g * (inv(expm1(b - a)) + inv_logit(a));
    if constexpr (A1) lb -= g * (inv(expm1(a - b)) + inv_logit(b));
  }
};

struct LogRisingFactorialRule {
  static double value(double a, double b) {
    if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
    stanli::checks::check_positive("log_rising_factorial", "first argument", a);
    return stan::math::lgamma(a + b) - stan::math::lgamma(a);
  }
  template <bool A0, bool A1>
  static void chain(double a, double b, double, double g, double& la,
                    double& lb) {
    using stan::math::digamma;
    if constexpr (A0 && A1) {
      la += g * (digamma(a + b) - digamma(a));
      lb += g * digamma(a + b);
    } else if constexpr (A0) {
      la += g * (digamma(a + b) - digamma(a));
    } else {
      lb += g * digamma(b + a);
    }
  }
};

struct OwensTRule {
  static double value(double h, double a) { return stan::math::owens_t(h, a); }
  template <bool A0, bool A1>
  static void chain(double h, double a, double, double g, double& lh,
                    double& la) {
    using stan::math::erf;
    using stan::math::exp;
    using stan::math::INV_SQRT_TWO;
    using stan::math::INV_SQRT_TWO_PI;
    using stan::math::square;
    using stan::math::TWO_PI;
    if constexpr (A0 && A1) {
      const double neg_h_sq_div_2 = -square(h) * 0.5;
      const double one_p_a_sq = 1.0 + square(a);
      lh += g * erf(a * h * INV_SQRT_TWO) * exp(neg_h_sq_div_2) *
            INV_SQRT_TWO_PI * -0.5;
      la += g * exp(neg_h_sq_div_2 * one_p_a_sq) / (one_p_a_sq * TWO_PI);
    } else if constexpr (A0) {
      lh += g * erf(a * h * INV_SQRT_TWO) * exp(-square(h) * 0.5) *
            INV_SQRT_TWO_PI * -0.5;
    } else {
      const double one_p_a_sq = 1.0 + square(a);
      la += g * exp(-0.5 * square(h) * one_p_a_sq) / (one_p_a_sq * TWO_PI);
    }
  }
};

// log_modified_bessel_first_kind has no var overload: Stan Math runs the
// prim template on vars. This rule runs the same algorithm forward with a
// tangent for each argument. Every value is computed with the double
// arithmetic of the prim template, so it takes the same branches and the
// same number of series terms; the derivative is that of the same
// approximation, but rounds differently from the var reverse sweep.
struct BesselDual {
  double v, dv, dz;  // value, d/d(order), d/d(argument)
};
inline BesselDual bd_const(double x) { return {x, 0.0, 0.0}; }
#define STANLI_BD_OP(op, rv, rdv, rdz)                        \
  inline BesselDual operator op(BesselDual a, BesselDual b) { \
    return {rv, rdv, rdz};                                    \
  }
STANLI_BD_OP(+, a.v + b.v, a.dv + b.dv, a.dz + b.dz)
STANLI_BD_OP(-, a.v - b.v, a.dv - b.dv, a.dz - b.dz)
STANLI_BD_OP(*, a.v* b.v, a.dv* b.v + a.v * b.dv, a.dz* b.v + a.v * b.dz)
#undef STANLI_BD_OP
inline BesselDual operator/(BesselDual a, BesselDual b) {
  const double q = a.v / b.v;
  return {q, (a.dv - q * b.dv) / b.v, (a.dz - q * b.dz) / b.v};
}
#define STANLI_BD_SCAL(op, lv, ldv, ldz, rv, rdv, rdz)    \
  inline BesselDual operator op(double c, BesselDual a) { \
    return {lv, ldv, ldz};                                \
  }                                                       \
  inline BesselDual operator op(BesselDual a, double c) { \
    return {rv, rdv, rdz};                                \
  }
STANLI_BD_SCAL(*, c* a.v, c* a.dv, c* a.dz, a.v* c, a.dv* c, a.dz* c)
STANLI_BD_SCAL(+, c + a.v, a.dv, a.dz, a.v + c, a.dv, a.dz)
STANLI_BD_SCAL(-, c - a.v, -a.dv, -a.dz, a.v - c, a.dv, a.dz)
#undef STANLI_BD_SCAL
// Chain rule for a function whose derivative at a.v is d.
inline BesselDual bd_apply(BesselDual a, double value, double d) {
  return {value, a.dv * d, a.dz * d};
}
inline BesselDual bd_log(BesselDual a) {
  return {std::log(a.v), a.dv / a.v, a.dz / a.v};
}
inline BesselDual bd_log1p(BesselDual a) {
  const double denom = 1.0 + a.v;
  return {stan::math::log1p(a.v), a.dv / denom, a.dz / denom};
}
inline BesselDual bd_log1p_exp(BesselDual a) {
  return bd_apply(a, stan::math::log1p_exp(a.v), stan::math::inv_logit(a.v));
}
inline BesselDual bd_multiply_log(double c, BesselDual a) {
  return {stan::math::multiply_log(c, a.v), c * (a.dv / a.v), c * (a.dz / a.v)};
}
inline BesselDual bd_square(BesselDual a) {
  return bd_apply(a, stan::math::square(a.v), 2.0 * a.v);
}
inline BesselDual bd_inv(BesselDual a) {
  return {stan::math::inv(a.v), -(a.dv / a.v) / a.v, -(a.dz / a.v) / a.v};
}
inline BesselDual bd_sqrt(BesselDual a) {
  const double s = std::sqrt(a.v);
  return {s, 0.5 * (a.dv / s), 0.5 * (a.dz / s)};
}
inline BesselDual bd_lgamma(BesselDual a) {
  return bd_apply(a, stan::math::lgamma(a.v), stan::math::digamma(a.v));
}
inline BesselDual bd_log_sum_exp(BesselDual a, BesselDual b) {
  const double value = stan::math::log_sum_exp(a.v, b.v);
  const double wa = stan::math::inv_logit(a.v - b.v);
  const double wb = stan::math::inv_logit(b.v - a.v);
  return {value, a.dv * wa + b.dv * wb, a.dz * wa + b.dz * wb};
}
// The value comes from boost's own evaluation, which the var instantiation
// shares; the derivative is Horner on the derivative polynomial.
template <size_t N>
inline BesselDual bd_poly(const double (&p)[N], BesselDual x) {
  const double value = boost::math::tools::evaluate_polynomial(p, x.v);
  double d = static_cast<double>(N - 1) * p[N - 1];
  for (size_t i = N - 1; i-- > 1;) d = d * x.v + static_cast<double>(i) * p[i];
  return bd_apply(x, value, d);
}

inline BesselDual log_bessel_i_dual(BesselDual v, BesselDual z) {
  using stan::math::EPSILON;
  if (z.v == 0) {
    if (v.v == 0) return bd_const(0.0);
    if (v.v > 0) return bd_const(stan::math::NEGATIVE_INFTY);
    return bd_const(stan::math::INFTY);
  }
  if (stan::math::is_inf(z.v)) return z;
  if (v.v == 0) {
    if (z.v < 7.75) {
      static constexpr double P[15] = {
          1.00000000000000000e+00, 2.49999999999999909e-01,
          2.77777777777782257e-02, 1.73611111111023792e-03,
          6.94444444453352521e-05, 1.92901234513219920e-06,
          3.93675991102510739e-08, 6.15118672704439289e-10,
          7.59407002058973446e-12, 7.59389793369836367e-14,
          6.27767773636292611e-16, 4.34709704153272287e-18,
          2.63417742690109154e-20, 1.13943037744822825e-22,
          9.07926920085624812e-25};
      return bd_log1p_exp(bd_multiply_log(2, z) - std::log(4.0) +
                          bd_log(bd_poly(P, 0.25 * bd_square(z))));
    }
    if (z.v < 500) {
      static constexpr double P[22] = {
          3.98942280401425088e-01,  4.98677850604961985e-02,
          2.80506233928312623e-02,  2.92211225166047873e-02,
          4.44207299493659561e-02,  1.30970574605856719e-01,
          -3.35052280231727022e+00, 2.33025711583514727e+02,
          -1.13366350697172355e+04, 4.24057674317867331e+05,
          -1.23157028595698731e+07, 2.80231938155267516e+08,
          -5.01883999713777929e+09, 7.08029243015109113e+10,
          -7.84261082124811106e+11, 6.76825737854096565e+12,
          -4.49034849696138065e+13, 2.24155239966958995e+14,
          -8.13426467865659318e+14, 2.02391097391687777e+15,
          -3.08675715295370878e+15, 2.17587543863819074e+15};
      return z + bd_log(bd_poly(P, bd_inv(z))) - bd_multiply_log(0.5, z);
    }
    static constexpr double P[5] = {
        3.98942280401432905e-01, 4.98677850491434560e-02,
        2.80506308916506102e-02, 2.92179096853915176e-02,
        4.53371208762579442e-02};
    return z + bd_log(bd_poly(P, bd_inv(z))) - bd_multiply_log(0.5, z);
  }
  if (v.v == 1) {
    if (z.v < 7.75) {
      static constexpr double P[13] = {
          8.333333333333333803e-02, 6.944444444444341983e-03,
          3.472222222225921045e-04, 1.157407407354987232e-05,
          2.755731926254790268e-07, 4.920949692800671435e-09,
          6.834657311305621830e-11, 7.593969849687574339e-13,
          6.904822652741917551e-15, 5.220157095351373194e-17,
          3.410720494727771276e-19, 1.625212890947171108e-21,
          1.332898928162290861e-23};
      const BesselDual a = bd_square(z) * 0.25;
      const BesselDual p = bd_poly(P, a);
      // Q(a) = 1 + 0.5 a + p a^2, with p itself a function of a.
      const double q_coef[3] = {1, 0.5, p.v};
      const double q = boost::math::tools::evaluate_polynomial(q_coef, a.v);
      const BesselDual q_dual{
          q, 0.5 * a.dv + p.dv * a.v * a.v + 2.0 * p.v * a.v * a.dv,
          0.5 * a.dz + p.dz * a.v * a.v + 2.0 * p.v * a.v * a.dz};
      return bd_log(z) + bd_log(q_dual) - stan::math::LOG_TWO;
    }
    if (z.v < 500) {
      static constexpr double P[22] = {
          3.989422804014406054e-01,  -1.496033551613111533e-01,
          -4.675104253598537322e-02, -4.090895951581637791e-02,
          -5.719036414430205390e-02, -1.528189554374492735e-01,
          3.458284470977172076e+00,  -2.426181371595021021e+02,
          1.178785865993440669e+04,  -4.404655582443487334e+05,
          1.277677779341446497e+07,  -2.903390398236656519e+08,
          5.192386898222206474e+09,  -7.313784438967834057e+10,
          8.087824484994859552e+11,  -6.967602516005787001e+12,
          4.614040809616582764e+13,  -2.298849639457172489e+14,
          8.325554073334618015e+14,  -2.067285045778906105e+15,
          3.146401654361325073e+15,  -2.213318202179221945e+15};
      return z + bd_log(bd_poly(P, bd_inv(z))) - bd_multiply_log(0.5, z);
    }
    static constexpr double P[5] = {
        3.989422804014314820e-01, -1.496033551467584157e-01,
        -4.675105322571775911e-02, -4.090421597376992892e-02,
        -5.843630344778927582e-02};
    return z + bd_log(bd_poly(P, bd_inv(z))) - bd_multiply_log(0.5, z);
  }
  if (z.v > 100) {
    const double lim =
        std::pow((stan::math::square(v.v) + 2.5) / (2 * z.v), 3) / 24;
    if (lim < (EPSILON * 10)) {
      BesselDual s = bd_const(1);
      const BesselDual mu = 4 * bd_square(v);
      const BesselDual ex = 8 * z;
      BesselDual num = mu - 1;
      BesselDual denom = ex;
      s = s - num / denom;
      num = num * (mu - 9);
      denom = denom * (ex * 2);
      s = s + num / denom;
      num = num * (mu - 25);
      denom = denom * (ex * 3);
      s = s - num / denom;
      return z - bd_log(bd_sqrt(z * stan::math::TWO_PI)) + bd_log(s);
    }
  }
  const BesselDual log_half_z = bd_log(0.5 * z);
  BesselDual lgam = v.v > -1 ? bd_lgamma(v + 1.0) : bd_const(0);
  BesselDual lcons = (2.0 + v) * log_half_z;
  BesselDual out;
  if (v.v > -1) {
    out = bd_log_sum_exp(v * log_half_z - lgam, lcons - bd_lgamma(v + 2));
    lgam = lgam + bd_log1p(v);
  } else {
    out = lcons;
  }
  double m = 2;
  double lfac = 0;
  BesselDual old_out;
  do {
    lfac += std::log(m);
    lgam = lgam + bd_log(v + m);
    lcons = lcons + 2 * log_half_z;
    old_out = out;
    out = bd_log_sum_exp(out, lcons - lfac - lgam);
    m++;
  } while (out.v > old_out.v || out.v < old_out.v);
  return out;
}

// Fast power-series evaluation of log I_v(z) and (optionally) d/dz log I_v(z)
// for v > -1 and finite z > 0. Every series term t_m = (z^2/4)^m / (m!
// prod(v+j)) is strictly positive, avoiding the per-term log/exp/log_sum_exp
// overhead of the log-domain recurrence. Returns false when the caller should
// fall back to the existing approximation/asymptotic paths (v == 0/1, v == -1,
// z == 0, non-finite, or very large z).
static bool log_bessel_i_series(double v, double z, double* out_val,
                                double* out_dz) {
  if (!(v > -1.0 && z > 0.0 && std::isfinite(v) && std::isfinite(z) &&
        v != 0.0 && v != 1.0 && z <= 100.0)) {
    return false;
  }
  const double w = 0.25 * z * z;
  double sum_tail = 0.0;
  double dsum = 0.0;
  double term = 1.0;
  double log_scale = 0.0;
  double scale = 1.0;
  bool converged = (w == 0.0);
  if (!converged) {
    for (int m = 1; m <= 256; ++m) {
      const double denom =
          static_cast<double>(m) * (v + static_cast<double>(m));
      term *= w / denom;
      sum_tail += term;
      if (out_dz) dsum += static_cast<double>(m) * term;
      if (sum_tail > 0x1p256 || term > 0x1p256) {
        scale *= 0x1p-256;
        sum_tail *= 0x1p-256;
        dsum *= 0x1p-256;
        term *= 0x1p-256;
        log_scale += 256.0 * stan::math::LOG_TWO;
      }
      const double sum_est = scale + sum_tail;
      if (w <= denom && term <= sum_est * 0x1p-54 &&
          (!out_dz || dsum == 0.0 ||
           static_cast<double>(m) * term <= dsum * 0x1p-54)) {
        converged = true;
        break;
      }
    }
  }
  if (!converged) return false;
  if (out_val) {
    // Precomputed log(n!) for integer orders 2..20 avoids lgamma in periodic
    // HSGP models.
    static constexpr double kLogFact[21] = {
        0.0,
        0.0,
        0.69314718055994530942,
        1.79175946922805500081,
        3.17805383034794561965,
        4.78749174278204599425,
        6.57925121201010099506,
        8.52516136106541430017,
        10.6046029027452502284,
        12.8018274800814696112,
        15.1044125730755152952,
        17.5023078458738858393,
        19.9872144956618861495,
        22.5521638531234228856,
        25.1912211827386815000,
        27.8992713838408915661,
        30.6718601060806728038,
        33.5050734501368888840,
        36.3954452080330535762,
        39.3398841871994940362,
        42.3356164607534850297,
    };
    const double lgam = (v >= 2.0 && v <= 20.0 && v == std::floor(v))
                            ? kLogFact[static_cast<int>(v)]
                            : block_math::lgamma_scalar(v + 1.0);
    const double log_s =
        (log_scale == 0.0)
            ? block_math::log1p_scalar(sum_tail)
            : block_math::log_scalar(scale + sum_tail) + log_scale;
    const double val = v * block_math::log_scalar(0.5 * z) - lgam + log_s;
    if (!std::isfinite(val)) return false;
    *out_val = val;
  }
  if (out_dz) {
    const double dz = (v + 2.0 * (dsum / (scale + sum_tail))) / z;
    if (!std::isfinite(dz)) return false;
    *out_dz = dz;
  }
  return true;
}

struct LogModifiedBessel1Rule {
  static double value(double v, double z) {
    double val = 0.0;
    if (log_bessel_i_series(v, z, &val, nullptr)) return val;
    return stan::math::log_modified_bessel_first_kind(v, z);
  }
  template <bool A0, bool A1>
  static void chain(double v, double z, double, double g, double& lv,
                    double& lz) {
    // Where the approximation is a constant or ignores the order, the var
    // tape never reaches that argument, so even a non-finite seed leaves
    // its adjoint alone. Seed the dual pass with g directly so divisions such
    // as g / z avoid overflowing an intermediate 1 / z before scaling by g.
    const bool reaches_z = z != 0;
    const bool reaches_v =
        reaches_z && !stan::math::is_inf(z) && v != 0 && v != 1;
    if constexpr (!A0 && A1) {
      double dz = 0.0;
      if (reaches_z && z > 1e-150 && log_bessel_i_series(v, z, nullptr, &dz)) {
        lz += g * dz;
        return;
      }
    }
    // Seed directly with g when |g| <= 1 so divisions like g / z avoid
    // overflowing 1 / z for subnormal z, and seed with 1.0 when |g| > 1
    // (scaling after) so large seeds like 1e308 do not overflow intermediate
    // polynomial terms such as bd_square.
    const bool scale_after = std::fabs(g) > 1.0;
    const double seed = scale_after ? 1.0 : g;
    const BesselDual r =
        log_bessel_i_dual({v, (A0 && reaches_v) ? seed : 0.0, 0.0},
                          {z, 0.0, (A1 && reaches_z) ? seed : 0.0});
    if constexpr (A0) {
      if (reaches_v) lv += scale_after ? g * r.dv : r.dv;
    }
    if constexpr (A1) {
      if (reaches_z) lz += scale_after ? g * r.dz : r.dz;
    }
  }
};

// The rule for each opcode of STANLI_SCALAR_BINARY_LIST. fmax and fmin
// take extremum_bwd instead, so they have none.
template <uint16_t Code>
struct BinaryRule;
#define STANLI_BINARY_RULE(code, rule) \
  template <>                          \
  struct BinaryRule<code> : rule {};
STANLI_BINARY_RULE(OP_ATAN2, Atan2Rule)
STANLI_BINARY_RULE(OP_BETA_FN, BetaRule)
STANLI_BINARY_RULE(OP_FDIM, FdimRule)
STANLI_BINARY_RULE(OP_FMOD, FmodRule)
STANLI_BINARY_RULE(OP_GAMMA_P, GammaPRule)
STANLI_BINARY_RULE(OP_GAMMA_Q, GammaQRule)
STANLI_BINARY_RULE(OP_HYPOT, HypotRule)
STANLI_BINARY_RULE(OP_HYPERGEOMETRIC_1F0, Hypergeometric1F0Rule)
STANLI_BINARY_RULE(OP_LBETA, LbetaRule)
STANLI_BINARY_RULE(OP_LCHOOSE, LchooseRule)
STANLI_BINARY_RULE(OP_LMULTIPLY, LmultiplyRule)
STANLI_BINARY_RULE(OP_LOG_FALLING_FACTORIAL, LogFallingFactorialRule)
STANLI_BINARY_RULE(OP_LOG_INV_LOGIT_DIFF, LogInvLogitDiffRule)
STANLI_BINARY_RULE(OP_LOG_MODIFIED_BESSEL_1, LogModifiedBessel1Rule)
STANLI_BINARY_RULE(OP_LOG_RISING_FACTORIAL, LogRisingFactorialRule)
STANLI_BINARY_RULE(OP_OWENS_T, OwensTRule)
#undef STANLI_BINARY_RULE
template <>
struct BinaryRule<OP_FMAX> {
  static double value(double a, double b) { return stan::math::fmax(a, b); }
};
template <>
struct BinaryRule<OP_FMIN> {
  static double value(double a, double b) { return stan::math::fmin(a, b); }
};

template <typename Rule, bool A0, bool A1>
void binary_rule_bwd_typed(KernelCtx& ctx) {
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const int64_t n = ctx.out.len;
  const int64_t na = s0 ? 1 : n, nb = s1 ? 1 : n;
  const double* x = ctx.in[0].data;
  const double* y = ctx.in[1].data;
  LaneScratch scratch(static_cast<size_t>(n + na + nb));
  double* val = scratch.data();
  double* la = val + n;
  double* lb = la + na;
  for (int64_t i = 0; i < n; ++i)
    val[i] = Rule::value(x[s0 ? 0 : i], y[s1 ? 0 : i]);
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = n; i-- > 0;) {
    const double g = 0.0 + dout[i];
    Rule::template chain<A0, A1>(x[s0 ? 0 : i], y[s1 ? 0 : i], val[i], g,
                                 la[s0 ? 0 : i], lb[s1 ? 0 : i]);
  }
  if constexpr (A0) {
    for (int64_t i = 0; i < na; ++i) ctx.in_adj[0].data[i] += la[i];
  }
  if constexpr (A1) {
    for (int64_t i = 0; i < nb; ++i) ctx.in_adj[1].data[i] += lb[i];
  }
}

template <typename Rule>
void binary_rule_bwd(KernelCtx& ctx) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (a0 && a1) {
    binary_rule_bwd_typed<Rule, true, true>(ctx);
  } else if (a0) {
    binary_rule_bwd_typed<Rule, true, false>(ctx);
  } else if (a1) {
    binary_rule_bwd_typed<Rule, false, true>(ctx);
  }
}

// fmax and fmin. stan-math's overloads return one of the operand vars (or a
// fresh constant), so on a var tape each lane's seed only moves onto the
// operand that won, as extremum_route decides. This reproduces that tape's
// arithmetic exactly:
//  - each operand's adjoint starts from a fresh vari's +0.0 and is added to
//    the slot once, so a losing lane still adds +0.0 and a -0.0 seed
//    becomes +0.0;
//  - a broadcast operand sums its winning lanes in descending order, the
//    order in which the tape seeded them;
//  - a lane with two NaN operands assigns NaN to each active operand after
//    all seeds land, which leaves that operand's adjoint NaN;
//  - all of a's adjoints are added before b's, which matters when both
//    input slots share one adjoint.
// The kernel needs no scratch: every decision reads only the inputs.
template <bool Maximum>
void extremum_side(const KernelCtx& ctx, int side, bool a_active,
                   bool b_active) {
  const ExtremumRoute own = side == 0 ? ExtremumRoute::kA : ExtremumRoute::kB;
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  const int64_t n = ctx.out.len;
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  const double* x = ctx.in[0].data;
  const double* y = ctx.in[1].data;
  double* adj = ctx.in_adj[side].data;
  const auto route = [&](int64_t i) {
    return extremum_route(Maximum, a_active, b_active, x[s0 ? 0 : i],
                          y[s1 ? 0 : i]);
  };
  if (ctx.in[side].len == 1) {
    double sum = 0.0;
    bool poisoned = false;
    for (int64_t i = n; i-- > 0;) {
      const ExtremumRoute r = route(i);
      if (r == own)
        sum += dout[i];
      else if (r == ExtremumRoute::kBothNaN)
        poisoned = true;
    }
    adj[0] += poisoned ? stan::math::NOT_A_NUMBER : sum;
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    const ExtremumRoute r = route(i);
    double lane = 0.0;
    if (r == own)
      lane += dout[i];
    else if (r == ExtremumRoute::kBothNaN)
      lane = stan::math::NOT_A_NUMBER;
    adj[i] += lane;
  }
}

template <bool Maximum>
void extremum_bwd(KernelCtx& ctx) {
  const bool a0 = ctx.in_adj[0].data != nullptr;
  const bool a1 = ctx.in_adj[1].data != nullptr;
  if (a0) extremum_side<Maximum>(ctx, 0, a0, a1);
  if (a1) extremum_side<Maximum>(ctx, 1, a0, a1);
}

// fmax and fmin route the seed to the winning operand (extremum_bwd). A
// model's log_inv_logit_diff runs runtime/stdlib's @vjp function. The
// opcode is left for two cases: a call whose sizes Stan Math's check
// rejects, and a call in a solver callback, which calls Stan Math's
// function because the solver's AD cannot run a pullback
// (stdlib_reaches_vjp). log_modified_bessel_first_kind with a data order of
// zero everywhere takes the closed form d/dz log I_0(z) = I_1(z) / I_0(z).
template <uint16_t Code>
void binary_bwd_for(KernelCtx& ctx) {
  if constexpr (Code == OP_FMAX)
    extremum_bwd<true>(ctx);
  else if constexpr (Code == OP_FMIN)
    extremum_bwd<false>(ctx);
  else if constexpr (Code == OP_LOG_MODIFIED_BESSEL_1) {
    if (!ctx.in_adj[0].data && ctx.in_adj[1].data) {
      const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
      const int64_t n = ctx.out.len;
      bool all_zero_order = true;
      for (int64_t i = 0; i < (s0 ? 1 : n); ++i) {
        if (ctx.in[0].data[i] != 0.0) {
          all_zero_order = false;
          break;
        }
      }
      if (all_zero_order) {
        const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
        // At z = 0 the value is a constant that the var tape never
        // connects to z, so that lane adds nothing, whatever its seed.
        if (s1) {
          if (ctx.in[1].data[0] == 0.0) return;
          const double deriv = log_bessel_i0_deriv(ctx.in[1].data[0]);
          double acc = 0.0;
          for (int64_t i = n; i-- > 0;) acc += dout[i];
          if (acc != 0.0) ctx.in_adj[1].data[0] += acc * deriv;
        } else {
          for (int64_t i = n; i-- > 0;) {
            const double d = dout[i];
            if (d != 0.0 && ctx.in[1].data[i] != 0.0)
              ctx.in_adj[1].data[i] +=
                  d * log_bessel_i0_deriv(ctx.in[1].data[i]);
          }
        }
        return;
      }
    }
    binary_rule_bwd<BinaryRule<Code>>(ctx);
  } else
    binary_rule_bwd<BinaryRule<Code>>(ctx);
}

#define STANLI_DEFINE_BINARY(code, name, fn)  \
  void name##_2fwd(KernelCtx& ctx) {          \
    binary_fwd(ctx, BinaryRule<code>::value); \
  }                                           \
  void name##_2bwd(KernelCtx& ctx) { binary_bwd_for<code>(ctx); }
STANLI_SCALAR_BINARY_LIST(STANLI_DEFINE_BINARY)
#undef STANLI_DEFINE_BINARY

// An int argument arrives in an ordinary double slot, holding the exact
// integer it was declared with. Rounding rather than truncating keeps a
// value that took a detour through arithmetic (a loop bound, a size)
// landing on the integer it names.
int as_int(double v) { return static_cast<int>(std::llround(v)); }

void binary_integer_fwd(KernelCtx& ctx, uint16_t opcode) {
  const bool s0 = ctx.in[0].len == 1, s1 = ctx.in[1].len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = static_cast<double>(evaluate_integer_binary_builtin(
        opcode, as_int(ctx.in[0].data[s0 ? 0 : i]),
        as_int(ctx.in[1].data[s1 ? 0 : i])));
}

void binary_integer_bwd(KernelCtx&) {}

void to_int_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    const double x = ctx.in[0].data[i];
    stanli::checks::check_bounded("to_int", "x", x,
                                  std::numeric_limits<int>::min(),
                                  std::numeric_limits<int>::max());
    ctx.out.data[i] = static_cast<int>(x);
  }
}

#define STANLI_DEFINE_BINARY_INTEGER(code, name, fn) \
  void name##_2ifwd(KernelCtx& ctx) { binary_integer_fwd(ctx, code); }
STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_DEFINE_BINARY_INTEGER)
#undef STANLI_DEFINE_BINARY_INTEGER

// Which lane of the int argument pairs with output lane i.
//
// Flat order agrees between the two sides everywhere but one place: an
// int array's last two extents are row-major, a matrix's are
// column-major. stan-math's apply_scalar_binary walks the matrix a row at
// a time against the array's outer index, so `ldexp(m, n)` on a 2x2
// matrix and an array[2, 2] int pairs n[i][j] with m(i, j) -- the
// off-diagonals would swap under a flat pairing. The lowering passes rows
// and cols in idata for exactly that combination; everywhere else the
// orders coincide and there is nothing to undo.
struct IntLane {
  bool broadcast = false;
  int64_t rows = 0, cols = 0;  // 0 when the flat orders already agree

  static IntLane of(const KernelCtx& ctx, const Desc& ints) {
    IntLane lane;
    lane.broadcast = ints.len == 1;
    if (ctx.n_idata == 2) {
      lane.rows = ctx.idata[0];
      lane.cols = ctx.idata[1];
    }
    return lane;
  }
  int64_t operator()(int64_t i) const {
    if (broadcast) return 0;
    if (rows == 0) return i;
    const int64_t elem = rows * cols, block = i / elem, off = i % elem;
    return block * elem + (off % rows) * cols + off / rows;
  }
};

// ---------------------------------------------------------------------------
// Rules for the lists with one int argument. value(x, k) and chain(x, k, ...)
// take the real side first whatever the function's own argument order; the
// int side never has an adjoint.

inline double eval_bessel_first_kind(int v, double a) {
  stanli::checks::check_not_nan("bessel_first_kind", "z", a);
  return boost::math::cyl_bessel_j(v, a);
}
inline double eval_falling_factorial(double a, int b) {
  stanli::checks::check_not_nan("falling_factorial", "first argument", a);
  stanli::checks::check_nonnegative("falling_factorial", "second argument", b);
  return boost::math::falling_factorial(a, b, stan::math::boost_policy_t<>());
}
inline double eval_rising_factorial(double a, int b) {
  stanli::checks::check_not_nan("rising_factorial", "first argument", a);
  stanli::checks::check_nonnegative("rising_factorial", "second argument", b);
  return boost::math::rising_factorial(a, b, stan::math::boost_policy_t<>());
}

struct BesselFirstKindRule {
  static double value(double a, int v) { return eval_bessel_first_kind(v, a); }
  static void chain(double a, int v, double ret_val, double g, double& la) {
    const double precomp_bessel =
        v * ret_val / a - eval_bessel_first_kind(v + 1, a);
    la += g * precomp_bessel;
  }
};

struct BesselSecondKindRule {
  static double value(double a, int v) {
    return boost::math::cyl_neumann(v, a);
  }
  static void chain(double a, int v, double ret_val, double g, double& la) {
    const double precomp_bessel =
        v * ret_val / a - boost::math::cyl_neumann(v + 1, a);
    la += g * precomp_bessel;
  }
};

// The modified Bessel varis keep the order as a double.
struct ModifiedBesselFirstKindRule {
  static double value(double b, int v) {
    return stan::math::modified_bessel_first_kind(v, b);
  }
  static void chain(double b, int v, double, double g, double& lb) {
    const double ad = v;
    lb += g * (-ad * stan::math::modified_bessel_first_kind(v, b) / b +
               stan::math::modified_bessel_first_kind(v - 1, b));
  }
};

struct ModifiedBesselSecondKindRule {
  static double value(double b, int v) {
    return boost::math::cyl_bessel_k(v, b);
  }
  static void chain(double b, int v, double, double g, double& lb) {
    const double ad = v;
    lb -= g * (ad * boost::math::cyl_bessel_k(v, b) / b +
               boost::math::cyl_bessel_k(v - 1, b));
  }
};

struct BinaryLogLossRule {
  static double value(double y_hat, int y) {
    return y == 0 ? -stan::math::log1p(-y_hat) : -std::log(y_hat);
  }
  static void chain(double y_hat, int y, double, double g, double& l) {
    if (y == 0)
      l += g / (1.0 - y_hat);
    else
      l -= g / y_hat;
  }
};

struct LmgammaRule {
  static double value(double b, int k) {
    const double result = k * (k - 1) * stan::math::LOG_PI_OVER_FOUR;
    if (k <= 0) return result;
    const Eigen::ArrayXd seq = Eigen::ArrayXd::LinSpaced(k, 1, k);
    Eigen::ArrayXd terms(k);
    for (int i = 0; i < k; ++i)
      terms[i] = stan::math::lgamma(b + (1.0 - seq[i]) / 2.0);
    return result + terms.sum();
  }
  static void chain(double b, int k, double, double g, double& lb) {
    const double ad = k;
    double deriv = 0;
    for (int i = 1; i < ad + 1; i++)
      deriv += stan::math::digamma(b + (1.0 - i) / 2.0);
    lb += g * deriv;
  }
};

struct FallingFactorialRule {
  static double value(double a, int b) { return eval_falling_factorial(a, b); }
  static void chain(double a, int b, double val, double g, double& la) {
    const double digamma_ab =
        stan::math::digamma(a + 1) - stan::math::digamma(a - b + 1);
    la += g * val * digamma_ab;
  }
};

struct RisingFactorialRule {
  static double value(double a, int b) { return eval_rising_factorial(a, b); }
  static void chain(double a, int b, double, double g, double& la) {
    const double bd = b;
    la += g * eval_rising_factorial(a, b) *
          (stan::math::digamma(a + bd) - stan::math::digamma(a));
  }
};

struct LdexpRule {
  static double value(double a, int b) { return std::ldexp(a, b); }
  static void chain(double, int b, double, double g, double& la) {
    la += std::ldexp(g, b);
  }
};

template <uint16_t Code>
struct IntRule;
#define STANLI_INT_RULE(code, rule) \
  template <>                       \
  struct IntRule<code> : rule {};
STANLI_INT_RULE(OP_BESSEL_1, BesselFirstKindRule)
STANLI_INT_RULE(OP_BESSEL_2, BesselSecondKindRule)
STANLI_INT_RULE(OP_MODIFIED_BESSEL_1, ModifiedBesselFirstKindRule)
STANLI_INT_RULE(OP_MODIFIED_BESSEL_2, ModifiedBesselSecondKindRule)
STANLI_INT_RULE(OP_BINARY_LOG_LOSS, BinaryLogLossRule)
STANLI_INT_RULE(OP_LMGAMMA, LmgammaRule)
STANLI_INT_RULE(OP_FALLING_FACTORIAL, FallingFactorialRule)
STANLI_INT_RULE(OP_RISING_FACTORIAL, RisingFactorialRule)
STANLI_INT_RULE(OP_LDEXP, LdexpRule)
#undef STANLI_INT_RULE

// The int side never carries an adjoint -- Stan integers are data -- so
// unlike binary_rule_bwd there is nothing to dispatch on. The lane order
// and the accumulators follow binary_rule_bwd_typed.
template <bool IntFirst, typename Rule>
void binary_int_bwd(KernelCtx& ctx) {
  const Desc& re = ctx.in[IntFirst ? 1 : 0];
  const Desc& iv = ctx.in[IntFirst ? 0 : 1];
  double* re_adj = ctx.in_adj[IntFirst ? 1 : 0].data;
  if (!re_adj) return;
  const IntLane lane = IntLane::of(ctx, iv);
  const bool rs = re.len == 1;
  const int64_t n = ctx.out.len;
  const int64_t nr = rs ? 1 : n;
  LaneScratch scratch(static_cast<size_t>(n + nr));
  double* val = scratch.data();
  double* acc = val + n;
  for (int64_t i = 0; i < n; ++i)
    val[i] = Rule::value(re.data[rs ? 0 : i], as_int(iv.data[lane(i)]));
  const double* dout = n == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t i = n; i-- > 0;) {
    const double g = 0.0 + dout[i];
    Rule::chain(re.data[rs ? 0 : i], as_int(iv.data[lane(i)]), val[i], g,
                acc[rs ? 0 : i]);
  }
  for (int64_t i = 0; i < nr; ++i) re_adj[i] += acc[i];
}

template <bool IntFirst, typename F>
void binary_int_fwd(KernelCtx& ctx, F&& f) {
  const Desc& re = ctx.in[IntFirst ? 1 : 0];
  const Desc& iv = ctx.in[IntFirst ? 0 : 1];
  const IntLane lane = IntLane::of(ctx, iv);
  const bool rs = re.len == 1;
  for (int64_t i = 0; i < ctx.out.len; ++i)
    ctx.out.data[i] = f(re.data[rs ? 0 : i], as_int(iv.data[lane(i)]));
}

// Both macros hand their lambda (real, int) and put the two back in the
// function's own order, so the kernel templates stay ignorant of it.
#define STANLI_DEFINE_BINARY_INT(code, name, int_first)   \
  void name##_2fwd(KernelCtx& ctx) {                      \
    binary_int_fwd<int_first>(ctx, IntRule<code>::value); \
  }                                                       \
  void name##_2bwd(KernelCtx& ctx) {                      \
    binary_int_bwd<int_first, IntRule<code>>(ctx);        \
  }
#define STANLI_DEF_IF(code, name, fn) STANLI_DEFINE_BINARY_INT(code, name, true)
#define STANLI_DEF_IS(code, name, fn) \
  STANLI_DEFINE_BINARY_INT(code, name, false)
STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_DEF_IF)
STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_DEF_IS)
#undef STANLI_DEF_IS
#undef STANLI_DEF_IF
#undef STANLI_DEFINE_BINARY_INT

}  // namespace

void register_scalar_binary_kernels() {
#define STANLI_REGISTER_BINARY(code, name, fn)   \
  {                                              \
    Kernel k{name##_2fwd, name##_2bwd, nullptr}; \
    k.derivative_mechanism = "closed form";      \
    register_kernel(code, k);                    \
  }
  STANLI_SCALAR_BINARY_LIST(STANLI_REGISTER_BINARY)
  STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_REGISTER_BINARY)
  STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_REGISTER_BINARY)
#undef STANLI_REGISTER_BINARY
#define STANLI_REGISTER_INTEGER_BINARY(code, name, fn) \
  register_kernel(code, Kernel{name##_2ifwd, binary_integer_bwd, nullptr});
  STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_REGISTER_INTEGER_BINARY)
#undef STANLI_REGISTER_INTEGER_BINARY
  register_kernel(OP_TO_INT, Kernel{to_int_fwd, binary_integer_bwd, nullptr});
}

}  // namespace stanli
