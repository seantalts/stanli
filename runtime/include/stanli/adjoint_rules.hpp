#ifndef STANLI_ADJOINT_RULES_HPP
#define STANLI_ADJOINT_RULES_HPP

#include <stanli/block_math_prim.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Phi.hpp>
#include <stan/math/prim/fun/acosh.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/inv_Phi.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/inv_sqrt.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/log1m_inv_logit.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log2.hpp>
#include <stan/math/prim/fun/log_inv_logit.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/trigamma.hpp>
#include <stan/math/prim/prob/std_normal_log_qf.hpp>
#include <stan/math/prim/prob/std_normal_lpdf.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace stanli {

// The rules with more to them than one expression, shared by the scalar
// sweep and the ranged one. `t` is the output adjoint, already consumed
// from its cell.
inline void pow_rule(uint8_t law, double t, double va, double vb, double vd,
                     double& adj_a, double& adj_b) {
  if (va == 0.0) {
    adj_a += pow_zero_base_partial(law, t, va, vb);
    return;
  }
  const double m = t * vd;
  // t * b * pow(a, b - 1) directly when y or a nonzero t * y is subnormal:
  // m * b / a would underflow first, though the partial need not (a seed of
  // 1e-200 at a = y = 1e-200 has the partial 1e-200, not 0).
  const bool tiny =
      std::fabs(vd) < std::numeric_limits<double>::min() ||
      (t != 0.0 && std::fabs(m) < std::numeric_limits<double>::min());
  if (tiny && va > 0.0 && va < 1.0 && std::isfinite(vb)) {
    const double p = std::pow(va, vb - 1.0);
    if (std::isfinite(p)) {
      const double bp = vb * p;
      adj_a += std::isfinite(bp) ? t * bp : (t * p) * vb;
    } else if (vb == 0.0) {
      // The partial of pow(a, 0) is 0, though pow(a, -1) overflows for a
      // subnormal a (0 * inf would be NaN).
      adj_a += t * vb;
    } else {
      // pow(a, b - 1) overflows for a subnormal a, though t * b times it
      // need not (t = 1e-320 at a = 2^-1074, b = 0.01 gives about 0.013).
      // Split it into two equal factors q and scale t and b by one each.
      // Here t * y is subnormal and pow(a, b - 1) overflows, so a < 2^-972,
      // |t| < 2^-971, |b| < 0.054 and q lies in [2^512, 2^566]. Then t * q
      // and b * q are both normal or zero, and their product underflows or
      // overflows only when the partial does. Applying b to t * q first
      // would underflow: t = 1e-320, b = 1e-200 gives (t * q) * b of about
      // 2e-359, where the partial is about 2.024e-197.
      const double q = std::pow(va, 0.5 * (vb - 1.0));
      adj_a += (t * q) * (vb * q);
    }
  } else {
    adj_a += m * vb / va;
  }
  adj_b += m * std::log(va);
}

// Where one lane of fmax/fmin sends its adjoint, given which operands are
// autodiff variables. kNone covers a winning constant (the mixed overloads
// return a fresh var that carries no adjoint); kBothNaN is the callback var
// that stan-math builds for two NaN operands, which assigns NaN to the
// adjoint of each active operand. The kernel (scalar_binary.cpp) and the
// StanLIR reverse sweep both route through this one rule.
enum class ExtremumRoute : uint8_t { kA, kB, kNone, kBothNaN };

inline ExtremumRoute extremum_route(bool maximum, bool a_active, bool b_active,
                                    double x, double y) {
  // Without early returns, so that a loop of these has no branch.
  const bool x_nan = std::isnan(x), y_nan = std::isnan(y);
  const bool beats = a_active && !b_active ? (maximum ? x >= y : x <= y)
                                           : (maximum ? x > y : x < y);
  const bool a_wins = y_nan || (!x_nan && beats);
  const ExtremumRoute won =
      a_wins ? (a_active ? ExtremumRoute::kA : ExtremumRoute::kNone)
             : (b_active ? ExtremumRoute::kB : ExtremumRoute::kNone);
  return x_nan && y_nan ? ExtremumRoute::kBothNaN : won;
}

// fmax/fmin build no node at all: they return whichever operand won,
// so the whole adjoint routes to it. Which operand wins a tie is an
// instantiation property: the var,var overloads compare `a > b`
// (ties to b) where var,double compares `a >= b` (ties to the var),
// and a mixed call whose constant side wins returns a fresh constant
// that carries no adjoint at all. `law` holds the operands' activity
// from lowering (bit 0: a, bit 1: b; 0 is the legacy all-var form).
// NaN needs saying separately -- `a > b` is false when either is NaN, so
// the plain comparison would hand fmax(x, NaN) to the NaN, where
// stan-math returns x. A local declared and never assigned is NaN, so
// this is reachable and not hypothetical.
inline void extremum_rule(bool maximum, uint8_t law, double t, double x,
                          double y, double& adj_a, double& adj_b) {
  const bool a_active = law == 0 || (law & 0x1u) != 0;
  const bool b_active = law == 0 || (law & 0x2u) != 0;
  const ExtremumRoute r = extremum_route(maximum, a_active, b_active, x, y);
  // As selects rather than branches, so that a loop of these vectorizes;
  // each adjoint takes the same value as the routed update would give it.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const bool both_nan = r == ExtremumRoute::kBothNaN;
  adj_a = both_nan && a_active     ? nan
          : r == ExtremumRoute::kA ? adj_a + t
                                   : adj_a;
  adj_b = both_nan && b_active     ? nan
          : r == ExtremumRoute::kB ? adj_b + t
                                   : adj_b;
}

// At exactly zero stan-math returns a fresh node with no operand, so the
// derivative is dropped rather than being either sign; at NaN it poisons
// the operand's adjoint outright, which is what makes a sampler reject the
// draw rather than accept a finite gradient computed from nothing.
inline void fabs_rule(double t, double x, double& adj_a) {
  // As selects rather than branches, so that a loop of these vectorizes.
  ScalarPbOps o;
  adj_a = fabs_pullback_ops(o, adj_a, x, t);
}

// rev/fun/softmax.hpp for a Matrix<var> argument: in_adj += p * (out_adj -
// p . out_adj), with p the softmax values. The dot product adds in ascending
// order, as Eigen does for var expressions, which have no packet access.
// Elements sit `stride` apart.
inline void softmax_rule(int64_t n, const double* p, const double* out_adj,
                         double* in_adj, int64_t stride = 1) {
  if (n == 0) return;
  double d = p[0] * out_adj[0];
  for (int64_t k = 1; k < n; ++k) d += p[k * stride] * out_adj[k * stride];
  for (int64_t k = 0; k < n; ++k)
    in_adj[k * stride] += p[k * stride] * (out_adj[k * stride] - d);
}

// rev/fun/log_softmax.hpp for a Matrix<var> argument:
// in_adj += out_adj - sum(out_adj) * exp(out).
// Uses power-of-2 scaled Neumaier compensated summation for sum(out_adj) so
// large cancelling seeds (e.g. [1e308, 1e308, -1e308, -1e308] or
// [1e16, 1, -1e16, 1]) neither overflow nor lose cancellation precision.
// Elements sit `stride` apart.
inline void log_softmax_rule(int64_t n, const double* out,
                             const double* out_adj, double* in_adj,
                             int64_t stride = 1) {
  if (n == 0) return;
  // Single-pass unscaled Neumaier summation: also tracks max_abs and finiteness
  // so common inputs avoid a second pass, per-element ldexp, and bucket splits,
  // while preserving full cancellation accuracy (e.g. [1e16, 1, -1e16, 1]).
  double max_abs = 0.0;
  bool all_finite = true;
  double sum = 0.0;
  double comp = 0.0;
  for (int64_t k = 0; k < n; ++k) {
    const double v = out_adj[k * stride];
    if (!std::isfinite(v)) {
      all_finite = false;
      break;
    }
    const double a = std::fabs(v);
    if (a > max_abs) max_abs = a;
    block_math::two_sum_finite_into(sum, v, comp);
  }
  if (!all_finite || max_abs == 0.0) {
    double s = out_adj[0];
    for (int64_t k = 1; k < n; ++k) s += out_adj[k * stride];
    for (int64_t k = 0; k < n; ++k)
      in_adj[k * stride] += out_adj[k * stride] - s * std::exp(out[k * stride]);
    return;
  }
  if (max_abs > 1e-150 && max_abs * static_cast<double>(n) < 1e150) {
    const double s = sum + comp;
    if (stride == 1) {
      const Eigen::Map<const Eigen::ArrayXd> out_arr(out, n);
      const Eigen::Map<const Eigen::ArrayXd> dy_arr(out_adj, n);
      Eigen::Map<Eigen::ArrayXd> dx_arr(in_adj, n);
      dx_arr += dy_arr - s * out_arr.exp();
    } else {
      for (int64_t k = 0; k < n; ++k)
        in_adj[k * stride] +=
            out_adj[k * stride] - s * std::exp(out[k * stride]);
    }
    return;
  }
  int exp = 0;
  (void)std::frexp(max_abs, &exp);
  const double split = exp > -512 ? std::ldexp(1.0, exp - 512) : 0.0;
  double big_sum = 0.0;
  double big_comp = 0.0;
  double small_sum = 0.0;
  double small_comp = 0.0;
  for (int64_t k = 0; k < n; ++k) {
    const double raw = out_adj[k * stride];
    if (std::fabs(raw) >= split) {
      block_math::two_sum_finite_into(big_sum, std::ldexp(raw, -exp), big_comp);
    } else {
      block_math::two_sum_finite_into(small_sum, raw, small_comp);
    }
  }
  const double s_big = big_sum + big_comp;
  const double s_small = small_sum + small_comp;
  for (int64_t k = 0; k < n; ++k) {
    const double p = std::exp(out[k * stride]);
    const double prod = std::ldexp(s_big * p, exp) + s_small * p;
    in_adj[k * stride] += out_adj[k * stride] - prod;
  }
}

namespace detail {
inline constexpr double kBesselI0AsymMid[22] = {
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
inline constexpr double kBesselI0AsymFar[5] = {
    3.98942280401432905e-01, 4.98677850491434560e-02, 2.80506308916506102e-02,
    2.92179096853915176e-02, 4.53371208762579442e-02};

template <size_t N>
inline double horner_val_and_deriv(const double (&p)[N], double x, double& dp) {
  static_assert(N >= 2);
  double v = p[N - 1];
  dp = static_cast<double>(N - 1) * p[N - 1];
  for (size_t i = N - 1; i-- > 1;) {
    v = v * x + p[i];
    dp = dp * x + static_cast<double>(i) * p[i];
  }
  return v * x + p[0];
}
}  // namespace detail

// 1 - d/dz log(I_0(z)) = 1 - I_1(z)/I_0(z) for z >= 0, evaluated directly
// from Stan Math's asymptotic polynomial for z >= 7.75 to avoid cancellation
// in log(I_1(z)) - log(I_0(z)) and in 1 - I_1(z)/I_0(z).
inline double one_minus_log_bessel_i0_deriv(double z) {
  if (z == 0.0) return 1.0;
  if (z < 7.75) {
    return 1.0 - std::exp(cold_log_modified_bessel_first_kind(1.0, z) -
                          cold_log_modified_bessel_first_kind(0.0, z));
  }
  const double inv_z = 1.0 / z;
  double dp = 0.0;
  const double p =
      z < 500.0
          ? detail::horner_val_and_deriv(detail::kBesselI0AsymMid, inv_z, dp)
          : detail::horner_val_and_deriv(detail::kBesselI0AsymFar, inv_z, dp);
  return 0.5 * inv_z + (inv_z * inv_z) * (dp / p);
}

// d/dz log(I_0(z)) = I_1(z)/I_0(z) for z >= 0.
inline double log_bessel_i0_deriv(double z) {
  if (z == 0.0) return 0.0;
  if (z < 7.75) {
    return std::exp(cold_log_modified_bessel_first_kind(1.0, z) -
                    cold_log_modified_bessel_first_kind(0.0, z));
  }
  return 1.0 - one_minus_log_bessel_i0_deriv(z);
}

inline void lse2_rule(double t, double va, double vb, double& adj_a,
                      double& adj_b) {
  adj_a += t * stan::math::inv_logit(va - vb);
  adj_b += t * stan::math::inv_logit(vb - va);
}

// Ops-abstracted hot path for log_diff_exp(x, y) matching
// stan::math::log_diff_exp / log1m_exp operation-for-operation when
// x > y && x < +inf && y > -inf. Shared by C++ and JIT lowering.
template <typename Ops, typename T, typename ColdFn>
inline T log_diff_exp_value_ops(Ops& o, T x, T y, ColdFn&& cold_fn) {
  return o.branch_hot(
      x, y,
      [&] {
        const T a = o.sub(y, x);
        return o.branch_gt_log_half(
            a, [&] { return o.add(x, o.log(o.neg(o.expm1(a)))); },
            [&] { return o.add(x, o.log1p(o.neg(o.exp(a)))); });
      },
      cold_fn);
}

// Ops-abstracted pullback for log_diff_exp(va, vb) matching
// rev/fun/log_diff_exp.hpp operation-for-operation. Shared by C++ and JIT
// lowering; expm1 has observably different rounding from exp(d) - 1.
template <typename Ops, typename T, typename SubAFn, typename SubBFn>
inline void log_diff_exp_rule_ops(Ops& o, T t, T va, T vb, bool want_a,
                                  bool want_b, SubAFn&& sub_a, SubBFn&& sub_b) {
  if (want_a) sub_a(o.div(t, o.expm1(o.sub(vb, va))));
  if (want_b) sub_b(o.div(t, o.expm1(o.sub(va, vb))));
}

namespace detail {
struct DoubleLogDiffExpOps {
  double add(double a, double b) const { return a + b; }
  double sub(double a, double b) const { return a - b; }
  double neg(double a) const { return -a; }
  double div(double a, double b) const { return a / b; }
  double exp(double a) const { return std::exp(a); }
  double expm1(double a) const { return std::expm1(a); }
  double log(double a) const { return std::log(a); }
  double log1p(double a) const { return std::log1p(a); }
  template <typename HotFn, typename ColdFn>
  double branch_hot(double a, double b, HotFn&& hot_fn,
                    ColdFn&& cold_fn) const {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    return (a > b && a < kInf && b > -kInf) ? hot_fn() : cold_fn();
  }
  template <typename HiFn, typename LoFn>
  double branch_gt_log_half(double a, HiFn&& hi_fn, LoFn&& lo_fn) const {
    return a > stan::math::LOG_HALF ? hi_fn() : lo_fn();
  }
};
}  // namespace detail

inline void log_diff_exp_rule(double t, double va, double vb, double& adj_a,
                              double& adj_b) {
  detail::DoubleLogDiffExpOps ops;
  log_diff_exp_rule_ops(
      ops, t, va, vb, true, true, [&](double x) { adj_a -= x; },
      [&](double x) { adj_b -= x; });
}

inline double log_diff_exp_value(double x, double y) {
  detail::DoubleLogDiffExpOps ops;
  return log_diff_exp_value_ops(ops, x, y, [x, y] {
    return (x <= y) ? ((x < std::numeric_limits<double>::infinity() && x == y)
                           ? -std::numeric_limits<double>::infinity()
                           : std::numeric_limits<double>::quiet_NaN())
                    : stan::math::log1m_exp(y - x) + x;
  });
}

// Ops-abstracted value and slope for log_inv_logit / log1m_inv_logit. Shared
// by the interpreter (ordinal_log_inv_logit*) and veclift JIT so domain
// guards, cutoffs, and arithmetic live in one place.
inline constexpr double kOrdinalLogInvLogitSlopeCutoff = -37.0;

template <typename Ops, typename T, typename ColdFn>
inline T log_inv_logit_value_ops(Ops& o, T x, double max_abs,
                                 ColdFn&& cold_fn) {
  const T a = o.abs(x);
  return o.branch_le_max_abs(
      a, max_abs,
      [&] {
        const T l = o.log1p(o.exp(o.neg(a)));
        return o.select_lt_zero(x, o.sub(x, l), o.neg(l));
      },
      [&] { return cold_fn(x); });
}

template <typename Ops, typename T>
inline T log_inv_logit_slope_ops(Ops& o, T y, bool negate) {
  return o.branch_le_zero(
      y,
      [&] {
        return o.branch_lt_cutoff(
            y, kOrdinalLogInvLogitSlopeCutoff,
            [&] { return o.constant(negate ? -1.0 : 1.0); },
            [&] {
              const T em1 = o.expm1(y);
              return negate ? em1 : o.neg(em1);
            });
      },
      [&] { return o.constant(std::numeric_limits<double>::quiet_NaN()); });
}

template <typename Ops, typename T, typename ColdFn>
inline T log1m_exp_value_ops(Ops& o, T x, double max_abs, ColdFn&& cold_fn) {
  return o.branch_in_neg_range(
      x, max_abs, /*open_zero=*/false,
      [&] {
        return o.branch_gt_log_half(
            x, [&] { return o.std_log_neg_expm1(x); },
            [&] { return o.log1p(o.neg(o.exp(x))); });
      },
      [&] { return cold_fn(x); });
}

template <typename Ops, typename T, typename ColdFn>
inline T log1m_exp_delta_ops(Ops& o, T x, T seed, double max_abs,
                             ColdFn&& cold_fn) {
  return o.branch_in_neg_range(
      x, max_abs, /*open_zero=*/true,
      [&] {
        return o.branch_lt_cutoff(
            x, kOrdinalLogInvLogitSlopeCutoff,
            [&] { return o.neg(o.mul(seed, o.exp(x))); },
            [&] { return o.neg(o.div(seed, o.expm1(o.neg(x)))); });
      },
      [&] { return cold_fn(x, seed); });
}

inline void lmultiply_rule(double t, double va, double vb, double& adj_a,
                           double& adj_b) {
  adj_a += t * std::log(vb);
  adj_b += t * va / vb;
}

// rev/fun/log_mix.hpp: partials through the helper, with the arms swapped
// when lambda1 <= lambda2 so the exponential cannot overflow. Transcribed
// rather than reused because log_mix's partials live in the rev overload,
// which rvar cannot select. `e` is precomputed exp(-|vb - vc|) and `gt` is
// (vb > vc).
inline void log_mix_rule_with_exp(double t, double va, bool gt, double e,
                                  double& adj_a, double& adj_b, double& adj_c) {
  double theta_d = va;
  double one_m_exp, one_m_t_prod, one_d;
  auto helper = [&](double th) {
    one_m_exp = 1.0 - e;
    const double one_m_t = 1.0 - th;
    one_m_t_prod = one_m_t * e;
    one_d = 1.0 / (th + one_m_t_prod);
  };
  if (gt) {
    helper(theta_d);
  } else {
    helper(1.0 - theta_d);
    one_m_exp = -one_m_exp;
    const double swapped = one_m_t_prod;
    one_m_t_prod = 1.0 - theta_d;
    theta_d = swapped;
  }
  // Descending operand order, as the propagator's per-edge tape entries
  // unwind.
  adj_c += t * (one_m_t_prod * one_d);
  adj_b += t * (theta_d * one_d);
  adj_a += t * (one_m_exp * one_d);
}

inline void log_mix_rule(double t, double va, double vb, double vc,
                         double& adj_a, double& adj_b, double& adj_c) {
  const bool gt = vb > vc;
  const double d = gt ? (vc - vb) : (vb - vc);
  const double e = block_math::exp_scalar(d);
  log_mix_rule_with_exp(t, va, gt, e, adj_a, adj_b, adj_c);
}

template <int Opcode>
struct UnaryRule;

#define STANLI_DEFINE_UNARY_RULE(code, name, VAL, DELTA, TOPOLOGY)            \
  template <>                                                                 \
  struct UnaryRule<code> {                                                    \
    static constexpr UnaryTopology topology = TOPOLOGY;                       \
    static double value(double x) { return (VAL); }                           \
    static double delta([[maybe_unused]] double x, [[maybe_unused]] double y, \
                        [[maybe_unused]] double seed) {                       \
      return (DELTA);                                                         \
    }                                                                         \
  };
STANLI_SCALAR_UNARY_LIST(STANLI_DEFINE_UNARY_RULE)
#undef STANLI_DEFINE_UNARY_RULE

}  // namespace stanli

#endif
