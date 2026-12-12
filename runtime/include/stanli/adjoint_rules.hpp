#ifndef STANLI_ADJOINT_RULES_HPP
#define STANLI_ADJOINT_RULES_HPP

#include <stanli/optable.hpp>
#include <stanli/std_normal_lcdf.hpp>

#include <stan/math.hpp>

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
  if (std::fabs(vd) < std::numeric_limits<double>::min() && va > 0.0 &&
      va < 1.0 && std::isfinite(vb)) {
    const double p = std::pow(va, vb - 1.0);
    const double bp = vb * p;
    adj_a += std::isfinite(bp) ? t * bp : (t * p) * vb;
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
  adj_a = std::isnan(x) ? std::numeric_limits<double>::quiet_NaN()
          : x > 0.0     ? adj_a + t
          : x < 0.0     ? adj_a - t
                        : adj_a;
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
  double max_abs = 0.0;
  bool all_finite = true;
  for (int64_t k = 0; k < n; ++k) {
    const double v = out_adj[k * stride];
    if (!std::isfinite(v)) {
      all_finite = false;
      break;
    }
    const double a = std::fabs(v);
    if (a > max_abs) max_abs = a;
  }
  if (!all_finite || max_abs == 0.0) {
    double s = out_adj[0];
    for (int64_t k = 1; k < n; ++k) s += out_adj[k * stride];
    for (int64_t k = 0; k < n; ++k)
      in_adj[k * stride] += out_adj[k * stride] - s * std::exp(out[k * stride]);
    return;
  }
  int exp = 0;
  (void)std::frexp(max_abs, &exp);
  const double split = exp > -512 ? std::ldexp(1.0, exp - 512) : 0.0;
  double big_sum = 0.0;
  double big_comp = 0.0;
  double small_sum = 0.0;
  double small_comp = 0.0;
  auto neumaier_add = [](double& sum, double& comp, double v) {
    const double t = sum + v;
    if (std::fabs(sum) >= std::fabs(v))
      comp += (sum - t) + v;
    else
      comp += (v - t) + sum;
    sum = t;
  };
  for (int64_t k = 0; k < n; ++k) {
    const double raw = out_adj[k * stride];
    if (std::fabs(raw) >= split) {
      neumaier_add(big_sum, big_comp, std::ldexp(raw, -exp));
    } else {
      neumaier_add(small_sum, small_comp, raw);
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

// Shifted log(I_0(z)) - z for z >= 7.75, matching Stan Math's
// log_modified_bessel_first_kind(0, z) polynomial coefficients without adding
// and subtracting z (avoiding catastrophic cancellation for large z).
inline double log_bessel_i0_minus_z(double z) {
  const double inv_z = 1.0 / z;
  double p = 0.0;
  if (z < 500.0) {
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
    p = P[21];
    for (int i = 20; i >= 0; --i) p = p * inv_z + P[i];
  } else {
    static constexpr double P[5] = {
        3.98942280401432905e-01, 4.98677850491434560e-02,
        2.80506308916506102e-02, 2.92179096853915176e-02,
        4.53371208762579442e-02};
    p = P[4];
    for (int i = 3; i >= 0; --i) p = p * inv_z + P[i];
  }
  return std::log(p) - 0.5 * std::log(z);
}

// 1 - d/dz log(I_0(z)) = 1 - I_1(z)/I_0(z) for z >= 0, evaluated directly
// from Stan Math's asymptotic polynomial for z >= 7.75 to avoid cancellation
// in log(I_1(z)) - log(I_0(z)) and in 1 - I_1(z)/I_0(z).
inline double one_minus_log_bessel_i0_deriv(double z) {
  if (z == 0.0) return 1.0;
  if (z < 7.75) {
    return 1.0 - std::exp(stan::math::log_modified_bessel_first_kind(1.0, z) -
                          stan::math::log_modified_bessel_first_kind(0.0, z));
  }
  const double inv_z = 1.0 / z;
  double p = 0.0;
  double dp = 0.0;
  if (z < 500.0) {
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
    p = P[21];
    dp = 21.0 * P[21];
    for (int i = 20; i >= 1; --i) {
      p = p * inv_z + P[i];
      dp = dp * inv_z + static_cast<double>(i) * P[i];
    }
    p = p * inv_z + P[0];
  } else {
    static constexpr double P[5] = {
        3.98942280401432905e-01, 4.98677850491434560e-02,
        2.80506308916506102e-02, 2.92179096853915176e-02,
        4.53371208762579442e-02};
    p = P[4];
    dp = 4.0 * P[4];
    for (int i = 3; i >= 1; --i) {
      p = p * inv_z + P[i];
      dp = dp * inv_z + static_cast<double>(i) * P[i];
    }
    p = p * inv_z + P[0];
  }
  return 0.5 * inv_z + (inv_z * inv_z) * (dp / p);
}

// d/dz log(I_0(z)) = I_1(z)/I_0(z) for z >= 0.
inline double log_bessel_i0_deriv(double z) {
  if (z == 0.0) return 0.0;
  if (z < 7.75) {
    return std::exp(stan::math::log_modified_bessel_first_kind(1.0, z) -
                    stan::math::log_modified_bessel_first_kind(0.0, z));
  }
  return 1.0 - one_minus_log_bessel_i0_deriv(z);
}

inline void lse2_rule(double t, double va, double vb, double& adj_a,
                      double& adj_b) {
  adj_a += t * stan::math::inv_logit(va - vb);
  adj_b += t * stan::math::inv_logit(vb - va);
}

// Match rev/fun/log_diff_exp.hpp exactly. Besides being stable when the
// arguments are close, expm1 has observably different rounding from
// spelling either denominator with exp.
inline void log_diff_exp_rule(double t, double va, double vb, double& adj_a,
                              double& adj_b) {
  adj_a -= t / stan::math::expm1(vb - va);
  adj_b -= t / stan::math::expm1(va - vb);
}

inline void lmultiply_rule(double t, double va, double vb, double& adj_a,
                           double& adj_b) {
  adj_a += t * std::log(vb);
  adj_b += t * va / vb;
}

// rev/fun/log_mix.hpp: partials through the helper, with the arms swapped
// when lambda1 <= lambda2 so the exponential cannot overflow. Transcribed
// rather than reused because log_mix's partials live in the rev overload,
// which rvar cannot select.
inline void log_mix_rule(double t, double va, double vb, double vc,
                         double& adj_a, double& adj_b, double& adj_c) {
  double theta_d = va;
  const double lam1 = vb, lam2 = vc;
  double one_m_exp, one_m_t_prod, one_d;
  auto helper = [&](double th, double la, double lb) {
    const double e = std::exp(lb - la);
    one_m_exp = 1.0 - e;
    const double one_m_t = 1.0 - th;
    one_m_t_prod = one_m_t * e;
    one_d = 1.0 / (th + one_m_t_prod);
  };
  if (lam1 > lam2) {
    helper(theta_d, lam1, lam2);
  } else {
    helper(1.0 - theta_d, lam2, lam1);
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

template <int Opcode>
struct UnaryRule;

#define STANLI_DEFINE_UNARY_RULE(code, name, VAL, DELTA, TOPOLOGY)           \
  template <>                                                                \
  struct UnaryRule<code> {                                                   \
    static constexpr UnaryTopology topology = TOPOLOGY;                      \
    static double value(double x) { return (VAL); }                          \
    static double delta(double x, double y, double seed) { return (DELTA); } \
  };
STANLI_SCALAR_UNARY_LIST(STANLI_DEFINE_UNARY_RULE)
STANLI_INTERNAL_UNARY_LIST(STANLI_DEFINE_UNARY_RULE)
#undef STANLI_DEFINE_UNARY_RULE

// The values that a register-program unary's pullback reads: its argument x,
// its value y, or both. The program keeps the same ones (kProgramSaveA and
// kProgramSaveOut in STANLI_PROGRAM_CODE_LIST, program.hpp).
inline constexpr int kUnaryReadsX = 1;
inline constexpr int kUnaryReadsY = 2;
inline constexpr int kUnaryReadsXY = 3;

#define STANLI_NATIVE_PULLBACK(op)                    \
  if (unary_has_pullback(UnaryRule<op>::topology, x)) \
  acc += UnaryRule<op>::delta(x, y, seed)

#define STANLI_PROGRAM_CORE_UNARY_LIST(X)                                     \
  X(EXP, exp, kUnaryReadsY, acc += seed * y)                                  \
  X(LOG, log, kUnaryReadsX, acc += seed / x)                                  \
  X(SQRT, sqrt, kUnaryReadsY, if (y != 0.0) acc += seed / (2.0 * y))          \
  X(SQUARE, square, kUnaryReadsX, acc += seed * 2.0 * x)                      \
  X(INV, inv, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_INV))                   \
  X(FABS, fabs, kUnaryReadsX, fabs_rule(seed, x, acc))                        \
  X(INV_LOGIT, inv_logit, kUnaryReadsXY, acc += seed * logistic_slope(x, y))  \
  X(LOG1M, log1m, kUnaryReadsX, acc += seed / (x - 1.0))                      \
  X(LOG1P_EXP, log1p_exp, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_LOG1P_EXP)) \
  X(TANH, tanh, kUnaryReadsX, {                                               \
    const double ch = std::cosh(x);                                           \
    acc += seed / (ch * ch);                                                  \
  })

#define STANLI_PROGRAM_NATIVE_UNARY_LIST(X)                                   \
  X(ERFC, erfc, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_ERFC))                \
  X(LOG1P, log1p, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_LOG1P))             \
  X(LOG1M_EXP, log1m_exp, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_LOG1M_EXP)) \
  X(INV_SQUARE, inv_square, kUnaryReadsX, STANLI_NATIVE_PULLBACK(OP_INV_SQUARE))

#define STANLI_PROGRAM_UNARY_LIST(X) \
  STANLI_PROGRAM_CORE_UNARY_LIST(X)  \
  STANLI_PROGRAM_NATIVE_UNARY_LIST(X)

#define STANLI_UNARY_PULLBACK(reads, pullback, seed_value, x_value, y_value, \
                              accumulator)                                   \
  {                                                                          \
    const double seed = (seed_value);                                        \
    [[maybe_unused]] const double x =                                        \
        (reads) != kUnaryReadsY ? (x_value)                                  \
                                : std::numeric_limits<double>::quiet_NaN();  \
    [[maybe_unused]] const double y =                                        \
        (reads) != kUnaryReadsX ? (y_value)                                  \
                                : std::numeric_limits<double>::quiet_NaN();  \
    double& acc = (accumulator);                                             \
    pullback;                                                                \
  }

}  // namespace stanli

#endif
