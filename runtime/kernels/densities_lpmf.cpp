// The integer-outcome densities: the hand-written lpmfs, the ones
// generated from STANLI_INT_DENSITY_LIST, the binomials with their two
// int groups (lpmf and cdf alike), and beta_binomial.
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"
#include <stanli/density_layout.hpp>

#include <boost/math/special_functions/log1p.hpp>

namespace stanli {
namespace dens {

STANLI_LPMF_FWD(poisson_log_recorded_fwd, poisson_log_lpmf, 1)
STANLI_LPMF_FWD(poisson_recorded_fwd, poisson_lpmf, 1)
#undef STANLI_LPMF_FWD

// Stan Math's neg_binomial_2_lpmf with three changes where its formula
// loses bits for large n:
//  - for mu > phi, n * log(mu) - n * log(mu + phi) becomes
//    -n * log1p(phi / mu);
//  - the mu partial n / mu - (n + phi) / (mu + phi) becomes
//    (n - mu) / mu * phi / (mu + phi), which does not cancel;
//  - binomial_coefficient_log(n + phi - 1, n) becomes
//    -lbeta(phi, n + 1) - log(n + phi). The old form gets phi back as
//    (n + phi - 1) - n + 1, which rounds it to the ULP of n. At n = 0 the
//    coefficient is exactly 0, as Stan Math has it: the new form would
//    leave about one ULP of log(phi) there.
// When propto drops the location term the remaining -n * log(mu + phi)
// stays as Stan Math has it.
template <bool propto, typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lpmf(
    const T_n& n, const T_location& mu, const T_precision& phi) {
  using stan::math::as_array_or_scalar;
  using stan::math::as_column_vector_or_scalar;
  using stan::math::digamma;
  using stan::math::include_summand;
  using stan::math::lbeta;
  using stan::math::log1p;
  using stan::math::select;
  using stan::math::sum;
  using stan::math::value_of;
  using std::log;
  using T_partials_return =
      stan::partials_return_t<T_n, T_location, T_precision>;
  static constexpr const char* function = "neg_binomial_2_lpmf";
  stan::math::check_consistent_sizes(function, "Failures variable", n,
                                     "Location parameter", mu,
                                     "Precision parameter", phi);
  stan::ref_type_t<T_n> n_ref = n;
  stan::ref_type_t<T_location> mu_ref = mu;
  stan::ref_type_t<T_precision> phi_ref = phi;
  stan::math::check_nonnegative(function, "Failures variable", n_ref);
  stan::math::check_positive_finite(function, "Location parameter", mu_ref);
  stan::math::check_positive_finite(function, "Precision parameter", phi_ref);
  if (stan::math::size_zero(n, mu, phi)) return 0.0;
  constexpr bool include_precision =
      include_summand<propto, T_precision>::value;
  constexpr bool include_location = include_summand<propto, T_location>::value;
  if constexpr (!include_precision && !include_location) return 0.0;

  T_partials_return logp(0.0);
  auto ops_partials = stan::math::make_partials_propagator(mu_ref, phi_ref);
  auto n_vec = as_array_or_scalar(as_column_vector_or_scalar(n_ref));
  auto mu_vec = as_array_or_scalar(as_column_vector_or_scalar(mu_ref));
  auto phi_vec = as_array_or_scalar(as_column_vector_or_scalar(phi_ref));
  decltype(auto) mu_val = value_of(mu_vec);
  decltype(auto) phi_val = value_of(phi_vec);
  auto mu_plus_phi = mu_val + phi_val;
  auto log_mu_plus_phi = log(mu_plus_phi);
  auto n_plus_phi = value_of(n_vec) + phi_val;
  auto phi_term = -phi_val * log1p(mu_val / phi_val);
  auto choose_term =
      select(value_of(n_vec) == 0, 0.0,
             -lbeta(phi_val, value_of(n_vec) + 1.0) - log(n_plus_phi));
  if constexpr (include_location) {
    auto n_term = select(
        value_of(n_vec) == 0, 0.0,
        value_of(n_vec) * select(mu_val > phi_val, -log1p(phi_val / mu_val),
                                 log(mu_val) - log_mu_plus_phi));
    if constexpr (include_precision) {
      logp += sum(choose_term + n_term + phi_term);
    } else {
      logp += sum(n_term + phi_term);
    }
  } else {
    logp += sum(
        choose_term + phi_term -
        select(value_of(n_vec) == 0, 0.0, value_of(n_vec) * log_mu_plus_phi));
  }
  if constexpr (stan::is_autodiff_v<T_location>) {
    stan::math::partials<0>(ops_partials) =
        (value_of(n_vec) - mu_val) / mu_val * (phi_val / mu_plus_phi);
  }
  if constexpr (stan::is_autodiff_v<T_precision>) {
    auto log_term = select(mu_val < phi_val, log1p(-mu_val / mu_plus_phi),
                           log(phi_val) - log_mu_plus_phi);
    auto dphi =
        stan::math::eval((mu_val - value_of(n_vec)) / mu_plus_phi + log_term -
                         digamma(phi_val) + digamma(n_plus_phi));
    // At n = 0 the digammas cancel and the rest is log1p(-x) + x with
    // x = mu / (mu + phi), which cancels. log1pmx forms it without
    // cancelling up to x = 0.75 (mu < 3 phi): measured against 80 digits, at
    // most 11 ULP there against up to 9e15 before. Above that the rounding
    // of x near 1 dominates, and the old form is the closer one.
    const auto zero_count_dphi = [](double n_i, double mu_i, double phi_i,
                                    double d) {
      return n_i == 0 && mu_i < 3.0 * phi_i
                 ? boost::math::log1pmx(-(mu_i / (mu_i + phi_i)))
                 : d;
    };
    if constexpr (std::is_arithmetic_v<std::decay_t<decltype(dphi)>>) {
      dphi = zero_count_dphi(value_of(n_vec), mu_val, phi_val, dphi);
    } else {
      const stan::scalar_seq_view<decltype(n_ref)> n_s(n_ref);
      const stan::scalar_seq_view<decltype(mu_ref)> mu_s(mu_ref);
      const stan::scalar_seq_view<decltype(phi_ref)> phi_s(phi_ref);
      for (Eigen::Index i = 0; i < dphi.size(); ++i)
        dphi(i) = zero_count_dphi(n_s[i], value_of(mu_s[i]), value_of(phi_s[i]),
                                  dphi(i));
    }
    stan::math::partials<1>(ops_partials) = dphi;
  }
  return ops_partials.build(logp);
}

void neg_binomial_2_fwd(KernelCtx& ctx) {
  if (density_mode(ctx).elementwise) {
    density_fwd_elt<2, 3>(
        ctx,
        [&](int64_t n, const auto&... a) {
          return neg_binomial_2_lpmf<true>(ctx.idata[n], a...);
        },
        [&](int64_t n, const auto&... a) {
          return neg_binomial_2_lpmf<false>(ctx.idata[n], a...);
        });
    return;
  }
  Eigen::Map<const Eigen::VectorXi> y(ctx.idata,
                                      static_cast<Eigen::Index>(ctx.n_idata));
  density_fwd_v<2, 3>(
      ctx, [&](const auto&... a) { return neg_binomial_2_lpmf<true>(y, a...); },
      [&](const auto&... a) { return neg_binomial_2_lpmf<false>(y, a...); });
}

namespace {

// The generic density recorder is valuable for distributions with several
// arguments and complicated partials. Bernoulli's only real argument has a
// closed-form partial, though, and these kernels commonly appear hundreds of
// times in a graph. Keep Stan Math responsible for the values of bernoulli;
// bernoulli_logit is written out here, with Stan Math's checks and its
// formulas for |z| <= 20. All of them write the one partial column directly
// into density_bwd<1>'s existing scratch layout.
inline bool bernoulli_arg_active(const KernelCtx& ctx) {
  return density_mode(ctx).is_active(0);
}

inline bool bernoulli_drop_propto(const KernelCtx& ctx) {
  constexpr bool has_propto = (3 & STANLI_DENSITY_PROPTO) != 0;
  return has_propto && density_mode(ctx).propto && !bernoulli_arg_active(ctx);
}

double bernoulli_value(int y, double theta, bool drop) {
  return drop ? stan::math::bernoulli_lpmf<true>(y, theta)
              : stan::math::bernoulli_lpmf<false>(y, theta);
}

inline double bernoulli_partial(int y, double theta) {
  return y == 1 ? stan::math::inv(theta) : stan::math::inv(theta - 1.0);
}

// bernoulli_logit with z = (2y - 1) * theta: the value log(inv_logit(z)) and
// the partial (2y - 1) * inv_logit(-z), from exp(-z). For |z| <= 20 these are
// Stan Math's formulas. Stan Math then drops log1p(exp(z)) below z = -20,
// takes the partial as the sign there and as (2y - 1) * exp(-z) above 20,
// which is up to 1e7 ULP off. Here z < -20 takes z - log1p(1 / exp(-z)) and
// (2y - 1) / (1 + 1 / exp(-z)), and z > 20 keeps the formulas of the middle:
// neither overflows or cancels for any z, and infinities give Stan Math's
// values.
constexpr double kBernoulliLogitTail = -20.0;

inline double bernoulli_logit_term(double z, double exp_m_z) {
  return z < kBernoulliLogitTail ? z - stan::math::log1p(1.0 / exp_m_z)
                                 : -stan::math::log1p(exp_m_z);
}

inline double bernoulli_logit_partial(int y, double theta) {
  const double sign = 2.0 * y - 1.0;
  const double z = sign * theta;
  const double exp_m_z = std::exp(-z);
  if (z < kBernoulliLogitTail) return sign / (1.0 + 1.0 / exp_m_z);
  return sign * exp_m_z / (exp_m_z + 1.0);
}

// bernoulli_logit_lpmf of outcomes y[0..n) and one theta, the terms added
// pairwise, with Stan Math's checks in Stan Math's order.
double bernoulli_logit_value(const int* y, int64_t n, double theta, bool drop) {
  static constexpr const char* function = "bernoulli_logit_lpmf";
  if (n == 0) return 0.0;
  if (n == 1) {
    stan::math::check_bounded(function, "n", y[0], 0, 1);
  } else {
    const Eigen::Map<const Eigen::VectorXi> y_vec(y, n);
    stan::math::check_bounded(function, "n", y_vec, 0, 1);
  }
  stan::math::check_not_nan(function, "Logit transformed probability parameter",
                            theta);
  if (drop) return 0.0;
  // One term as it is: pairwise_sum starts from +0.0, which turns -0.0 into
  // +0.0.
  if (n == 1) {
    const double z = (2.0 * y[0] - 1.0) * theta;
    return bernoulli_logit_term(z, std::exp(-z));
  }
  // z is theta or -theta, so the terms take two values.
  const double term_of[2] = {bernoulli_logit_term(-theta, std::exp(theta)),
                             bernoulli_logit_term(theta, std::exp(-theta))};
  return pairwise_sum(0, n, [&](int64_t i) { return term_of[y[i]]; });
}

// The same over arrays, for the vector shapes: f receives the per-element
// terms and then the partials, as Eigen expressions of z = sign * theta and
// exp(-z). Eigen's packet exp keeps the terms of |z| <= 20 Stan Math's bit for
// bit. The expressions hold temporaries, so they are only valid inside f.
// Eigen's select forms both of its arms for every element, so the tail's arm
// is left out when no z is in the tail.
template <typename S, typename Z, typename E, typename F>
void with_bernoulli_logit_terms(const S& signs, const Z& z, const E& exp_m_z,
                                F&& f) {
  constexpr double cutoff = kBernoulliLogitTail;
  if (!(z < cutoff).any()) {
    f(-stan::math::log1p(exp_m_z),
      stan::math::promote_scalar<double>(signs * exp_m_z / (exp_m_z + 1)));
    return;
  }
  f((z < cutoff)
        .select(z - stan::math::log1p(exp_m_z.inverse()),
                -stan::math::log1p(exp_m_z)),
    (z < cutoff)
        .select(
            stan::math::promote_scalar<double>(signs / (exp_m_z.inverse() + 1)),
            stan::math::promote_scalar<double>(signs * exp_m_z /
                                               (exp_m_z + 1))));
}

// The vector shapes need Eigen's packet exp to stay bitwise with Stan Math's
// terms and partials. Summed is one lp over a vector theta, whose terms are
// added pairwise: Stan Math adds them in one running sum. Its one
// partial column is exactly the size of z, so that scratch holds z first and
// the finished partials after, which removes both the z allocation and the
// recorder edge. The elementwise form leaves the reduction off: out[i] is
// element i's lp, and theta may be one value for every element. Calling Stan
// Math once per element costs about four times as much, and a partitioned
// width-W lane presents thousands of elements at once.
template <bool Summed>
void bernoulli_logit_array_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "bernoulli_logit_lpmf";
  const Desc& theta = ctx.in[0];
  const Eigen::Index n =
      static_cast<Eigen::Index>(Summed ? ctx.n_idata : ctx.out.len);
  const Eigen::Map<const Eigen::VectorXi> y(ctx.idata, n);
  Eigen::ArrayXd broadcast;
  if constexpr (Summed) {
    const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
    stan::math::check_consistent_sizes(function, "Random variable", y,
                                       "Probability parameter", theta_vec);
    std::fill_n(ctx.scratch, static_cast<size_t>(theta.len + 1), 0.0);
    if (stan::math::size_zero(y, theta_vec)) {
      ctx.out.data[0] = 0.0;
      return;
    }
  } else {
    std::fill_n(ctx.scratch, static_cast<size_t>(2 * n), 0.0);
  }
  stan::math::check_bounded(function, "n", y, 0, 1);
  if (!Summed && theta.len == 1) broadcast.setConstant(n, theta.data[0]);
  const Eigen::Map<const Eigen::ArrayXd> theta_val(
      !Summed && theta.len == 1 ? broadcast.data() : theta.data, n);
  stan::math::check_not_nan(function, "Logit transformed probability parameter",
                            theta_val);
  if (bernoulli_drop_propto(ctx)) {
    Eigen::Map<Eigen::ArrayXd>(ctx.out.data, Summed ? 1 : n).setZero();
    return;
  }

  const auto& n_col = stan::math::as_column_vector_or_scalar(y);
  const auto& n_double = stan::math::value_of_rec(n_col);
  const auto signs = 2 * stan::math::as_array_or_scalar(n_double) - 1;
  const bool active = bernoulli_arg_active(ctx);
  if constexpr (Summed) {
    Eigen::Map<Eigen::ArrayXd> z(ctx.scratch, n);
    z = signs * theta_val;
    // exp(-z) and then the terms, in memory kept between calls. exp(-z) is
    // aligned as an Eigen array is, so its packets are Stan Math's.
    thread_local std::vector<double> work;
    const Eigen::Index stride = (n + 7) & ~Eigen::Index{7};
    if (static_cast<Eigen::Index>(work.size()) < 2 * stride + 8)
      work.resize(static_cast<size_t>(2 * stride + 8));
    double* buf = work.data();
    while (reinterpret_cast<std::uintptr_t>(buf) % 64 != 0) ++buf;
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned64> exp_m_z(buf, n);
    exp_m_z = stan::math::exp(-z);
    with_bernoulli_logit_terms(signs, z, exp_m_z,
                               [&](const auto& terms, const auto& partials) {
                                 Eigen::Map<Eigen::ArrayXd> t(buf + stride, n);
                                 t = terms;
                                 ctx.out.data[0] = pairwise_sum(t.data(), n);
                                 if (active)
                                   z = partials;
                                 else
                                   z.setZero();
                               });
    if (active) ctx.scratch[n] = 1.0;
  } else {
    const Eigen::ArrayXd z = signs * theta_val;
    const Eigen::ArrayXd exp_m_z = stan::math::exp(-z);
    with_bernoulli_logit_terms(
        signs, z, exp_m_z, [&](const auto& terms, const auto& partials) {
          Eigen::Map<Eigen::ArrayXd>(ctx.out.data, n) = terms;
          if (!active) return;
          Eigen::Map<Eigen::ArrayXd>(ctx.scratch, n) = partials;
          Eigen::Map<Eigen::ArrayXd>(ctx.scratch + n, n).setConstant(1.0);
        });
  }
}

// Stan Math adds the terms of a vector theta in one running sum. Add them
// pairwise instead: a merged loop of scalar calls presents thousands at once.
// The terms are stored in `terms` (theta.len values) first: adding stored
// values pairwise is faster than forming each term inside the recursion.
double bernoulli_vector_value(const Eigen::Map<const Eigen::VectorXi>& y,
                              const Desc& theta, bool drop, double* terms) {
  static constexpr const char* function = "bernoulli_lpmf";
  const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
  stan::math::check_consistent_sizes(function, "Random variable", y,
                                     "Probability parameter", theta_vec);
  stan::math::check_bounded(function, "n", y, 0, 1);
  stan::math::check_bounded(function, "Probability parameter", theta_vec, 0.0,
                            1.0);
  if (drop || y.size() == 0) return 0.0;
  for (int64_t i = 0; i < theta.len; ++i)
    terms[i] =
        y[i] == 1 ? std::log(theta.data[i]) : stan::math::log1m(theta.data[i]);
  return pairwise_sum(terms, theta.len);
}

// bernoulli_lpmf summed: Stan Math's call up to kPairwiseBlock terms.
double bernoulli_summed_value(const Eigen::Map<const Eigen::VectorXi>& y,
                              const Desc& theta, bool drop, double* terms) {
  if (theta.len > kPairwiseBlock)
    return bernoulli_vector_value(y, theta, drop, terms);
  if (theta.len == 1)
    return drop ? stan::math::bernoulli_lpmf<true>(y, theta.data[0])
                : stan::math::bernoulli_lpmf<false>(y, theta.data[0]);
  const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
  return drop ? stan::math::bernoulli_lpmf<true>(y, theta_vec)
              : stan::math::bernoulli_lpmf<false>(y, theta_vec);
}

// bernoulli_logit_lpmf summed with one theta, or none for no outcomes.
double bernoulli_logit_summed_value(const Eigen::Map<const Eigen::VectorXi>& y,
                                    const Desc& theta, bool drop) {
  if (theta.len == 1)
    return bernoulli_logit_value(y.data(), y.size(), theta.data[0], drop);
  const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
  stan::math::check_consistent_sizes("bernoulli_logit_lpmf", "Random variable",
                                     y, "Probability parameter", theta_vec);
  return 0.0;
}

template <bool Logit>
void bernoulli_native_fwd(KernelCtx& ctx) {
  const bool active = bernoulli_arg_active(ctx);
  const bool drop = bernoulli_drop_propto(ctx);
  const Desc& theta = ctx.in[0];

  if (density_mode(ctx).elementwise) {
    const int64_t n = ctx.out.len;
    std::fill_n(ctx.scratch, static_cast<size_t>(2 * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
      const double theta_i = theta.data[theta.len == 1 ? 0 : i];
      if constexpr (Logit)
        ctx.out.data[i] =
            bernoulli_logit_value(ctx.idata + i, 1, theta_i, drop);
      else
        ctx.out.data[i] = bernoulli_value(ctx.idata[i], theta_i, drop);
      if (active) {
        ctx.scratch[i] = Logit ? bernoulli_logit_partial(ctx.idata[i], theta_i)
                               : bernoulli_partial(ctx.idata[i], theta_i);
        ctx.scratch[n + i] = 1.0;
      }
    }
    return;
  }

  const Eigen::Map<const Eigen::VectorXi> y(
      ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
  if constexpr (Logit)
    ctx.out.data[0] = bernoulli_logit_summed_value(y, theta, drop);
  else
    ctx.out.data[0] = bernoulli_summed_value(y, theta, drop, ctx.scratch);
  std::fill_n(ctx.scratch, static_cast<size_t>(theta.len + 1), 0.0);

  // Both functions return a literal zero before constructing their partials
  // edge for an empty input. Preserve that disconnected topology: multiplying
  // an empty density by an infinite downstream adjoint must not form inf * 0.
  if (!active || drop || ctx.n_idata == 0 || theta.len == 0) return;
  ctx.scratch[theta.len] = 1.0;

  if (theta.len == 1) {
    if constexpr (Logit) {
      const double partial_of[2] = {bernoulli_logit_partial(0, theta.data[0]),
                                    bernoulli_logit_partial(1, theta.data[0])};
      double partial = 0.0;
      add_sum(partial, ctx.n_idata,
              [&](int64_t i) { return partial_of[ctx.idata[i]]; });
      ctx.scratch[0] = partial;
    } else {
      int64_t successes = 0;
      for (int64_t i = 0; i < ctx.n_idata; ++i) successes += ctx.idata[i];
      if (successes == ctx.n_idata) {
        ctx.scratch[0] = static_cast<double>(ctx.n_idata) / theta.data[0];
      } else if (successes == 0) {
        ctx.scratch[0] =
            static_cast<double>(ctx.n_idata) / (theta.data[0] - 1.0);
      } else {
        ctx.scratch[0] =
            static_cast<double>(successes) * stan::math::inv(theta.data[0]);
        ctx.scratch[0] += static_cast<double>(ctx.n_idata - successes) *
                          stan::math::inv(theta.data[0] - 1.0);
      }
    }
    return;
  }

  for (int64_t i = 0; i < theta.len; ++i)
    ctx.scratch[i] = Logit
                         ? bernoulli_logit_partial(ctx.idata[i], theta.data[i])
                         : bernoulli_partial(ctx.idata[i], theta.data[i]);
}

}  // namespace

// Stan Math's vector poisson_log_lpmf forms sum(n * alpha) - sum(exp(alpha)),
// two sums that can cancel to a much smaller lp. With a vector of log rates,
// form each observation's term first and add the terms pairwise. The checks
// and the partials are Stan Math's.
void poisson_log_fwd(KernelCtx& ctx) {
  const Desc& alpha = ctx.in[0];
  const DensityMode mode = density_mode(ctx);
  const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);
  if (mode.elementwise) {
    if (!mode.propto && norm != nullptr) {
      static constexpr const char* function = "poisson_log_lpmf";
      const int64_t N = ctx.out.len;
      const bool one_a = alpha.len == 1;
      const bool act = mode.is_active(0);
      std::fill_n(ctx.scratch, static_cast<size_t>(2 * N), 0.0);
      for (int64_t i = 0; i < N; ++i) {
        const double a = alpha.data[one_a ? 0 : i];
        stan::math::check_not_nan(function, "Log rate parameter", a);
        const int ni = ctx.idata[i];
        if (a == stan::math::INFTY ||
            (a == stan::math::NEGATIVE_INFTY && ni != 0)) {
          ctx.out.data[i] = stan::math::LOG_ZERO;
          continue;
        }
        const double exp_a = std::exp(a);
        double logp = ni * a;
        logp -= exp_a;
        logp -= norm->per_elem[static_cast<size_t>(i)];
        ctx.out.data[i] = logp;
        if (act) {
          ctx.scratch[i] = ni - exp_a;
          ctx.scratch[N + i] = 1.0;
        }
      }
      return;
    }
    poisson_log_recorded_fwd(ctx);
    return;
  }
  if (alpha.len == 1) {
    if (!mode.propto && norm != nullptr) {
      static constexpr const char* function = "poisson_log_lpmf";
      if (ctx.n_idata == 1) {
        const double a = alpha.data[0];
        stan::math::check_not_nan(function, "Log rate parameter", a);
        ctx.scratch[0] = 0.0;
        ctx.scratch[1] = 0.0;
        const int n0 = ctx.idata[0];
        if (a == stan::math::INFTY ||
            (a == stan::math::NEGATIVE_INFTY && n0 != 0)) {
          ctx.out.data[0] = stan::math::LOG_ZERO;
          return;
        }
        const double exp_a = std::exp(a);
        double logp = n0 * a;
        logp -= exp_a;
        logp -= norm->per_elem[0];
        ctx.out.data[0] = logp;
        if (mode.is_active(0)) {
          ctx.scratch[0] = n0 - exp_a;
          ctx.scratch[1] = 1.0;
        }
        return;
      }
      const Eigen::Map<const Eigen::VectorXi> n(
          ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
      sink s = sink_for_args(ctx, 1);
      {
        sink_scope active(s);
        record_probability_call([&] {
          return stan::math::poisson_log_lpmf<true>(n, rvar(alpha.data[0]));
        });
      }
      double val = s.value;
      if (val != stan::math::LOG_ZERO && ctx.n_idata > 0) val -= norm->sum;
      ctx.out.data[0] = val;
      if (!mode.is_active(0)) {
        ctx.scratch[0] = 0.0;
        ctx.scratch[1] = 0.0;
      }
      return;
    }
    poisson_log_recorded_fwd(ctx);
    return;
  }
  static constexpr const char* function = "poisson_log_lpmf";
  const Eigen::Map<const Eigen::VectorXi> n(
      ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
  const Eigen::Map<const Eigen::ArrayXd> alpha_val(alpha.data, alpha.len);
  if (norm == nullptr) {
    stan::math::check_consistent_sizes(function, "Random variable", n,
                                       "Log rate parameter", alpha_val);
    stan::math::check_nonnegative(function, "Random variable", n);
  }
  stan::math::check_not_nan(function, "Log rate parameter", alpha_val);
  std::fill_n(ctx.scratch, static_cast<size_t>(alpha.len + 1), 0.0);
  ctx.out.data[0] = 0.0;
  const bool active = mode.is_active(0);
  if (alpha.len == 0 || (mode.propto && !active)) return;
  for (int64_t i = 0; i < alpha.len; ++i) {
    if (alpha.data[i] == stan::math::INFTY ||
        (alpha.data[i] == stan::math::NEGATIVE_INFTY && n[i] != 0)) {
      ctx.out.data[0] = stan::math::LOG_ZERO;
      return;
    }
  }
  const Eigen::ArrayXd exp_alpha = stan::math::exp(alpha_val);
  const bool use_fast_sum = !mode.propto && norm != nullptr && norm->fast_mode;
  for (int64_t i = 0; i < alpha.len; ++i) {
    double term = n[i] == 0 ? 0.0 : n[i] * alpha.data[i];
    term -= exp_alpha[i];
    if (!mode.propto && !use_fast_sum)
      term -= norm ? norm->per_elem[static_cast<size_t>(i)]
                   : stan::math::lgamma(n[i] + 1.0);
    ctx.scratch[i] = term;
  }
  double total = pairwise_sum(ctx.scratch, alpha.len);
  if (use_fast_sum) total -= norm->sum;
  ctx.out.data[0] = total;
  if (!active) {
    std::fill_n(ctx.scratch, static_cast<size_t>(alpha.len), 0.0);
    return;
  }
  Eigen::Map<Eigen::ArrayXd>(ctx.scratch, alpha.len) =
      n.array().cast<double>() - exp_alpha;
  ctx.scratch[alpha.len] = 1.0;
}

// poisson_lpmf with a vector of rates, in the same way: Stan Math adds
// sum(n * log(lambda)), sum(lambda) and sum(lgamma(n + 1)) separately.
void poisson_fwd(KernelCtx& ctx) {
  const Desc& lambda = ctx.in[0];
  const DensityMode mode = density_mode(ctx);
  const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);
  if (mode.elementwise) {
    if (!mode.propto && norm != nullptr) {
      static constexpr const char* function = "poisson_lpmf";
      const int64_t N = ctx.out.len;
      const bool one_l = lambda.len == 1;
      const bool act = mode.is_active(0);
      std::fill_n(ctx.scratch, static_cast<size_t>(2 * N), 0.0);
      for (int64_t i = 0; i < N; ++i) {
        const double lam = lambda.data[one_l ? 0 : i];
        stan::math::check_nonnegative(function, "Rate parameter", lam);
        const int ni = ctx.idata[i];
        if (std::isinf(lam) || (lam == 0.0 && ni != 0)) {
          ctx.out.data[i] = stan::math::LOG_ZERO;
          continue;
        }
        double logp = stan::math::multiply_log(ni, lam);
        logp -= lam;
        logp -= norm->per_elem[static_cast<size_t>(i)];
        ctx.out.data[i] = logp;
        if (act) {
          ctx.scratch[i] = ni / lam - 1.0;
          ctx.scratch[N + i] = 1.0;
        }
      }
      return;
    }
    poisson_recorded_fwd(ctx);
    return;
  }
  if (lambda.len == 1) {
    if (!mode.propto && norm != nullptr) {
      static constexpr const char* function = "poisson_lpmf";
      if (ctx.n_idata == 1) {
        const double lam = lambda.data[0];
        stan::math::check_nonnegative(function, "Rate parameter", lam);
        ctx.scratch[0] = 0.0;
        ctx.scratch[1] = 0.0;
        const int n0 = ctx.idata[0];
        if (std::isinf(lam) || (lam == 0.0 && n0 != 0)) {
          ctx.out.data[0] = stan::math::LOG_ZERO;
          return;
        }
        double logp = stan::math::multiply_log(n0, lam);
        logp -= lam;
        logp -= norm->per_elem[0];
        ctx.out.data[0] = logp;
        if (mode.is_active(0)) {
          ctx.scratch[0] = n0 / lam - 1.0;
          ctx.scratch[1] = 1.0;
        }
        return;
      }
      const Eigen::Map<const Eigen::VectorXi> n(
          ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
      sink s = sink_for_args(ctx, 1);
      {
        sink_scope active(s);
        record_probability_call([&] {
          return stan::math::poisson_lpmf<true>(n, rvar(lambda.data[0]));
        });
      }
      double val = s.value;
      if (val != stan::math::LOG_ZERO && ctx.n_idata > 0) val -= norm->sum;
      ctx.out.data[0] = val;
      if (!mode.is_active(0)) {
        ctx.scratch[0] = 0.0;
        ctx.scratch[1] = 0.0;
      }
      return;
    }
    poisson_recorded_fwd(ctx);
    return;
  }
  static constexpr const char* function = "poisson_lpmf";
  const Eigen::Map<const Eigen::VectorXi> n(
      ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
  const Eigen::Map<const Eigen::ArrayXd> lambda_val(lambda.data, lambda.len);
  if (norm == nullptr) {
    stan::math::check_consistent_sizes(function, "Random variable", n,
                                       "Rate parameter", lambda_val);
    stan::math::check_nonnegative(function, "Random variable", n);
  }
  stan::math::check_nonnegative(function, "Rate parameter", lambda_val);
  std::fill_n(ctx.scratch, static_cast<size_t>(lambda.len + 1), 0.0);
  ctx.out.data[0] = 0.0;
  const bool active = mode.is_active(0);
  if (lambda.len == 0 || (mode.propto && !active)) return;
  for (int64_t i = 0; i < lambda.len; ++i) {
    if (std::isinf(lambda.data[i]) || (lambda.data[i] == 0 && n[i] != 0)) {
      ctx.out.data[0] = stan::math::LOG_ZERO;
      return;
    }
  }
  const bool use_fast_sum = !mode.propto && norm != nullptr && norm->fast_mode;
  for (int64_t i = 0; i < lambda.len; ++i) {
    double term = stan::math::multiply_log(n[i], lambda.data[i]);
    term -= lambda.data[i];
    if (!mode.propto && !use_fast_sum)
      term -= norm ? norm->per_elem[static_cast<size_t>(i)]
                   : stan::math::lgamma(n[i] + 1.0);
    ctx.scratch[i] = term;
  }
  double total = pairwise_sum(ctx.scratch, lambda.len);
  if (use_fast_sum) total -= norm->sum;
  ctx.out.data[0] = total;
  if (!active) {
    std::fill_n(ctx.scratch, static_cast<size_t>(lambda.len), 0.0);
    return;
  }
  Eigen::Map<Eigen::ArrayXd>(ctx.scratch, lambda.len) =
      n.array().cast<double>() / lambda_val - 1.0;
  ctx.scratch[lambda.len] = 1.0;
}

void bernoulli_fwd(KernelCtx& ctx) { bernoulli_native_fwd<false>(ctx); }
void bernoulli_logit_fwd(KernelCtx& ctx) {
  if (!density_mode(ctx).elementwise && ctx.in[0].len > 1) {
    bernoulli_logit_array_fwd<true>(ctx);
    return;
  }
  if (density_mode(ctx).elementwise && ctx.out.len > 1) {
    bernoulli_logit_array_fwd<false>(ctx);
    return;
  }
  bernoulli_native_fwd<true>(ctx);
}

// The same shape, one line per distribution (STANLI_INT_DENSITY_LIST).
#define STANLI_DEFINE_INT_DENSITY(code, fn, nreal, tier) \
  STANLI_LPMF_FWD_T(fn##_fwd_gen, fn, nreal, tier)
STANLI_INT_DENSITY_LIST(STANLI_DEFINE_INT_DENSITY)
#undef STANLI_DEFINE_INT_DENSITY
#undef STANLI_LPMF_FWD_T

// Binomials carry two integer groups, outcomes then trials (IntGroups in
// density_layout.hpp). A language int scalar broadcasts; stan-math would
// reject a size-1 vector against a longer group.
[[gnu::always_inline]] inline IntGroups binomial_groups(const KernelCtx& ctx) {
  return int_groups(ctx.idata, ctx.n_idata, 2);
}
template <typename F>
void with_int_group(const IntGroup& g, F&& f) {
  if (g.scalar)
    f(g.values[0]);
  else
    f(Eigen::Map<const Eigen::VectorXi>(g.values, g.count));
}
// Element i's value and its one partial, walking stan-math's own branches,
// for len elements: each element is what the scalar op it replaces
// computed, without a tape. Survey_model presents 2,370 of them in one op,
// and at that width two things the summed form does once per call have to
// stay once per call: the argument checks, and the logs of a broadcast
// probability. Returns false, having written only zero values, when propto
// drops every term.
template <bool Logit>
bool binomial_terms(KernelCtx& ctx, int64_t len, double* values,
                    double* partials, bool skip_norm_in_loop = false) {
  static constexpr const char* function =
      Logit ? "binomial_logit_lpmf" : "binomial_lpmf";
  const IntGroups groups = binomial_groups(ctx);
  const IntGroup& g1 = groups.group[0];
  const IntGroup& g2 = groups.group[1];
  const Desc& theta = ctx.in[0];
  const DensityMode mode = density_mode(ctx);
  const bool active = mode.is_active(0);
  const bool propto = mode.propto;
  const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);
  if (norm == nullptr) {
    with_int_group(g1, [&](const auto& n) {
      with_int_group(g2, [&](const auto& trials) {
        stan::math::check_bounded(function, "Successes variable", n, 0, trials);
        stan::math::check_nonnegative(function, "Population size parameter",
                                      trials);
      });
    });
  }
  const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
  if constexpr (Logit) {
    stan::math::check_finite(function, "Probability parameter", theta_vec);
  } else {
    stan::math::check_bounded(function, "Probability parameter", theta_vec, 0.0,
                              1.0);
  }
  if (propto && !active) {
    std::fill_n(values, static_cast<size_t>(len), 0.0);
    return false;
  }
  const bool one_theta = theta.len == 1;
  double la = 0.0, lb = 0.0;
  const auto logs = [&](double t) {
    if constexpr (Logit) {
      la = stan::math::log_inv_logit(t);
      lb = stan::math::log1m_inv_logit(t);
    } else {
      la = std::log(t);
      lb = stan::math::log1m(t);
    }
  };
  if (one_theta) logs(theta.data[0]);
  for (int64_t i = 0; i < len; ++i) {
    const int n = g1.at(i);
    const int trials = g2.at(i);
    const double t = theta.data[one_theta ? 0 : i];
    double lp = 0.0, partial = 0.0;
    if constexpr (Logit) {
      if (!one_theta) logs(t);
      lp = n * la + (trials - n) * lb;
      if (!propto && !skip_norm_in_loop)
        lp += norm ? norm->per_elem[static_cast<size_t>(i)]
                   : stan::math::binomial_coefficient_log(trials, n);
      partial = n - trials * std::exp(la);
    } else {
      // Only the logs that the outcome uses.
      const auto log_t = [&] { return one_theta ? la : std::log(t); };
      const auto log1m_t = [&] {
        return one_theta ? lb : stan::math::log1m(t);
      };
      if (!propto && !skip_norm_in_loop)
        lp += norm ? norm->per_elem[static_cast<size_t>(i)]
                   : stan::math::binomial_coefficient_log(trials, n);
      if (trials != 0) {
        if (n == 0) {
          lp += trials * log1m_t();
          partial = -(trials / (1.0 - t));
        } else if (n == trials) {
          lp += n * log_t();
          partial = n / t;
        } else {
          lp += n * log_t() + (trials - n) * log1m_t();
          partial = n / t - (trials - n) / (1.0 - t);
        }
      }
    }
    values[i] = lp;
    if (active) partials[i] = partial;
  }
  return active;
}

template <bool Logit>
void binomial_elt_vector_fwd(KernelCtx& ctx) {
  const int64_t len = ctx.out.len;
  std::fill_n(ctx.scratch, static_cast<size_t>(2 * len), 0.0);
  if (binomial_terms<Logit>(ctx, len, ctx.out.data, ctx.scratch))
    std::fill_n(ctx.scratch + len, static_cast<size_t>(len), 1.0);
}

// The summed form with a vector probability. Stan Math adds the binomial
// coefficients and the other terms in separate sums, which cancel; here
// each element's value is formed first and the values are added pairwise.
// The partials are Stan Math's.
template <bool Logit>
void binomial_vector_fwd(KernelCtx& ctx) {
  static constexpr const char* function =
      Logit ? "binomial_logit_lpmf" : "binomial_lpmf";
  const IntGroups groups = binomial_groups(ctx);
  const Desc& theta = ctx.in[0];
  const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);
  if (norm == nullptr) {
    const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
    with_int_group(groups.group[0], [&](const auto& n) {
      with_int_group(groups.group[1], [&](const auto& trials) {
        stan::math::check_consistent_sizes(function, "Successes variable", n,
                                           "Population size parameter", trials,
                                           "Probability parameter", theta_vec);
      });
    });
  }
  const int64_t len = theta.len;
  std::fill_n(ctx.scratch, static_cast<size_t>(len + 1), 0.0);
  thread_local std::vector<double> values;  // kept between calls
  if (static_cast<int64_t>(values.size()) < len)
    values.resize(static_cast<size_t>(len));
  const bool use_fast_sum =
      !density_mode(ctx).propto && norm != nullptr && norm->fast_mode;
  const bool active =
      binomial_terms<Logit>(ctx, len, values.data(), ctx.scratch, use_fast_sum);
  double total = pairwise_sum(values.data(), len);
  if (use_fast_sum && len > 0) total += norm->sum;
  ctx.out.data[0] = total;
  if (active) ctx.scratch[len] = 1.0;
}

template <bool Logit>
void binomial_scalar_cached_fwd(KernelCtx& ctx, const IntGroups& groups,
                                const LpmfNormCache& norm) {
  static constexpr const char* function =
      Logit ? "binomial_logit_lpmf" : "binomial_lpmf";
  const IntGroup& g1 = groups.group[0];
  const IntGroup& g2 = groups.group[1];
  const DensityMode mode = density_mode(ctx);
  const double t = ctx.in[0].data[0];
  if constexpr (Logit) {
    stan::math::check_finite(function, "Probability parameter", t);
  } else {
    stan::math::check_bounded(function, "Probability parameter", t, 0.0, 1.0);
  }
  ctx.scratch[0] = 0.0;
  ctx.scratch[1] = 0.0;
  const int64_t len = std::max(g1.count, g2.count);
  if (len == 1) {
    const int n = g1.values[0];
    const int trials = g2.values[0];
    double lp = 0.0, partial = 0.0;
    if constexpr (Logit) {
      const double la = stan::math::log_inv_logit(t);
      const double lb = stan::math::log1m_inv_logit(t);
      lp = n * la + (trials - n) * lb + norm.per_elem[0];
      partial = n - trials * std::exp(la);
    } else {
      lp = norm.per_elem[0];
      if (trials != 0) {
        if (n == 0) {
          lp += trials * stan::math::log1m(t);
          partial = -(trials / (1.0 - t));
        } else if (n == trials) {
          lp += n * std::log(t);
          partial = n / t;
        } else {
          lp += n * std::log(t) + (trials - n) * stan::math::log1m(t);
          partial = n / t - (trials - n) / (1.0 - t);
        }
      }
    }
    ctx.out.data[0] = lp;
    if (mode.is_active(0)) {
      ctx.scratch[0] = partial;
      ctx.scratch[1] = 1.0;
    }
    return;
  }
  if constexpr (Logit) {
    sink s = sink_for_args(ctx, 1);
    {
      sink_scope active(s);
      with_int_group(g1, [&](const auto& n) {
        with_int_group(g2, [&](const auto& N) {
          record_probability_call([&] {
            return stan::math::binomial_logit_lpmf<true>(n, N, rvar(t));
          });
        });
      });
    }
    ctx.out.data[0] = s.value + norm.sum;
    if (!mode.is_active(0)) {
      ctx.scratch[0] = 0.0;
      ctx.scratch[1] = 0.0;
    }
  } else {
    const double log1m_t = stan::math::log1m(t);
    double logp = norm.sum;
    double sum_n = 0.0, sum_N = 0.0;
    for (int64_t i = 0; i < len; ++i) {
      const int ni = g1.at(i);
      const int Ni = g2.at(i);
      if (Ni != 0) {
        if (ni == 0) {
          logp += Ni * log1m_t;
        } else if (ni == Ni) {
          logp += ni * std::log(t);
        } else {
          logp += ni * std::log(t) + (Ni - ni) * log1m_t;
        }
      }
      sum_n += ni;
      sum_N += Ni;
    }
    ctx.out.data[0] = logp;
    if (mode.is_active(0)) {
      double partial = 0.0;
      if (sum_N != 0.0) {
        if (sum_n == 0.0)
          partial = -(sum_N / (1.0 - t));
        else if (sum_n == sum_N)
          partial = sum_n / t;
        else
          partial = sum_n / t - (sum_N - sum_n) / (1.0 - t);
      }
      ctx.scratch[0] = partial;
      ctx.scratch[1] = 1.0;
    }
  }
}

#define STANLI_BINOMIAL_FWD(fname, dist, logit)                        \
  void fname(KernelCtx& ctx) {                                         \
    const DensityMode mode = density_mode(ctx);                        \
    const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);   \
    if (mode.elementwise) {                                            \
      if (ctx.out.len > 1 || (!mode.propto && norm != nullptr)) {      \
        binomial_elt_vector_fwd<logit>(ctx);                           \
        return;                                                        \
      }                                                                \
      const IntGroups groups = binomial_groups(ctx);                   \
      const IntGroup& g1 = groups.group[0];                            \
      const IntGroup& g2 = groups.group[1];                            \
      density_fwd_elt<1, 3>(                                           \
          ctx,                                                         \
          [&](int64_t n, const auto& theta) {                          \
            return stan::math::dist<true>(g1.at(n), g2.at(n), theta);  \
          },                                                           \
          [&](int64_t n, const auto& theta) {                          \
            return stan::math::dist<false>(g1.at(n), g2.at(n), theta); \
          });                                                          \
      return;                                                          \
    }                                                                  \
    if (ctx.in[0].len > 1) {                                           \
      binomial_vector_fwd<logit>(ctx);                                 \
      return;                                                          \
    }                                                                  \
    const IntGroups groups = binomial_groups(ctx);                     \
    if (!mode.propto && norm != nullptr) {                             \
      binomial_scalar_cached_fwd<logit>(ctx, groups, *norm);           \
      return;                                                          \
    }                                                                  \
    with_int_group(groups.group[0], [&](const auto& n) {               \
      with_int_group(groups.group[1], [&](const auto& N) {             \
        density_fwd_v<1, 3>(                                           \
            ctx,                                                       \
            [&](const auto& theta) {                                   \
              return stan::math::dist<true>(n, N, theta);              \
            },                                                         \
            [&](const auto& theta) {                                   \
              return stan::math::dist<false>(n, N, theta);             \
            });                                                        \
      });                                                              \
    });                                                                \
  }

STANLI_BINOMIAL_FWD(binomial_fwd, binomial_lpmf, false)
STANLI_BINOMIAL_FWD(binomial_logit_fwd, binomial_logit_lpmf, true)
#undef STANLI_BINOMIAL_FWD

// beta_binomial(n | N, alpha, beta): two integer groups, then two real
// arguments that behave like any other density's. Its integer groups are
// the binomial's.
void beta_binomial_fwd(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata);
  if (mode.elementwise) {
    // One value per element, as the binomials above: the observation
    // collapse (stanlir_collapse.cpp) asks for it.
    const IntGroups groups = binomial_groups(ctx);
    const IntGroup& g1 = groups.group[0];
    const IntGroup& g2 = groups.group[1];
    if (!mode.propto && norm != nullptr) {
      sink s;
      const int64_t N = ctx.out.len;
      s.len[0] = 1;
      s.len[1] = 1;
      sink_scope active(s);
      for (int64_t i = 0; i < N; ++i) {
        s.buf[0] = ctx.scratch + i;
        s.buf[1] = ctx.scratch + N + i;
        s.connected = ctx.scratch + 2 * N + i;
        const double a = ctx.in[0].data[ctx.in[0].len == 1 ? 0 : i];
        const double b = ctx.in[1].data[ctx.in[1].len == 1 ? 0 : i];
        record_probability_call([&] {
          return stan::math::beta_binomial_lpmf<true>(g1.at(i), g2.at(i),
                                                      rvar(a), rvar(b));
        });
        ctx.out.data[i] = norm->per_elem[static_cast<size_t>(i)] + s.value;
      }
      return;
    }
    density_fwd_elt<2, 2>(
        ctx,
        [&](int64_t n, const auto&... a) {
          return stan::math::beta_binomial_lpmf<true>(g1.at(n), g2.at(n), a...);
        },
        [&](int64_t n, const auto&... a) {
          return stan::math::beta_binomial_lpmf<false>(g1.at(n), g2.at(n),
                                                       a...);
        });
    return;
  }
  const IntGroups groups = binomial_groups(ctx);
  if (!mode.propto && norm != nullptr &&
      (norm->per_elem.size() == 1 || norm->fast_mode)) {
    sink s = sink_for_args(ctx, 2);
    {
      sink_scope active(s);
      with_int_group(groups.group[0], [&](const auto& n) {
        with_int_group(groups.group[1], [&](const auto& N) {
          bind_args_m<2, 3u, 0u>(ctx, [&](const auto&... a) {
            return stan::math::beta_binomial_lpmf<true>(n, N, a...);
          });
        });
      });
    }
    ctx.out.data[0] = norm->sum + s.value;
    return;
  }
  with_int_group(groups.group[0], [&](const auto& n) {
    with_int_group(groups.group[1], [&](const auto& N) {
      density_fwd_sum<2, 2, 0>(
          ctx,
          [&](const auto&... a) {
            return stan::math::beta_binomial_lpmf<true>(n, N, a...);
          },
          [&](const auto&... a) {
            return stan::math::beta_binomial_lpmf<false>(n, N, a...);
          });
    });
  });
}

// The binomials' cumulative-distribution functions, which have the same
// two integer groups and so live beside the unpacker rather than with the
// other cdfs. No propto form and no elementwise one, exactly as the
// one-group int cdfs in densities_cdf_b.cpp: cdf_fwd is what says so.
#define STANLI_DEFINE_TWO_INT_CDF_FWD(code, fn, nreal)     \
  void fn##_fwd_gen(KernelCtx& ctx) {                      \
    const IntGroups groups = binomial_groups(ctx);         \
    with_int_group(groups.group[0], [&](const auto& n) {   \
      with_int_group(groups.group[1], [&](const auto& N) { \
        cdf_fwd<nreal>(ctx, [&](const auto&... a) {        \
          return stan::math::fn(n, N, a...);               \
        });                                                \
      });                                                  \
    });                                                    \
  }
STANLI_TWO_INT_CDF_LIST(STANLI_DEFINE_TWO_INT_CDF_FWD)
#undef STANLI_DEFINE_TWO_INT_CDF_FWD

}  // namespace dens
}  // namespace stanli
