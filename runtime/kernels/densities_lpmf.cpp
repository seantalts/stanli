// Hand-tuned native discrete LPMF kernels (bernoulli, bernoulli_logit,
// binomial, binomial_logit — whose scalar calls inline from runtime/stdlib)
// and the two-integer-group binomial CDFs. The remaining discrete LPMFs
// live in runtime/stdlib/ (stdlib_densities.cpp).
//
// One of the density shards: see densities_impl.hpp for why they
// are split and what they share.
#include "densities_impl.hpp"
#include <stanli/density_layout.hpp>

namespace stanli {
namespace dens {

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
// (2y - 1) / (1 + 1 / exp(-z)), and z > 20 keeps the formulas of the middle.
// For sufficiently negative finite z (z < -709.78), the intermediate exp(-z)
// overflows to +inf, and 1 / (+inf) = 0 in the z < -20 branch recovers exact
// finite z and sign without NaN or overflow in the returned value/partial;
// infinite z also gives Stan Math's values.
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
  const bool one_y = ctx.n_idata == 1;
  const Eigen::Index n =
      static_cast<Eigen::Index>(Summed ? theta.len : ctx.out.len);
  const Eigen::Map<const Eigen::VectorXi> y_raw(
      ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));
  Eigen::VectorXi y_broadcast;
  if (one_y && n != 1) y_broadcast.setConstant(n, ctx.idata[0]);
  const Eigen::Map<const Eigen::VectorXi> y(
      one_y && n != 1 ? y_broadcast.data() : ctx.idata,
      one_y && n != 1 ? n : static_cast<Eigen::Index>(ctx.n_idata));
  Eigen::ArrayXd broadcast;
  if constexpr (Summed) {
    const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
    if (!one_y) {
      stan::math::check_consistent_sizes(function, "Random variable", y_raw,
                                         "Probability parameter", theta_vec);
    }
    std::fill_n(ctx.scratch, static_cast<size_t>(theta.len + 1), 0.0);
    if (stan::math::size_zero(y_raw, theta_vec)) {
      ctx.out.data[0] = 0.0;
      return;
    }
  } else {
    std::fill_n(ctx.scratch, static_cast<size_t>(2 * n), 0.0);
  }
  if constexpr (!Summed) {
    bool bad = false;
    for (Eigen::Index i = 0; i < n; ++i) {
      const int yi = one_y ? ctx.idata[0] : ctx.idata[i];
      const double ti = theta.data[theta.len == 1 ? 0 : i];
      bad |= (yi < 0 || yi > 1 || std::isnan(ti));
    }
    if (bad) {
      for (Eigen::Index i = 0; i < n; ++i) {
        const int yi = one_y ? ctx.idata[0] : ctx.idata[i];
        const double ti = theta.data[theta.len == 1 ? 0 : i];
        stan::math::check_bounded(function, "n", yi, 0, 1);
        stan::math::check_not_nan(
            function, "Logit transformed probability parameter", ti);
      }
    }
  } else {
    if (one_y)
      stan::math::check_bounded(function, "n", ctx.idata[0], 0, 1);
    else
      stan::math::check_bounded(function, "n", y, 0, 1);
  }
  if (!Summed && theta.len == 1) broadcast.setConstant(n, theta.data[0]);
  const Eigen::Map<const Eigen::ArrayXd> theta_val(
      !Summed && theta.len == 1 ? broadcast.data() : theta.data, n);
  if constexpr (Summed) {
    stan::math::check_not_nan(
        function, "Logit transformed probability parameter", theta_val);
  }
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
  const bool one_y = y.size() == 1;
  if (one_y) {
    stan::math::check_bounded(function, "n", y[0], 0, 1);
  } else {
    stan::math::check_consistent_sizes(function, "Random variable", y,
                                       "Probability parameter", theta_vec);
    stan::math::check_bounded(function, "n", y, 0, 1);
  }
  stan::math::check_bounded(function, "Probability parameter", theta_vec, 0.0,
                            1.0);
  if (drop || y.size() == 0 || theta.len == 0) return 0.0;
  for (int64_t i = 0; i < theta.len; ++i) {
    const int yi = one_y ? y[0] : y[i];
    terms[i] =
        yi == 1 ? std::log(theta.data[i]) : stan::math::log1m(theta.data[i]);
  }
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
  if (y.size() == 1)
    return drop ? stan::math::bernoulli_lpmf<true>(y[0], theta_vec)
                : stan::math::bernoulli_lpmf<false>(y[0], theta_vec);
  return drop ? stan::math::bernoulli_lpmf<true>(y, theta_vec)
              : stan::math::bernoulli_lpmf<false>(y, theta_vec);
}

// bernoulli_logit_lpmf summed with one theta, or none for no outcomes.
double bernoulli_logit_summed_value(const Eigen::Map<const Eigen::VectorXi>& y,
                                    const Desc& theta, bool drop) {
  if (theta.len == 1)
    return bernoulli_logit_value(y.data(), y.size(), theta.data[0], drop);
  if (y.size() == 1 && theta.len == 0) return 0.0;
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
  const bool one_y = ctx.n_idata == 1;

  if (density_mode(ctx).elementwise) {
    const int64_t n = ctx.out.len;
    std::fill_n(ctx.scratch, static_cast<size_t>(2 * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
      const double theta_i = theta.data[theta.len == 1 ? 0 : i];
      const int yi = one_y ? ctx.idata[0] : ctx.idata[i];
      if constexpr (Logit)
        ctx.out.data[i] = bernoulli_logit_value(&yi, 1, theta_i, drop);
      else
        ctx.out.data[i] = bernoulli_value(yi, theta_i, drop);
      if (active) {
        ctx.scratch[i] = Logit ? bernoulli_logit_partial(yi, theta_i)
                               : bernoulli_partial(yi, theta_i);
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

  for (int64_t i = 0; i < theta.len; ++i) {
    const int yi = one_y ? ctx.idata[0] : ctx.idata[i];
    ctx.scratch[i] = Logit ? bernoulli_logit_partial(yi, theta.data[i])
                           : bernoulli_partial(yi, theta.data[i]);
  }
}

}  // namespace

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
// Tail-stable d/dt [n * log_inv_logit(t) + fail * log1m_inv_logit(t)]
// = n * inv_logit(-t) - fail * inv_logit(t), where fail = trials - n is
// computed in integer arithmetic before casting to double (so aggregate counts
// exceeding 2^53 preserve exact failure counts). Also avoids catastrophic
// cancellation when fail == 0 and t > 37, and avoids exp(-|t|) underflowing
// before multiplication by large counts when |t| > 709.
inline double binomial_logit_partial(double n, double fail, double t) {
  if (t >= 0.0) {
    if (t > 709.0) {
      const double pos = n > 0.0 ? std::exp(std::log(n) - t) : 0.0;
      return pos - fail;
    }
    const double e = std::exp(-t);
    return (n * e - fail) / (1.0 + e);
  }
  if (t < -709.0) {
    const double neg = fail > 0.0 ? std::exp(std::log(fail) + t) : 0.0;
    return n - neg;
  }
  const double e = std::exp(t);
  return (n - fail * e) / (1.0 + e);
}

// Tail-stable n * log_inv_logit(t) + fail * log1m_inv_logit(t) avoiding
// underflow of log1p(exp(-|t|)) before multiplication by large counts when
// |t| > 709.
inline double binomial_logit_lik(double n, double fail, double t, double la,
                                 double lb) {
  double term = 0.0;
  if (n > 0.0) {
    if (t > 709.0)
      term -= std::exp(std::log(n) - t);
    else
      term += n * la;
  }
  if (fail > 0.0) {
    if (t < -709.0)
      term -= std::exp(std::log(fail) + t);
    else
      term += fail * lb;
  }
  return term;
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
  if (mode.elementwise) {
    bool bad = false;
    for (int64_t i = 0; i < len; ++i) {
      const int ni = g1.at(i);
      const int Ni = g2.at(i);
      const double ti = theta.data[theta.len == 1 ? 0 : i];
      const bool t_bad = Logit ? !std::isfinite(ti) : !(ti >= 0.0 && ti <= 1.0);
      bad |= (ni < 0 || Ni < 0 || ni > Ni || t_bad);
    }
    if (bad) {
      for (int64_t i = 0; i < len; ++i) {
        const int ni = g1.at(i);
        const int Ni = g2.at(i);
        const double ti = theta.data[theta.len == 1 ? 0 : i];
        stan::math::check_bounded(function, "Successes variable", ni, 0, Ni);
        stan::math::check_nonnegative(function, "Population size parameter",
                                      Ni);
        if constexpr (Logit) {
          stan::math::check_finite(function, "Probability parameter", ti);
        } else {
          stan::math::check_bounded(function, "Probability parameter", ti, 0.0,
                                    1.0);
        }
      }
    }
  } else {
    if (norm == nullptr) {
      with_int_group(g1, [&](const auto& n) {
        with_int_group(g2, [&](const auto& trials) {
          stan::math::check_bounded(function, "Successes variable", n, 0,
                                    trials);
          stan::math::check_nonnegative(function, "Population size parameter",
                                        trials);
        });
      });
    }
    const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data, theta.len);
    if constexpr (Logit) {
      stan::math::check_finite(function, "Probability parameter", theta_vec);
    } else {
      stan::math::check_bounded(function, "Probability parameter", theta_vec,
                                0.0, 1.0);
    }
  }
  if (propto && !active) {
    std::fill_n(values, static_cast<size_t>(len), 0.0);
    return false;
  }
  if (len == 0) return false;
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
      const double fail = static_cast<double>(trials - n);
      lp = binomial_logit_lik(static_cast<double>(n), fail, t, la, lb);
      if (!propto && !skip_norm_in_loop)
        lp += norm ? norm->per_elem[static_cast<size_t>(i)]
                   : stan::math::binomial_coefficient_log(trials, n);
      partial = binomial_logit_partial(static_cast<double>(n), fail, t);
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

// Shared-probability / shared-logit summed binomial path (theta.len <= 1).
// Handles both cached (norm != nullptr) and uncached calls, propto and
// non-propto, pairing each observation's binomial_coefficient_log with its
// likelihood term before pairwise reduction to avoid cross-observation
// cancellation, and using tail-stable binomial_logit_partial.
template <bool Logit>
void binomial_scalar_fwd(KernelCtx& ctx, const IntGroups& groups,
                         const LpmfNormCache* norm) {
  static constexpr const char* function =
      Logit ? "binomial_logit_lpmf" : "binomial_lpmf";
  const IntGroup& g1 = groups.group[0];
  const IntGroup& g2 = groups.group[1];
  const Desc& theta = ctx.in[0];
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const bool active = mode.is_active(0);
  if (norm == nullptr) {
    with_int_group(g1, [&](const auto& n) {
      with_int_group(g2, [&](const auto& trials) {
        if (theta.len == 1) {
          stan::math::check_consistent_sizes(
              function, "Successes variable", n, "Population size parameter",
              trials, "Probability parameter", theta.data[0]);
        } else {
          const Eigen::Map<const Eigen::VectorXd> tv(theta.data, theta.len);
          stan::math::check_consistent_sizes(
              function, "Successes variable", n, "Population size parameter",
              trials, "Probability parameter", tv);
        }
      });
    });
  }
  std::fill_n(ctx.scratch, static_cast<size_t>(theta.len + 1), 0.0);
  if (norm == nullptr) {
    with_int_group(g1, [&](const auto& n) {
      with_int_group(g2, [&](const auto& trials) {
        stan::math::check_bounded(function, "Successes variable", n, 0, trials);
        stan::math::check_nonnegative(function, "Population size parameter",
                                      trials);
      });
    });
  }
  if (theta.len > 0) {
    const double t = theta.data[0];
    if constexpr (Logit) {
      stan::math::check_finite(function, "Probability parameter", t);
    } else {
      stan::math::check_bounded(function, "Probability parameter", t, 0.0, 1.0);
    }
  }
  if (g1.count == 0 || g2.count == 0 || theta.len == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const double t = theta.data[0];
  if (propto && !active) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const int64_t len = std::max(g1.count, g2.count);
  const bool use_fast_sum = !propto && norm != nullptr && norm->fast_mode;
  const auto coef_at = [&](int64_t i, int Ni, int ni) -> double {
    if (propto) return 0.0;
    return norm != nullptr ? norm->per_elem[static_cast<size_t>(i)]
                           : stan::math::binomial_coefficient_log(Ni, ni);
  };
  int64_t sum_n_i = 0, sum_N_i = 0;
  for (int64_t i = 0; i < len; ++i) {
    sum_n_i += g1.at(i);
    sum_N_i += g2.at(i);
  }
  const double sum_n = static_cast<double>(sum_n_i);
  const double sum_N = static_cast<double>(sum_N_i);
  const double sum_fail = static_cast<double>(sum_N_i - sum_n_i);
  if constexpr (Logit) {
    const double la = stan::math::log_inv_logit(t);
    const double lb = stan::math::log1m_inv_logit(t);
    double logp = 0.0;
    if (propto || sum_n_i == 0 || sum_n_i == sum_N_i) {
      // Every binomial_coefficient_log(Ni, ni) is identically 0 when all
      // observations are all-failure or all-success, so aggregating counts
      // preserves representable sums even when per-observation terms underflow.
      logp = binomial_logit_lik(sum_n, sum_fail, t, la, lb);
    } else if (use_fast_sum) {
      logp = norm->sum + binomial_logit_lik(sum_n, sum_fail, t, la, lb);
    } else if (len == 1) {
      const int ni = g1.at(0), Ni = g2.at(0);
      logp = coef_at(0, Ni, ni) +
             binomial_logit_lik(static_cast<double>(ni),
                                static_cast<double>(Ni - ni), t, la, lb);
    } else {
      logp = pairwise_sum(0, len, [&](int64_t i) {
        const int ni = g1.at(i), Ni = g2.at(i);
        return coef_at(i, Ni, ni) +
               binomial_logit_lik(static_cast<double>(ni),
                                  static_cast<double>(Ni - ni), t, la, lb);
      });
    }
    ctx.out.data[0] = logp;
    if (active) {
      ctx.scratch[0] = binomial_logit_partial(sum_n, sum_fail, t);
      ctx.scratch[1] = 1.0;
    }
  } else {
    const double log_t = std::log(t);
    const double log1m_t = stan::math::log1m(t);
    const auto elem_term = [&](int64_t i) -> double {
      const int ni = g1.at(i), Ni = g2.at(i);
      double term = coef_at(i, Ni, ni);
      if (Ni != 0) {
        if (ni == 0)
          term += Ni * log1m_t;
        else if (ni == Ni)
          term += ni * log_t;
        else
          term += ni * log_t + (Ni - ni) * log1m_t;
      }
      return term;
    };
    const auto sum_lik = [&]() -> double {
      if (sum_N_i == 0) return 0.0;
      if (sum_n_i == 0) return sum_N * log1m_t;
      if (sum_n_i == sum_N_i) return sum_n * log_t;
      return sum_n * log_t + sum_fail * log1m_t;
    };
    double logp = 0.0;
    if (propto) {
      logp = sum_lik();
    } else if (use_fast_sum) {
      logp = norm->sum + sum_lik();
    } else if (len == 1) {
      logp = elem_term(0);
    } else {
      logp = pairwise_sum(0, len, elem_term);
    }
    ctx.out.data[0] = logp;
    if (active) {
      double partial = 0.0;
      if (sum_N_i != 0) {
        if (sum_n_i == 0)
          partial = -(sum_N / (1.0 - t));
        else if (sum_n_i == sum_N_i)
          partial = sum_n / t;
        else
          partial = sum_n / t - sum_fail / (1.0 - t);
      }
      ctx.scratch[0] = partial;
      ctx.scratch[1] = 1.0;
    }
  }
}

#define STANLI_BINOMIAL_FWD(fname, logit)                            \
  void fname(KernelCtx& ctx) {                                       \
    const DensityMode mode = density_mode(ctx);                      \
    const auto* norm = static_cast<const LpmfNormCache*>(ctx.udata); \
    if (mode.elementwise) {                                          \
      binomial_elt_vector_fwd<logit>(ctx);                           \
      return;                                                        \
    }                                                                \
    if (ctx.in[0].len > 1) {                                         \
      binomial_vector_fwd<logit>(ctx);                               \
      return;                                                        \
    }                                                                \
    const IntGroups groups = binomial_groups(ctx);                   \
    binomial_scalar_fwd<logit>(ctx, groups, norm);                   \
  }

STANLI_BINOMIAL_FWD(binomial_fwd, false)
STANLI_BINOMIAL_FWD(binomial_logit_fwd, true)
#undef STANLI_BINOMIAL_FWD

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
