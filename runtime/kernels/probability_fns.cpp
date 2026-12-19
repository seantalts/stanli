// Probability functions with algorithmic reverse-mode implementations in Math.
// Both reverse passes below are written in plain doubles. Each one replays
// the reverse sweep of the Stan Math tape that it replaces: the same
// statements, in the same order, accumulating each adjoint from +0 in the
// order that the tape visits it. That keeps every bit of the gradient,
// signed zeros and non-finite values included.
#include <stanli/density_registry.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/size_mvt.hpp>

#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/hypergeometric_2F1.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/poisson_binomial_log_probs.hpp>
#include <stan/math/prim/prob/poisson_binomial_cdf.hpp>
#include <stan/math/prim/prob/poisson_binomial_lccdf.hpp>
#include <stan/math/prim/prob/poisson_binomial_lcdf.hpp>
#include <stan/math/prim/prob/poisson_binomial_lpmf.hpp>
#include <stan/math/prim/prob/student_t_lpdf.hpp>
#include <stan/math/prim/prob/student_t_qf.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace stanli {
namespace {

void student_t_qf_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    double a[4];
    for (int k = 0; k < 4; ++k)
      a[k] = ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
    ctx.out.data[i] = stan::math::student_t_qf(a[0], a[1], a[2], a[3]);
  }
}

// ---- student_t_qf -----------------------------------------------------------
// Stan Math's rev student_t_qf (rev/prob/student_t_qf.hpp) makes
// one callback per element, and only for 0 < p < 1 with p != 0.5: at the
// other points it returns a constant, so no input receives anything. An
// input binds as var exactly when it is active, so each partial below is
// computed only for an active input, as the callback's `if constexpr` does.
//
// The former backward summed result[i] * w[i] on the tape. That gives each
// element the adjoint 0 + w[i], and its sweep visits the callbacks in
// reverse element order, so a broadcast input adds its terms from the last
// element to the first.
void stq_element_bwd(const double* a, const bool* active, double vi_adj,
                     double* const* acc) {
  const double p_val = a[0], nu_val = a[1], mu_val = a[2], sigma_val = a[3];
  if (p_val == 0.0 || p_val == 1.0 || p_val == 0.5) return;
  using std::sqrt;
  const double p_val_flip = p_val < 0.5 ? p_val : 1.0 - p_val;
  const double p_sign = p_val < 0.5 ? -1.0 : 1.0;
  const double ibeta_arg =
      stan::math::inv_inc_beta(0.5 * nu_val, 0.5, 2 * p_val_flip);
  const double ret_val =
      mu_val + p_sign * sigma_val * sqrt(nu_val) * sqrt(-1.0 + 1.0 / ibeta_arg);
  const double sqrt_inv_ibeta_m1 = sqrt(stan::math::inv(ibeta_arg) - 1.0);
  if (active[0] && p_val > 0.0 && p_val < 1.0)
    *acc[0] += vi_adj * std::exp(-stan::math::student_t_lpdf(
                            ret_val, nu_val, mu_val, sigma_val));
  if (active[1]) {
    const double half_nu = nu_val / 2.0;
    const double nu_p1_div_2 = (1.0 + nu_val) / 2.0;
    Eigen::VectorXd hyper_arg_a{{0.5, half_nu, half_nu}};
    Eigen::VectorXd hyper_arg_b{{1.0 + half_nu, 1.0 + half_nu}};
    const double hyper_arg =
        stan::math::hypergeometric_pFq(hyper_arg_a, hyper_arg_b, ibeta_arg);
    const double hyper2f1 = stan::math::hypergeometric_2F1(
        1.0, nu_p1_div_2, (2.0 + nu_val) / 2.0, ibeta_arg);
    const double digamma_a1 = stan::math::digamma(half_nu);
    const double digamma_a2 = stan::math::digamma(nu_p1_div_2);
    const double arg_1 = (4.0 * hyper_arg * sqrt(1.0 - ibeta_arg)) / nu_val;
    const double arg_2 = -2.0 * hyper2f1 * (-1.0 + ibeta_arg) *
                         (std::log(ibeta_arg) - digamma_a1 + digamma_a2);
    const double num1 = sigma_val * (-2.0 + (2.0 - arg_1 + arg_2) / ibeta_arg);
    const double den1 = 4.0 * sqrt(nu_val) * sqrt_inv_ibeta_m1;
    *acc[1] += vi_adj * p_sign * num1 / den1;
  }
  if (active[2] && p_val > 0.0 && p_val < 1.0) *acc[2] += vi_adj;
  if (active[3] && p_val > 0.0 && p_val < 1.0)
    *acc[3] += vi_adj * p_sign * sqrt(nu_val) * sqrt_inv_ibeta_m1;
}

void student_t_qf_bwd(KernelCtx& ctx) {
  bool active[4];
  std::vector<double> acc[4];
  for (int k = 0; k < 4; ++k) {
    active[k] = ctx.in_adj[k].data != nullptr;
    if (active[k]) acc[k].assign((size_t)ctx.in[k].len, 0.0);
  }
  for (int64_t i = ctx.out.len - 1; i >= 0; --i) {
    double a[4];
    double* slot[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int k = 0; k < 4; ++k) {
      const int64_t j = ctx.in[k].len == 1 ? 0 : i;
      a[k] = ctx.in[k].data[j];
      if (active[k]) slot[k] = &acc[k][(size_t)j];
    }
    const double w = ctx.out.len == 1 ? ctx.out_adj : ctx.out_adj_vec.data[i];
    stq_element_bwd(a, active, 0.0 + w, slot);
  }
  for (int k = 0; k < 4; ++k)
    if (active[k])
      for (int64_t j = 0; j < ctx.in[k].len; ++j)
        ctx.in_adj[k].data[j] += acc[k][(size_t)j];
}

// ---- poisson_binomial
// ---------------------------------------------------------

template <typename Y, typename Theta>
auto poisson_binomial_call(uint8_t variant, const Y& y, const Theta& theta) {
  const PoissonBinomialMode mode = PoissonBinomialMode::of(variant);
  switch (mode.kind) {
    case PoissonBinomialKind::Lpmf: {
      const bool drop =
          mode.propto &&
          !(std::is_same_v<stan::value_type_t<Theta>, double> && mode.active);
      return drop ? stan::math::poisson_binomial_lpmf<true>(y, theta)
                  : stan::math::poisson_binomial_lpmf<false>(y, theta);
    }
    case PoissonBinomialKind::Cdf:
      return stan::math::poisson_binomial_cdf(y, theta);
    case PoissonBinomialKind::Lcdf:
      return stan::math::poisson_binomial_lcdf(y, theta);
    default:
      return stan::math::poisson_binomial_lccdf(y, theta);
  }
}

// Payload: probability width, scalar-outcome flag, then integer outcomes.
// The variant is a PoissonBinomialMode.
template <typename Theta>
auto poisson_binomial_outcome(KernelCtx& ctx, const Theta& theta) {
  if (ctx.idata[1])
    return poisson_binomial_call(ctx.variant, ctx.idata[2], theta);
  const std::vector<int> y(ctx.idata + 2, ctx.idata + ctx.n_idata);
  return poisson_binomial_call(ctx.variant, y, theta);
}

void poisson_binomial_fwd(KernelCtx& ctx) {
  const int width = ctx.idata[0];
  Eigen::VectorXd theta(width);
  for (int j = 0; j < width; ++j) theta[j] = ctx.in[0].data[j];
  ctx.out.data[0] = poisson_binomial_outcome(ctx, theta);
}

// The partials of rev log_mix(theta, lambda1, lambda2) with every argument
// var (rev/fun/log_mix.hpp, including log_mix_partial_helper).
struct PbLogMixPartials {
  double theta, lambda1, lambda2;
};
PbLogMixPartials pb_log_mix_partials(double theta, double lambda1,
                                     double lambda2) {
  const auto helper = [](double theta_val, double lambda1_val,
                         double lambda2_val, double& one_m_exp_lam2_m_lam1,
                         double& one_m_t_prod_exp_lam2_m_lam1,
                         double& one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1) {
    const double lam2_m_lam1 = lambda2_val - lambda1_val;
    const double exp_lam2_m_lam1 = std::exp(lam2_m_lam1);
    one_m_exp_lam2_m_lam1 = 1 - exp_lam2_m_lam1;
    const double one_m_t = 1 - theta_val;
    one_m_t_prod_exp_lam2_m_lam1 = one_m_t * exp_lam2_m_lam1;
    one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1 =
        1 / (theta_val + one_m_t_prod_exp_lam2_m_lam1);
  };
  double theta_double = theta;
  double one_m_exp_lam2_m_lam1 = 0.0;
  double one_m_t_prod_exp_lam2_m_lam1 = 0.0;
  double one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1 = 0.0;
  if (lambda1 > lambda2) {
    helper(theta_double, lambda1, lambda2, one_m_exp_lam2_m_lam1,
           one_m_t_prod_exp_lam2_m_lam1,
           one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1);
  } else {
    helper(1.0 - theta_double, lambda2, lambda1, one_m_exp_lam2_m_lam1,
           one_m_t_prod_exp_lam2_m_lam1,
           one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1);
    one_m_exp_lam2_m_lam1 = -one_m_exp_lam2_m_lam1;
    theta_double = one_m_t_prod_exp_lam2_m_lam1;
    one_m_t_prod_exp_lam2_m_lam1 = 1.0 - theta;
  }
  return {
      one_m_exp_lam2_m_lam1 * one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1,
      theta_double * one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1,
      one_m_t_prod_exp_lam2_m_lam1 * one_d_t_plus_one_m_t_prod_exp_lam2_m_lam1};
}

// The tape of poisson_binomial_log_probs(y, theta) for one outcome: the
// elementwise log(theta) and log1m(theta) nodes, then the dynamic program
// over alpha(j, i), the log probability of j successes in the first i
// trials, all as values.
struct PbTable {
  int y = 0, n = 0;
  std::vector<double> log_theta, log1m_theta, alpha;  // alpha column-major
  double& at(int j, int i) { return alpha[(size_t)i * (y + 1) + j]; }
};

void pb_forward(const double* theta, int n, int y, PbTable& t) {
  t.y = y;
  t.n = n;
  t.log_theta.resize((size_t)n);
  t.log1m_theta.resize((size_t)n);
  for (int i = 0; i < n; ++i) t.log_theta[(size_t)i] = std::log(theta[i]);
  for (int i = 0; i < n; ++i)
    t.log1m_theta[(size_t)i] = stan::math::log1m(theta[i]);
  t.alpha.assign((size_t)(y + 1) * (n + 1), 0.0);
  t.at(0, 0) = 0.0;
  for (int i = 0; i < n; ++i) {
    t.at(0, i + 1) = t.at(0, i) + t.log1m_theta[(size_t)i];
    for (int j = 0; j < std::min(y, i); ++j)
      t.at(j + 1, i + 1) =
          stan::math::log_mix(theta[i], t.at(j, i), t.at(j + 1, i));
    if (i < y) t.at(i + 1, i + 1) = t.at(i, i) + t.log_theta[(size_t)i];
  }
}

// The reverse sweep of one outcome's table. `adj` holds the adjoints of
// alpha, already seeded in its last column; theta_adj receives each trial's
// terms in the tape's order: its log_mix terms, then log1m, then log.
void pb_reverse(const double* theta, PbTable& t, std::vector<double>& adj,
                double* theta_adj) {
  const int y = t.y, n = t.n;
  const auto a = [&](int j, int i) -> double& {
    return adj[(size_t)i * (y + 1) + j];
  };
  std::vector<double> log_theta_adj((size_t)n, 0.0),
      log1m_theta_adj((size_t)n, 0.0);
  for (int i = n - 1; i >= 0; --i) {
    if (i < y) {
      const double g = a(i + 1, i + 1);
      a(i, i) += g;
      log_theta_adj[(size_t)i] += g;
    }
    for (int j = std::min(y, i) - 1; j >= 0; --j) {
      const double g = a(j + 1, i + 1);
      const PbLogMixPartials d =
          pb_log_mix_partials(theta[i], t.at(j, i), t.at(j + 1, i));
      // partials_propagator::build pushes one callback per edge in
      // argument order, so the sweep reaches lambda2 first.
      a(j + 1, i) += g * d.lambda2;
      a(j, i) += g * d.lambda1;
      theta_adj[i] += g * d.theta;
    }
    const double g = a(0, i + 1);
    a(0, i) += g;
    log1m_theta_adj[(size_t)i] += g;
  }
  for (int i = n - 1; i >= 0; --i)
    theta_adj[i] += log1m_theta_adj[(size_t)i] / (theta[i] - 1.0);
  for (int i = n - 1; i >= 0; --i)
    theta_adj[i] += log_theta_adj[(size_t)i] / theta[i];
}

// One outcome's log_sum_exp node over the last column of the table: its
// value as prim computes it from the column, and its pullback, which adds
// res_adj * exp(v - res) to each entry (rev/fun/log_sum_exp.hpp).
double pb_log_sum_exp(PbTable& t) {
  Eigen::VectorXd col(t.y + 1);
  for (int j = 0; j <= t.y; ++j) col[j] = t.at(j, t.n);
  return stan::math::log_sum_exp(col);
}
void pb_log_sum_exp_bwd(PbTable& t, double res, double res_adj,
                        std::vector<double>& adj) {
  for (int j = 0; j <= t.y; ++j)
    adj[(size_t)t.n * (t.y + 1) + j] += res_adj * std::exp(t.at(j, t.n) - res);
}

// Replays the former backward: every theta bound as var, the outcome's
// tape graded with a seed of 1, and the gradient scaled by out_adj.
void poisson_binomial_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const PoissonBinomialMode mode = PoissonBinomialMode::of(ctx.variant);
  const int width = ctx.idata[0];
  const double* theta = ctx.in[0].data;
  std::vector<int> ys;
  if (ctx.idata[1])
    ys.push_back(ctx.idata[2]);
  else
    ys.assign(ctx.idata + 2, ctx.idata + ctx.n_idata);
  const size_t n_obs = ys.size();
  std::vector<double> theta_adj((size_t)ctx.in[0].len, 0.0);
  const bool lccdf_single =
      mode.kind == PoissonBinomialKind::Lccdf && width == 1;
  // The outcomes' tables, in tape order, and the value that each outcome
  // adds to the running total.
  std::vector<PbTable> tables(n_obs);
  std::vector<double> lse(n_obs, 0.0);
  double total = 0.0;
  for (size_t o = 0; o < n_obs; ++o) {
    if (lccdf_single) continue;
    pb_forward(theta, width, ys[o], tables[o]);
    if (mode.kind == PoissonBinomialKind::Lpmf) continue;
    lse[o] = pb_log_sum_exp(tables[o]);
    if (mode.kind != PoissonBinomialKind::Lccdf) total = total + lse[o];
  }
  // The running total passes its adjoint unchanged to each term: 1, or for
  // the cdf exp(total) from the final exp node.
  const double g =
      mode.kind == PoissonBinomialKind::Cdf ? 0.0 + 1.0 * std::exp(total) : 1.0;
  const double term_adj = 0.0 + g;
  for (size_t o = n_obs; o-- > 0;) {
    if (lccdf_single) {
      // lccdf += log(theta[0]) for a zero outcome; -= INFTY otherwise.
      if (ys[o] == 0) theta_adj[0] += term_adj / theta[0];
      continue;
    }
    PbTable& t = tables[o];
    std::vector<double> adj(t.alpha.size(), 0.0);
    switch (mode.kind) {
      case PoissonBinomialKind::Lpmf:
        adj[(size_t)t.n * (t.y + 1) + t.y] += term_adj;
        break;
      case PoissonBinomialKind::Lccdf: {
        // log1m_exp's pullback: x.adj -= vi.adj / expm1(-x).
        double lse_adj = 0.0;
        lse_adj -= term_adj / std::expm1(-lse[o]);
        pb_log_sum_exp_bwd(t, lse[o], lse_adj, adj);
        break;
      }
      default:
        pb_log_sum_exp_bwd(t, lse[o], term_adj, adj);
    }
    pb_reverse(theta, t, adj, theta_adj.data());
  }
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj * theta_adj[(size_t)i];
}
}  // namespace

void register_probability_fns_kernels() {
  register_kernel(OP_STUDENT_T_QF,
                  {student_t_qf_fwd, student_t_qf_bwd, nullptr});
  register_kernel(OP_POISSON_BINOMIAL,
                  {poisson_binomial_fwd, poisson_binomial_bwd, nullptr});
}
}  // namespace stanli
