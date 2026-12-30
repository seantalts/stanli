#include <stanli/eigen_instances.hpp>  // first: see the header

#include <stanli/estimate.hpp>
#include <stanli/rejection.hpp>

#include "pathfinder_single.hpp"
#include "pure_executor_model.hpp"
#include "service_poll.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace stanli {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

class PathLogger : public stan::callbacks::logger {
 public:
  void error(const std::string& message) override {
    if (!errors.empty()) errors += "; ";
    errors += message;
  }
  void error(const std::stringstream& message) override {
    error(message.str());
  }

  std::string errors;
};

}  // namespace

PathfinderResult run_pathfinder(Executor& ex, const PathfinderConfig& cfg,
                                const PathObserver& observe) {
  PathfinderResult out;
  out.selected_elbo = kNaN;
  out.khat = kNaN;

  PureExecutorModel model(ex);
  PathLogger logger;
  detail::ThrottledPoll poll(&cfg.poll);

  int record = 0;
  std::map<int, std::vector<double>> lp_by_record;
  std::vector<PathIterate> path;
  std::vector<std::vector<double>> draws;
  std::vector<double> lp_out;
  std::vector<double> lp_approx_out;

  const auto lp_at = [&](const Eigen::VectorXd& q) {
    for (Eigen::Index i = 0; i < q.size(); ++i) ex.params_data()[i] = q(i);
    try {
      return ex.forward();
    } catch (const std::exception& e) {
      if (ends_run(e)) throw;
      return -std::numeric_limits<double>::infinity();
    }
  };

  detail::PathfinderHooks hooks;
  hooks.log_prob_elbo = [&](const Eigen::VectorXd& q) {
    const double lp = model.log_prob_value(q);
    lp_by_record[record].push_back(lp);
    return lp;
  };
  hooks.log_prob_value = [&](const Eigen::VectorXd& q) {
    return model.log_prob_value(q);
  };
  hooks.value_and_grad = [&](const Eigen::VectorXd& q, double& lp,
                             Eigen::VectorXd& g) {
    model.value_and_grad(q, lp, g);
  };
  hooks.write_row = [](stan::rng_t&, const Eigen::VectorXd& q, double* row) {
    for (Eigen::Index i = 0; i < q.size(); ++i) row[i] = q(i);
  };
  hooks.n_columns = (size_t)ex.n_params();
  hooks.check_interrupt = [&] { poll.check(); };
  hooks.on_record = [&](int r) { record = r; };
  hooks.on_iter = [&](int rec, const Eigen::VectorXd& q) {
    const int iter = rec > 0 ? rec - 1 : 0;
    if (iter != (int)path.size()) return;  // record 1 repeats record 0
    PathIterate it;
    it.iter = iter;
    it.lp = lp_at(q);
    path.push_back(it);
    if (observe) observe(it);
  };
  hooks.on_draw = [&](double lp_approx, double lp, double /*path_id*/,
                      const double* row) {
    lp_approx_out.push_back(lp_approx);
    lp_out.push_back(lp);
    draws.emplace_back(row, row + hooks.n_columns);
  };

  const auto start = std::chrono::steady_clock::now();
  try {
    out.return_code = detail::run_pathfinder_single(
        ex, hooks, cfg.init, cfg.seed, (unsigned int)cfg.chain_id,
        cfg.init_radius, cfg.history_size, cfg.init_alpha, cfg.tol_obj,
        cfg.tol_rel_obj, cfg.tol_grad, cfg.tol_rel_grad, cfg.tol_param,
        cfg.num_iterations, cfg.num_elbo_draws,
        std::max(cfg.num_draws, cfg.num_elbo_draws), /*save_iterations=*/true,
        logger, /*calculate_lp=*/true);
    // initialize_point consumes ThrottledPoll's initial unthrottled check
    // before the model evaluates; poll once more before returning so fast
    // (<100 ms) runs still flush buffered print output via the host callback.
    if (cfg.poll && cfg.poll()) throw detail::Interrupted{};
  } catch (const detail::Interrupted&) {
    out.interrupted = true;
    return out;
  } catch (const std::exception& e) {
    out.return_code = 1;
    out.message = e.what();
  }
  out.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();

  const size_t n_elbo = (size_t)std::max(cfg.num_elbo_draws, 0);
  int selected = -1;
  if (n_elbo > 0 && lp_out.size() >= n_elbo) {
    Eigen::ArrayXd ratio((Eigen::Index)n_elbo);
    for (size_t i = 0; i < n_elbo; ++i)
      ratio((Eigen::Index)i) = lp_out[i] - lp_approx_out[i];
    out.selected_elbo = ratio.mean();
    const auto same = [](double a, double b) {
      return std::memcmp(&a, &b, sizeof a) == 0;
    };
    for (const auto& [rec, lps] : lp_by_record) {
      if (rec > 0 && lps.size() >= n_elbo &&
          std::equal(lp_out.begin(), lp_out.begin() + (std::ptrdiff_t)n_elbo,
                     lps.begin(), same)) {
        selected = rec;
        break;
      }
    }
  }
  const size_t keep =
      std::min(draws.size(), (size_t)std::max(cfg.num_draws, 0));
  draws.resize(keep);
  lp_out.resize(keep);
  lp_approx_out.resize(keep);
  out.draws = std::move(draws);
  out.lp = std::move(lp_out);
  out.lp_approx = std::move(lp_approx_out);
  out.path = std::move(path);
  if (out.message.empty()) out.message = logger.errors;
  if (!out.path.empty() && selected >= 0)
    out.selected_iter = std::min(selected, (int)out.path.size() - 1);

  std::vector<double> ratios(out.lp.size());
  for (size_t i = 0; i < ratios.size(); ++i)
    ratios[i] = out.lp[i] - out.lp_approx[i];
  out.khat = pareto_khat(std::move(ratios));
  return out;
}

double pareto_khat(std::vector<double> log_ratios) {
  const double S = (double)log_ratios.size();
  const size_t M = (size_t)std::min(0.2 * S, 3.0 * std::sqrt(S));
  if (M < 5) return kNaN;
  for (double v : log_ratios)
    if (std::isnan(v)) return kNaN;
  std::sort(log_ratios.begin(), log_ratios.end());
  const double max_lr = log_ratios.back();
  if (!std::isfinite(max_lr)) return kNaN;
  const size_t start = log_ratios.size() - M;
  const double cutoff = log_ratios[start - 1];
  if (!std::isfinite(cutoff)) return kNaN;
  // Match stan::services::pathfinder::psis_weights / psis_smooth_tail:
  // shift by max log ratio and fit generalized Pareto to weight excesses
  // exp(l_i - m) - exp(cutoff - m), not log-weight excesses.
  const double exp_cutoff = std::exp(cutoff - max_lr);
  std::vector<double> x(M);
  double sum_x = 0.0;
  for (size_t i = 0; i < M; ++i) {
    x[i] = std::exp(log_ratios[start + i] - max_lr) - exp_cutoff;
    if (!std::isfinite(x[i])) return kNaN;
    sum_x += x[i];
  }

  const double N = (double)M;
  const double mean_x = sum_x / N;
  const size_t grid = 30 + (size_t)std::sqrt(N);
  const double xstar = x[(size_t)std::floor(N / 4.0 + 0.5) - 1];
  if (!(xstar > 0) || !(mean_x > 0)) return 0.0;
  const double flat_profile = N * (-std::log(mean_x) - 1.0);
  std::vector<double> theta(grid), profile(grid);
  for (size_t j = 0; j < grid; ++j) {
    theta[j] =
        1.0 / x.back() +
        (1.0 - std::sqrt((double)grid / ((double)j + 0.5))) / (3 * xstar);
    if (theta[j] * x.back() >= 1.0) {
      profile[j] = -std::numeric_limits<double>::infinity();
      continue;
    }
    if (std::fabs(theta[j]) * x.back() < 1e-12) {
      profile[j] = flat_profile;
      continue;
    }
    double mean = 0;
    for (double v : x) mean += std::log1p(-theta[j] * v);
    const double kj = mean / N;
    profile[j] =
        !(kj != 0.0) ? flat_profile : N * (std::log(-theta[j] / kj) - kj - 1);
  }
  const double top = *std::max_element(profile.begin(), profile.end());
  if (!std::isfinite(top)) return kNaN;
  double norm = 0, theta_hat = 0;
  for (size_t j = 0; j < grid; ++j) norm += std::exp(profile[j] - top);
  if (!(norm > 0.0) || !std::isfinite(norm)) return kNaN;
  for (size_t j = 0; j < grid; ++j)
    theta_hat += theta[j] * std::exp(profile[j] - top) / norm;
  if (!std::isfinite(theta_hat) || theta_hat * x.back() >= 1.0) return kNaN;

  double khat = 0;
  for (double v : x) khat += std::log1p(-theta_hat * v);
  khat /= N;
  const double prior_weight = 10.0;
  return khat * N / (N + prior_weight) +
         prior_weight * 0.5 / (N + prior_weight);
}

int64_t finite_draw_mean(const std::vector<std::vector<double>>& draws,
                         int64_t n, double* mean_out) {
  std::vector<double> sum((size_t)n, 0.0);
  int64_t n_finite = 0;
  for (const auto& draw : draws) {
    if ((int64_t)draw.size() != n)
      throw std::runtime_error("pathfinder returned a draw of the wrong size");
    if (!std::all_of(draw.begin(), draw.end(),
                     [](double v) { return std::isfinite(v); }))
      continue;
    for (int64_t j = 0; j < n; ++j) sum[(size_t)j] += draw[(size_t)j];
    ++n_finite;
  }
  if (n_finite > 0 && n > 0) {
    for (int64_t j = 0; j < n; ++j)
      mean_out[j] = sum[(size_t)j] / (double)n_finite;
  }
  return n_finite;
}

}  // namespace stanli
