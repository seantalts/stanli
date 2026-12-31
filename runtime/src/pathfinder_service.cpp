// Single-path and multi-path Pathfinder as an algorithm service: constrained
// rows written through the service's own generator, like the other entry
// points of algorithms.hpp.
//
// Runs Stan's pure-double single-path algorithm without pulling in
// stan/math/rev or TBB. For num_paths > 1, implements Stan 2.41's
// !save_single_paths multi-path aggregation and PSIS resampling (no
// save_single_paths API is exposed, since Stan 2.41's multi.hpp still reads
// past the end of psis_draw_idxs when save_single_paths is true).
#include <stanli/algorithms.hpp>
#include <stanli/estimate.hpp>
#include <stanli/rejection.hpp>

#include "pathfinder_single.hpp"
#include "service_model.hpp"

#include <boost/random/discrete_distribution.hpp>
#include <boost/random/variate_generator.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

namespace {

// Pure-double port of stan::services::psis::psis_weights (psis.hpp), also
// returning the fitted Pareto shape k-hat. Returns false if there are no
// finite weights to resample from.
bool compute_psis_weights(const std::vector<double>& log_ratios,
                          stan::callbacks::logger& logger,
                          std::vector<double>& weights_out, double& khat_out) {
  khat_out = std::numeric_limits<double>::quiet_NaN();
  const size_t n = log_ratios.size();
  weights_out.clear();
  if (n == 0) return false;
  double max_lr = -std::numeric_limits<double>::infinity();
  for (double v : log_ratios) {
    if (std::isnan(v)) return false;
    if (v > max_lr) max_lr = v;
  }
  if (!std::isfinite(max_lr)) return false;

  std::vector<double> llr(n);
  for (size_t i = 0; i < n; ++i) llr[i] = log_ratios[i] - max_lr;

  const double S = static_cast<double>(n);
  size_t tail_len = static_cast<size_t>(std::min(0.2 * S, 3.0 * std::sqrt(S)));
  if (tail_len >= n) tail_len = 0;

  if (tail_len >= 5) {
    const size_t top_size = tail_len + 1;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t)top_size, idx.end(),
                      [&](size_t a, size_t b) {
                        return llr[a] > llr[b] || (llr[a] == llr[b] && a < b);
                      });
    // Sort the top (tail_len + 1) indices ascending by llr to match psis.hpp.
    idx.resize(top_size);
    std::reverse(idx.begin(), idx.end());
    const double cutoff = llr[idx[0]];
    const double tail_min = llr[idx[1]];
    const double tail_max = llr[idx[tail_len]];
    const double eps_diff = tail_max - tail_min;
    if (eps_diff <= std::numeric_limits<double>::min() * 10.0) {
      logger.warn(
          std::string("In PSIS Weight Calculation: Difference between the "
                      "tails is ") +
          std::to_string(eps_diff) +
          " which is too small for estimating the generalized Pareto values. "
          "Returning non-Pareto smoothed weights.");
    } else if (std::isfinite(cutoff)) {
      const double exp_cutoff = std::exp(cutoff);
      std::vector<double> x(tail_len);
      double sum_x = 0.0;
      bool x_ok = true;
      for (size_t i = 0; i < tail_len; ++i) {
        x[i] = std::exp(llr[idx[i + 1]]) - exp_cutoff;
        if (!std::isfinite(x[i])) {
          x_ok = false;
          break;
        }
        sum_x += x[i];
      }
      double k = std::numeric_limits<double>::quiet_NaN();
      double sigma = std::numeric_limits<double>::quiet_NaN();
      if (x_ok) {
        const double N = static_cast<double>(tail_len);
        const size_t q1_idx =
            static_cast<size_t>(std::floor(N / 4.0 + 0.5)) - 1;
        const double x_1st_qt = x[q1_idx];
        if (x_1st_qt > x[0] && x.back() > 0.0 && sum_x > 0.0) {
          const double mean_x = sum_x / N;
          const double flat_profile = N * (-std::log(mean_x) - 1.0);
          const size_t M = 30 + static_cast<size_t>(std::floor(std::sqrt(N)));
          std::vector<double> theta(M), l_theta(M);
          for (size_t j = 0; j < M; ++j) {
            const double tj =
                1.0 / x.back() +
                (1.0 - std::sqrt(static_cast<double>(M) /
                                 (static_cast<double>(j) + 0.5))) /
                    (3.0 * x_1st_qt);
            theta[j] = tj;
            if (tj * x.back() >= 1.0) {
              l_theta[j] = -std::numeric_limits<double>::infinity();
              continue;
            }
            if (std::fabs(tj) * x.back() < 1e-12) {
              l_theta[j] = flat_profile;
              continue;
            }
            double sum_log = 0.0;
            for (double v : x) sum_log += std::log1p(-tj * v);
            const double kj = sum_log / N;
            l_theta[j] = !(kj != 0.0) ? flat_profile
                                      : N * (std::log(-tj / kj) - kj - 1.0);
          }
          const double top = *std::max_element(l_theta.begin(), l_theta.end());
          if (std::isfinite(top)) {
            double norm = 0.0, theta_hat = 0.0;
            for (size_t j = 0; j < M; ++j) norm += std::exp(l_theta[j] - top);
            if (norm > 0.0 && std::isfinite(norm)) {
              for (size_t j = 0; j < M; ++j)
                theta_hat += theta[j] * std::exp(l_theta[j] - top) / norm;
              if (std::isfinite(theta_hat) && theta_hat * x.back() < 1.0 &&
                  theta_hat != 0.0) {
                double sum_log = 0.0;
                for (double v : x) sum_log += std::log1p(-theta_hat * v);
                const double k_raw = sum_log / N;
                sigma = -k_raw / theta_hat;
                const double a = 10.0;
                k = k_raw * N / (N + a) + a * 0.5 / (N + a);
              }
            }
          }
        }
      }
      if (std::isfinite(k) && std::isfinite(sigma)) {
        khat_out = k;
        const double N = static_cast<double>(tail_len);
        for (size_t i = 0; i < tail_len; ++i) {
          const double p = (static_cast<double>(i) + 0.5) / N;
          const double q = (k == 0.0)
                               ? (-sigma * std::log1p(-p))
                               : (sigma * std::expm1(-k * std::log1p(-p)) / k);
          llr[idx[i + 1]] = std::log(q + exp_cutoff);
        }
        if (k > 0.7) {
          std::stringstream s;
          s << "Pareto k value (" << std::setprecision(2) << k
            << ") is greater than 0.7. Importance resampling was not able to "
            << "improve the approximation, which may indicate that the "
            << "approximation itself is poor.";
          logger.warn(s.str());
        }
      } else {
        logger.warn(
            "In PSIS Weight Calculation: At least a quarter of the importance "
            "ratios in the tail are equal to the smallest one, which is too "
            "many for estimating the generalized Pareto values. Returning "
            "non-Pareto smoothed weights.");
      }
    }
  }

  weights_out.resize(n);
  double wsum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double w = (llr[i] < 0.0) ? std::exp(llr[i]) : 1.0;
    if (!std::isfinite(w) || w < 0.0) return false;
    weights_out[i] = w;
    wsum += w;
  }
  return wsum > 0.0 && std::isfinite(wsum);
}

}  // namespace

int64_t pathfinder_max_draws(const PathfinderRunConfig& cfg) {
  if (cfg.num_paths < 1 || cfg.num_draws < 1) return 0;
  if (cfg.num_paths == 1) return static_cast<int64_t>(cfg.num_draws);
  if (!cfg.psis_resample || !cfg.calculate_lp) {
    const int64_t np = static_cast<int64_t>(cfg.num_paths);
    const int64_t nd = static_cast<int64_t>(cfg.num_draws);
    if (np > std::numeric_limits<int64_t>::max() / nd) return 0;
    return np * nd;
  }
  return cfg.num_psis_draws >= 1 ? static_cast<int64_t>(cfg.num_psis_draws) : 0;
}

AlgorithmResult run_pathfinder_paths(Executor& ex, const AlgorithmHost& host,
                                     const PathfinderRunConfig& cfg) {
  AlgorithmResult out;
  const auto refuse = [&out](bool bad, const char* message) {
    if (!bad) return false;
    out.return_code = 1;
    out.message = message;
    return true;
  };
  if (refuse(cfg.num_paths > 1 && ex.n_params() < 1,
             "multi-path pathfinder requires at least 1 parameter"))
    return out;
  if (refuse(cfg.num_paths < 1, "num_paths must be at least 1")) return out;
  if (refuse(cfg.num_draws < 1, "num_draws must be at least 1")) return out;
  if (refuse(cfg.num_paths > 1 && cfg.psis_resample && cfg.calculate_lp &&
                 cfg.num_psis_draws < 1,
             "num_psis_draws must be at least 1"))
    return out;
  if (refuse(pathfinder_max_draws(cfg) < 1,
             "pathfinder draw count overflows int64_t"))
    return out;

  const detail::ServiceHooks hooks{&host.names, host.row, host.poll};
  detail::ServiceModel model(ex, hooks);
  detail::SinkLogger logger(host.log);
  const size_t ncols = model.n_columns();

  const auto lp_val = [&](const Eigen::VectorXd& q) {
    return model.log_prob_value(q);
  };
  const auto make_common_hooks = [&]() {
    detail::PathfinderHooks ph;
    ph.log_prob_elbo = lp_val;
    ph.log_prob_value = lp_val;
    ph.value_and_grad = [&](const Eigen::VectorXd& q, double& lp,
                            Eigen::VectorXd& g) {
      model.value_and_grad(q, lp, g);
    };
    ph.write_row = [&](stan::rng_t& rng, const Eigen::VectorXd& q,
                       double* row) {
      try {
        model.write_row(rng, q.data(), row, true);
      } catch (const std::domain_error&) {
        std::fill(row, row + ncols, std::numeric_limits<double>::quiet_NaN());
      }
    };
    ph.n_columns = ncols;
    ph.check_interrupt = [&] { model.check_interrupt(); };
    return ph;
  };

  if (cfg.num_paths == 1) {
    detail::RowCollector rows(3);  // lp_approx__, lp__, path__
    rows.set_columns(ncols);
    int best_iter = -1;
    double best_elbo = std::numeric_limits<double>::quiet_NaN();
    size_t path_count = 0;

    detail::PathfinderHooks ph = make_common_hooks();
    if (host.path) {
      ph.on_iter = [&](int rec, const Eigen::VectorXd& q) {
        const int iter = rec > 0 ? rec - 1 : 0;
        if ((size_t)iter != path_count) return;  // record 1 repeats record 0
        double lp = -std::numeric_limits<double>::infinity();
        try {
          lp = model.log_prob_value(q);
        } catch (const std::exception& e) {
          if (ends_run(e)) throw;
        }
        ++path_count;
        host.path((int32_t)iter, lp);
      };
    }
    ph.on_selection = [&](int iter, double elbo) {
      best_iter = iter;
      best_elbo = elbo;
    };
    ph.on_draw = [&](double lp_approx, double lp, double path_id,
                     const double* row) {
      if (host.poll && host.poll()) throw detail::Interrupted{};
      const double lead[3] = {lp_approx, lp, path_id};
      rows.push(lead, row, ncols);
    };

    const auto start = std::chrono::steady_clock::now();
    detail::run_service(out, logger, "pathfinder", [&] {
      const int rc = detail::run_pathfinder_single(
          ex, ph, cfg.inits, cfg.seed, (unsigned int)cfg.chain_id,
          cfg.init_radius, cfg.history_size, cfg.init_alpha, cfg.tol_obj,
          cfg.tol_rel_obj, cfg.tol_grad, cfg.tol_rel_grad, cfg.tol_param,
          cfg.max_lbfgs_iters, cfg.num_elbo_draws, cfg.num_draws,
          /*save_iterations=*/static_cast<bool>(host.path), logger,
          cfg.calculate_lp, cfg.refresh);
      if (host.poll && host.poll()) throw detail::Interrupted{};
      return rc;
    });
    out.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
    if (out.return_code != 0 || out.interrupted) return out;
    out.n_columns = (int64_t)ncols;
    out.n_rows = (int64_t)rows.rows();
    out.lp.resize(rows.rows());
    out.lp_approx.resize(rows.rows());
    out.path.resize(rows.rows());
    std::vector<double> ratios(rows.rows());
    for (size_t i = 0; i < rows.rows(); ++i) {
      out.lp_approx[i] = rows.lead(i, 0);
      out.lp[i] = rows.lead(i, 1);
      out.path[i] = rows.lead(i, 2);
      ratios[i] = out.lp[i] - out.lp_approx[i];
    }
    out.khat = pareto_khat(std::move(ratios));
    out.selected_elbo = best_elbo;
    out.selected_iter = (int32_t)best_iter;
    out.values = std::move(rows.values());
    return out;
  }

  // Multi-path Pathfinder (!save_single_paths, matching Stan 2.41 multi.hpp):
  // each path produces a fresh unconstrained proposal batch (no ELBO-batch
  // reuse), and constrained/GQ rows are generated post-selection with
  // duplicate-pick reuse so discarded candidates never consume GQ RNG.
  struct PathDraws {
    int path_iter = 0;
    unsigned int stride_id = 0;
    detail::pathfinder_impl::ElboEst est;
    int best_iter = -1;
    double best_elbo = -std::numeric_limits<double>::infinity();
  };
  std::vector<PathDraws> succeeded;
  succeeded.reserve((size_t)cfg.num_paths);
  const bool do_psis = cfg.psis_resample && cfg.calculate_lp;
  double khat = std::numeric_limits<double>::quiet_NaN();
  int best_iter = -1;
  double best_elbo = std::numeric_limits<double>::quiet_NaN();
  detail::RowCollector raw_rows(3);  // lp_approx__, lp__, path__
  raw_rows.set_columns(ncols);
  size_t raw_succeeded = 0;

  const auto constrain_into = [&](stan::rng_t& rng_local,
                                  const Eigen::VectorXd& u, double* dst) {
    try {
      model.write_row(rng_local, u.data(), dst, true);
    } catch (const std::domain_error&) {
      std::fill(dst, dst + ncols, std::numeric_limits<double>::quiet_NaN());
    }
  };

  const auto start = std::chrono::steady_clock::now();
  detail::run_service(out, logger, "pathfinder", [&] {
    for (int iter = 0; iter < cfg.num_paths; ++iter) {
      if (host.poll && host.poll()) throw detail::Interrupted{};
      PathDraws cur;
      cur.path_iter = iter;
      cur.stride_id = (unsigned int)cfg.chain_id + (unsigned int)iter;
      detail::PathfinderHooks ph = make_common_hooks();
      ph.on_selection = [&](int sel_iter, double sel_elbo) {
        cur.best_iter = sel_iter;
        cur.best_elbo = sel_elbo;
      };
      detail::RowCollector path_rows(3);
      path_rows.set_columns(ncols);
      if (!do_psis) {
        ph.on_draw = [&](double lp_approx, double lp, double path_id,
                         const double* row) {
          if (host.poll && host.poll()) throw detail::Interrupted{};
          const double lead[3] = {lp_approx, lp, path_id};
          path_rows.push(lead, row, ncols);
        };
      }
      const int rc = detail::run_pathfinder_single(
          ex, ph, cfg.inits, cfg.seed, cur.stride_id, cfg.init_radius,
          cfg.history_size, cfg.init_alpha, cfg.tol_obj, cfg.tol_rel_obj,
          cfg.tol_grad, cfg.tol_rel_grad, cfg.tol_param, cfg.max_lbfgs_iters,
          cfg.num_elbo_draws, cfg.num_draws, /*save_iterations=*/false, logger,
          cfg.calculate_lp, cfg.refresh, do_psis ? &cur.est : nullptr);
      if (rc != stan::services::error_codes::OK) {
        logger.error("Pathfinder iteration: " + std::to_string(iter) +
                     " failed.");
        continue;
      }
      if (!do_psis) {
        for (size_t i = 0; i < path_rows.rows(); ++i) {
          const double lead[3] = {path_rows.lead(i, 0), path_rows.lead(i, 1),
                                  path_rows.lead(i, 2)};
          const double* row =
              ncols > 0 ? path_rows.values().data() + i * ncols : nullptr;
          raw_rows.push(lead, row, ncols);
        }
        if (best_iter < 0 || cur.best_elbo > best_elbo) {
          best_iter = cur.best_iter;
          best_elbo = cur.best_elbo;
        }
        ++raw_succeeded;
      } else {
        succeeded.push_back(std::move(cur));
      }
    }
    if (host.poll && host.poll()) throw detail::Interrupted{};
    const size_t n_ok = do_psis ? succeeded.size() : raw_succeeded;
    if (n_ok == 0) {
      logger.error("No pathfinders ran successfully.");
      return stan::services::error_codes::SOFTWARE;
    }
    if (n_ok < (size_t)cfg.num_paths) {
      logger.warn("Only " + std::to_string(n_ok) + " of the " +
                  std::to_string(cfg.num_paths) + " pathfinders succeeded.");
    }
    if (!do_psis) {
      const size_t total = raw_rows.rows();
      out.lp_approx.resize(total);
      out.lp.resize(total);
      out.path.resize(total);
      std::vector<double> ratios(total);
      for (size_t i = 0; i < total; ++i) {
        out.lp_approx[i] = raw_rows.lead(i, 0);
        out.lp[i] = raw_rows.lead(i, 1);
        out.path[i] = raw_rows.lead(i, 2);
        ratios[i] = out.lp[i] - out.lp_approx[i];
      }
      khat = pareto_khat(std::move(ratios));
      out.n_columns = (int64_t)ncols;
      out.n_rows = (int64_t)total;
      out.values = std::move(raw_rows.values());
      return stan::services::error_codes::OK;
    }
    for (const auto& pd : succeeded) {
      if (best_iter < 0 || pd.best_elbo > best_elbo) {
        best_iter = pd.best_iter;
        best_elbo = pd.best_elbo;
      }
    }

    // Flatten fresh unconstrained draws across successful paths and apply PSIS.
    std::vector<std::pair<size_t, Eigen::Index>> draw_map;
    std::vector<double> lp_ratios;
    size_t total = 0;
    for (const auto& pd : succeeded)
      total += (size_t)pd.est.repeat_draws.cols();
    draw_map.reserve(total);
    lp_ratios.reserve(total);
    for (size_t p = 0; p < succeeded.size(); ++p) {
      const auto& pd = succeeded[p];
      const Eigen::Index n_draws = pd.est.repeat_draws.cols();
      for (Eigen::Index j = 0; j < n_draws; ++j) {
        draw_map.emplace_back(p, j);
        lp_ratios.push_back(pd.est.lp_mat(j, 1) - pd.est.lp_mat(j, 0));
      }
    }
    std::vector<double> weights;
    if (!compute_psis_weights(lp_ratios, logger, weights, khat)) {
      logger.error("PSIS resampling failed: no finite importance weights.");
      return stan::services::error_codes::SOFTWARE;
    }
    stan::rng_t rng =
        stan::services::util::create_rng(cfg.seed, (unsigned int)cfg.chain_id);
    using discrete_dist_t =
        boost::random::discrete_distribution<size_t, double>;
    boost::variate_generator<stan::rng_t&, discrete_dist_t> rand_idx(
        rng, discrete_dist_t(weights.cbegin(), weights.cend()));
    const size_t n_out = (size_t)cfg.num_psis_draws;
    std::vector<size_t> picks(n_out);
    for (size_t i = 0; i < n_out; ++i) picks[i] = rand_idx();
    std::sort(picks.begin(), picks.end());

    out.lp_approx.resize(n_out);
    out.lp.resize(n_out);
    out.path.resize(n_out);
    out.values.resize(n_out * ncols);
    std::vector<double> row_buf(ncols);
    size_t prev_p = succeeded.size();
    size_t prev_pick = total;
    stan::rng_t local_rng;
    for (size_t i = 0; i < n_out; ++i) {
      if (host.poll && host.poll()) throw detail::Interrupted{};
      const size_t pick = picks[i];
      const auto [p, j] = draw_map[pick];
      const auto& pd = succeeded[p];
      if (p != prev_p) {
        local_rng = stan::services::util::create_rng(cfg.seed, pd.stride_id);
        prev_p = p;
        prev_pick = total;
      }
      if (pick != prev_pick) {
        Eigen::VectorXd u = pd.est.repeat_draws.col(j);
        if (ncols > 0) constrain_into(local_rng, u, row_buf.data());
        prev_pick = pick;
      }
      out.lp_approx[i] = pd.est.lp_mat(j, 0);
      out.lp[i] = pd.est.lp_mat(j, 1);
      out.path[i] = static_cast<double>(pd.stride_id);
      if (ncols > 0)
        std::copy_n(row_buf.data(), ncols, out.values.data() + i * ncols);
    }
    out.n_columns = (int64_t)ncols;
    out.n_rows = (int64_t)n_out;
    return stan::services::error_codes::OK;
  });
  out.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  if (out.return_code != 0 || out.interrupted) return out;
  out.khat = khat;
  out.selected_elbo = best_elbo;
  out.selected_iter = (int32_t)best_iter;
  return out;
}

}  // namespace stanli
