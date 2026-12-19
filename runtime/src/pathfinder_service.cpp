// Single-path Pathfinder as an algorithm service: constrained rows written
// through the service's own generator, like the other entry points of
// algorithms.hpp.
//
// Multi-path remains held until a Stan release fixes the out-of-bounds read
// in multi-path resampling.
#include <stanli/algorithms.hpp>

#include "pathfinder_single.hpp"
#include "service_model.hpp"

#include <memory>
#include <string>

namespace stanli {

int64_t pathfinder_max_draws(const PathfinderRunConfig& cfg) {
  return cfg.num_paths == 1 && cfg.num_draws >= 1 ? (int64_t)cfg.num_draws : 0;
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
  if (refuse(cfg.num_paths != 1,
             "multi-path Pathfinder is not available in this version: Stan "
             "2.40's multi-path service reads past the end of an array while "
             "resampling. Use num_paths = 1 for single-path Pathfinder."))
    return out;

  const detail::ServiceHooks hooks{&host.names, host.row, host.poll};
  detail::ServiceModel model(ex, hooks);
  detail::SinkLogger logger(host.log);
  detail::RowCollector rows(3);  // lp_approx__, lp__, path__
  const size_t ncols = model.n_columns();
  rows.set_columns(ncols);

  detail::PathfinderHooks ph;
  ph.log_prob_elbo = [&](const Eigen::VectorXd& q) {
    return model.log_prob_value(q);
  };
  ph.log_prob_opt = [&](const Eigen::VectorXd& q) {
    return model.log_prob_value(q);
  };
  ph.value_and_grad = [&](const Eigen::VectorXd& q, double& lp,
                          Eigen::VectorXd& g) {
    model.value_and_grad(q, lp, g);
  };
  ph.write_row = [&](stan::rng_t& rng, const Eigen::VectorXd& q, double* row) {
    model.write_row(rng, q.data(), row, true);
  };
  ph.n_columns = ncols;
  ph.check_interrupt = [&] { model.check_interrupt(); };
  ph.on_draw = [&](double lp_approx, double lp, double path_id,
                   const double* row) {
    const double lead[3] = {lp_approx, lp, path_id};
    rows.push(lead, row, ncols);
  };

  detail::run_service(out, logger, "pathfinder", [&] {
    const int rc = detail::run_pathfinder_single(
        ex, ph, cfg.inits, cfg.seed, (unsigned int)cfg.chain_id,
        cfg.init_radius, cfg.history_size, cfg.init_alpha, cfg.tol_obj,
        cfg.tol_rel_obj, cfg.tol_grad, cfg.tol_rel_grad, cfg.tol_param,
        cfg.max_lbfgs_iters, cfg.num_elbo_draws, cfg.num_draws,
        /*save_iterations=*/false, logger, cfg.calculate_lp, cfg.refresh);
    if (host.poll && host.poll()) throw detail::Interrupted{};
    return rc;
  });
  if (out.return_code != 0 || out.interrupted) return out;
  out.n_columns = (int64_t)ncols;
  out.n_rows = (int64_t)rows.rows();
  out.lp.resize(rows.rows());
  out.lp_approx.resize(rows.rows());
  out.path.resize(rows.rows());
  for (size_t i = 0; i < rows.rows(); ++i) {
    out.lp_approx[i] = rows.lead(i, 0);
    out.lp[i] = rows.lead(i, 1);
    out.path[i] = rows.lead(i, 2);
  }
  out.values = std::move(rows.values());
  return out;
}

}  // namespace stanli
