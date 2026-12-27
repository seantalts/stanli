#include <stanli/estimate.hpp>

#include <stanli/rng_draw.hpp>

#include "initialize.hpp"
#include "pathfinder_single.hpp"
#include "pure_bfgs.hpp"
#include "pure_executor_model.hpp"
#include "service_poll.hpp"

#include <sstream>

namespace stanli {

namespace {

// The executor's program alone decides whether the density has the
// Jacobian: has_jacobian_setting() is the only check.
int run_lbfgs(PureExecutorModel& model, std::vector<double>& cont,
              const OptimizeConfig& cfg, detail::ThrottledPoll& poll,
              double* lp_out, std::string* msg) {
  // Reuse Pathfinder's ExecutorAdaptor<const PathfinderHooks> instantiation so
  // BFGSMinimizer/WolfeLineSearch/LBFGSUpdate are compiled once in the runtime.
  detail::PathfinderHooks hooks;
  hooks.value_and_grad = [&](const Eigen::VectorXd& q, double& lp,
                             Eigen::VectorXd& grad) {
    model.value_and_grad(q, lp, grad);
  };
  using Adaptor = pure_opt::ExecutorAdaptor<const detail::PathfinderHooks>;
  using Optimizer =
      pure_opt::BFGSMinimizer<Adaptor, stan::optimization::LBFGSUpdate<>,
                              double, Eigen::Dynamic>;
  std::stringstream ss;
  Optimizer opt(Adaptor(hooks, &ss));
  opt.get_qnupdate().set_history_size(cfg.history_size);
  opt._ls_opts.alpha0 = cfg.init_alpha;
  opt._conv_opts.tolAbsF = cfg.tol_obj;
  opt._conv_opts.tolRelF = cfg.tol_rel_obj;
  opt._conv_opts.tolAbsGrad = cfg.tol_grad;
  opt._conv_opts.tolRelGrad = cfg.tol_rel_grad;
  opt._conv_opts.tolAbsX = cfg.tol_param;
  opt._conv_opts.maxIts = cfg.iter;
  opt.initialize(cont);

  int ret = 0;
  while (ret == 0) {
    poll.check();
    ret = opt.step();
    if (!ss.str().empty()) {
      *msg = ss.str();
      ss.str("");
    }
  }
  const Eigen::VectorXd& cx = opt.curr_x();
  cont.assign(cx.data(), cx.data() + cx.size());
  *lp_out = -opt.curr_f();
  return ret < 0 ? ret : 0;
}

}  // namespace

std::string jacobian_mismatch(const char* algorithm, bool jacobian) {
  return std::string(algorithm) +
         " with jacobian = " + (jacobian ? "true" : "false") +
         " needs the log density compiled for that setting; this executor's " +
         "program " + (jacobian ? "leaves out" : "includes") +
         " the Jacobian terms";
}

OptimizeResult run_optimize(Executor& ex, const AlgorithmHost& host,
                            const OptimizeConfig& cfg) {
  OptimizeResult out;
  if (!ex.model().has_jacobian_setting(cfg.jacobian)) {
    out.return_code = 1;
    out.message = jacobian_mismatch("optimize", cfg.jacobian);
    return out;
  }
  PureExecutorModel model(ex);
  WaRng rng(cfg.seed, (unsigned)cfg.chain_id);
  std::vector<double> cont((size_t)ex.n_params());

  detail::ThrottledPoll poll(&host.poll);
  try {
    poll.check();
    initialize_point(ex, rng.gen(), cfg.init_radius, cfg.init, cont.data(),
                     [&] { poll.check(); });
    out.return_code = run_lbfgs(model, cont, cfg, poll, &out.lp, &out.message);
  } catch (const detail::Interrupted&) {
    out.interrupted = true;
    return out;
  }
  out.unconstrained = cont;
  if (host.row) {
    out.names = host.names;
    out.values.assign(host.names.size(), 0.0);
    host.row(cont.data(), out.values.data(), rng);
  }
  return out;
}

}  // namespace stanli
