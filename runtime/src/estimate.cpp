#include <stanli/estimate.hpp>

#include <stanli/rng_draw.hpp>

#include "initialize.hpp"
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
  pure_opt::LbfgsObjective obj;
  obj.value_and_grad_fn = [&](const Eigen::VectorXd& q, double& lp,
                              Eigen::VectorXd& grad) {
    model.value_and_grad(q, lp, grad);
  };
  std::stringstream ss;
  pure_opt::LbfgsOptions opts;
  opts.history_size = cfg.history_size;
  opts.init_alpha = cfg.init_alpha;
  opts.tol_obj = cfg.tol_obj;
  opts.tol_rel_obj = cfg.tol_rel_obj;
  opts.tol_grad = cfg.tol_grad;
  opts.tol_rel_grad = cfg.tol_rel_grad;
  opts.tol_param = cfg.tol_param;
  opts.max_iters = cfg.iter;
  using Adaptor = pure_opt::ExecutorAdaptor<const pure_opt::LbfgsObjective>;
  using Optimizer =
      pure_opt::BFGSMinimizer<Adaptor, stan::optimization::LBFGSUpdate<>,
                              double, Eigen::Dynamic>;
  Optimizer opt(Adaptor(obj, &ss));
  pure_opt::configure_lbfgs(opt, opts);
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
