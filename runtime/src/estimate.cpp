#include <stanli/estimate.hpp>

#include <stanli/rng_draw.hpp>

#include "initialize.hpp"
#include "service_model.hpp"

#include <stan/optimization/bfgs.hpp>

#include <sstream>

namespace stanli {

namespace {

// The executor's program decides whether the density has the Jacobian
// (ExecutorModel ignores the flag); `jacobian` names the same choice to
// Stan's optimizer, as CmdStan's optimize does.
template <bool jacobian>
int run_lbfgs(ExecutorModel& model, std::vector<double>& cont,
              const OptimizeConfig& cfg, detail::ThrottledPoll& poll,
              double* lp_out, std::string* msg) {
  using Optimizer =
      stan::optimization::BFGSLineSearch<ExecutorModel,
                                         stan::optimization::LBFGSUpdate<>,
                                         double, Eigen::Dynamic, jacobian>;
  std::vector<int> disc;
  std::stringstream ss;
  Optimizer opt(model, cont, disc, &ss);
  opt.get_qnupdate().set_history_size(cfg.history_size);
  opt._ls_opts.alpha0 = cfg.init_alpha;
  opt._conv_opts.tolAbsF = cfg.tol_obj;
  opt._conv_opts.tolRelF = cfg.tol_rel_obj;
  opt._conv_opts.tolAbsGrad = cfg.tol_grad;
  opt._conv_opts.tolRelGrad = cfg.tol_rel_grad;
  opt._conv_opts.tolAbsX = cfg.tol_param;
  opt._conv_opts.maxIts = cfg.iter;

  int ret = 0;
  while (ret == 0) {
    poll.check();
    ret = opt.step();
    // The optimizer's own message stream carries the line-search
    // diagnostics; keep the last of them for a failure report.
    if (!ss.str().empty()) {
      *msg = ss.str();
      ss.str("");
    }
  }
  opt.params_r(cont);
  // BFGSLineSearch::logp() already returns -(curr_f()), so it IS the log
  // density; negating it again would report the objective the optimizer
  // minimizes rather than the lp the caller asked for.
  *lp_out = opt.logp();
  // A positive code is a convergence condition (a satisfied tolerance);
  // only a negative one is a failure.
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
  ExecutorModel model(ex);
  WaRng rng(cfg.seed, (unsigned)cfg.chain_id);
  std::vector<double> cont((size_t)ex.n_params());
  initialize_point(ex, rng.gen(), cfg.init_radius, cfg.init, cont.data());

  detail::ThrottledPoll poll(&host.poll);
  try {
    poll.check();
    out.return_code =
        cfg.jacobian
            ? run_lbfgs<true>(model, cont, cfg, poll, &out.lp, &out.message)
            : run_lbfgs<false>(model, cont, cfg, poll, &out.lp, &out.message);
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
