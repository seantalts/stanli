// Point estimates and variational draws: L-BFGS, Laplace, and Pathfinder.
//
// All three are stan's own services (stan/services/optimize/,
// stan/services/pathfinder/) driven through the same ExecutorModel the
// sampler uses. They are algorithms over a log density and its gradient,
// which the executor already provides, so nothing here reimplements a
// method -- it supplies the model concept the services expect and
// collects what they write.
//
// Pathfinder matters twice: as a deliverable, and as the modern answer to
// "where should the chains start", which is what NutsConfig::init takes.
#ifndef STANLI_ESTIMATE_HPP
#define STANLI_ESTIMATE_HPP

#include <stanli/algorithms.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace stanli {

struct OptimizeConfig {
  uint32_t seed = defaults::kSeed;
  int chain_id = defaults::kChainId;
  int iter = 2000;
  // CmdStan's jacobian flag. True maximizes the posterior density of the
  // unconstrained parameters (the mode that laplace and pathfinder use);
  // false leaves out the Jacobian of the change of variables, giving the
  // penalized maximum likelihood that CmdStan's optimize finds by default.
  // The executor's program must match (ModelProgram::has_jacobian_setting;
  // the C API picks it), and run_optimize refuses one that does not.
  bool jacobian = true;
  double init_alpha = defaults::kLbfgsInitAlpha;
  double tol_obj = defaults::kLbfgsTolObj;
  double tol_rel_obj = defaults::kLbfgsTolRelObj;
  double tol_grad = defaults::kLbfgsTolGrad;
  double tol_rel_grad = defaults::kLbfgsTolRelGrad;
  double tol_param = defaults::kLbfgsTolParam;
  int history_size = defaults::kLbfgsHistorySize;
  double init_radius = defaults::kInitRadius;
  const double* init = nullptr;  // unconstrained, or null for random
};

struct OptimizeResult {
  double lp = 0;
  std::vector<double> unconstrained;  // the mode, on the sampler's scale
  std::vector<double> values;         // every CSV column at that point
  std::vector<std::string> names;
  int return_code = 0;  // 0 = converged
  // host.poll asked to stop; nothing else in the result is set.
  bool interrupted = false;
  std::string message;
};

// L-BFGS, the same one CmdStan's `optimize` runs. The start and the row at
// the mode draw from one stream, create_rng(seed, chain_id), as CmdStan's
// do; host.names and host.row give that row. host.poll is asked between
// iterations.
OptimizeResult run_optimize(Executor& ex, const AlgorithmHost& host,
                            const OptimizeConfig& cfg);

// Why an executor cannot run `algorithm` with CmdStan's jacobian flag set
// to `jacobian` (ModelProgram::has_jacobian_setting is false).
std::string jacobian_mismatch(const char* algorithm, bool jacobian);

// ---- Pathfinder ------------------------------------------------------------
// Single path, with unconstrained draws, the L-BFGS path and k-hat: what
// NUTS initialization and a live view of the climb need. The same single
// path returning constrained rows the way CmdStan writes them is
// run_pathfinder_paths in algorithms.hpp. Multi-path Pathfinder is held
// there, for the reason given in pathfinder_service.cpp.

struct PathfinderConfig {
  uint32_t seed = defaults::kSeed;
  // Pathfinder's `stride_id`, which is CmdStan's chain id: it selects the
  // rng stream, so a matched (seed, chain_id) puts Pathfinder on the same
  // starting point run_nuts and run_walnuts use.
  int chain_id = defaults::kChainId;
  int num_draws = defaults::kPathfinderNumDraws;
  int num_elbo_draws = defaults::kPathfinderNumElboDraws;
  int num_iterations = defaults::kPathfinderMaxLbfgsIters;
  int history_size = defaults::kLbfgsHistorySize;
  double init_alpha = defaults::kLbfgsInitAlpha;
  double tol_obj = defaults::kLbfgsTolObj;
  double tol_rel_obj = defaults::kLbfgsTolRelObj;
  double tol_grad = defaults::kLbfgsTolGrad;
  double tol_rel_grad = defaults::kLbfgsTolRelGrad;
  double tol_param = defaults::kLbfgsTolParam;
  double init_radius = defaults::kInitRadius;
  const double* init = nullptr;  // unconstrained, or null for random
  // Asked between L-BFGS iterations about every 100 ms; true abandons the
  // run, which then reports `interrupted`.
  std::function<bool()> poll;
};

// One point on the L-BFGS path. `iter` 0 is the starting point.
struct PathIterate {
  int iter = 0;
  double lp = 0;
};

// Called as each iterate is reached, for a live view of the climb.
using PathObserver = std::function<void(const PathIterate&)>;

struct PathfinderResult {
  // Unconstrained, one vector per draw, the orientation run_nuts returns.
  std::vector<std::vector<double>> draws;
  std::vector<double> lp;         // the model's log density at each draw
  std::vector<double> lp_approx;  // the normal approximation's, at each draw
  std::vector<PathIterate> path;
  // Index into `path` of the iterate whose approximation maximised the
  // ELBO, and that ELBO. -1 and NaN when the run failed before choosing.
  int selected_iter = -1;
  double selected_elbo = 0;
  // Pareto shape of the importance ratios lp - lp_approx. Above 0.7 the
  // weights have no usable variance and the draws should not be trusted.
  double khat = 0;
  double elapsed_ms = 0;
  int return_code = 0;  // 0 = success
  bool interrupted = false;
  std::string message;
};

PathfinderResult run_pathfinder(Executor& ex, const PathfinderConfig& cfg,
                                const PathObserver& observe = {});

// Compute the mean of draws whose coordinates are all finite (whole-row
// filtering). Returns the count of finite rows (0 if none) and writes the
// mean into `mean_out` when `n > 0` and at least one finite row exists.
// Throws std::runtime_error if any draw row has size != n.
int64_t finite_draw_mean(const std::vector<std::vector<double>>& draws,
                         int64_t n, double* mean_out);

// Zhang & Stephens (2009) profile-likelihood fit of a generalized Pareto
// to the largest min(0.2 S, 3 sqrt(S)) of `log_ratios`, returning the
// shape. NaN when there are too few points to fit. This is the tail
// diagnostic from the PSIS paper (arXiv:1507.02646).
double pareto_khat(std::vector<double> log_ratios);

}  // namespace stanli

#endif
