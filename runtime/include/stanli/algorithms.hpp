// Stan's inference algorithms other than NUTS: fixed_param, Laplace
// sampling, single-path Pathfinder, and ADVI.
//
// Each is Stan's own service (stan/services/) run on the executor through a
// model adapter that behaves like a generated Stan model: rejections throw,
// and generated quantities draw from the service's generator in the
// service's order, so a seed names the run it names in CmdStan. Nothing here
// reimplements a method.
//
// Unlike run_nuts and run_pathfinder, these return CONSTRAINED rows: the
// services interleave generated-quantity draws with their own, so the rows
// have to be written as the service goes.
//
// The C layer checks argument ranges (the stanli_*_opts_check functions in
// capi.h) before calling these; they refuse only what stanli cannot do.
#ifndef STANLI_ALGORITHMS_HPP
#define STANLI_ALGORITHMS_HPP

#include <stanli/stanlir_model_runner.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace stanli {

// Canonical algorithm defaults shared across C++ configs and C API *_opts_init.
namespace defaults {
inline constexpr uint32_t kSeed = 1;
inline constexpr int kChainId = 1;
inline constexpr int kChains = 4;
inline constexpr int kWarmup = 1000;
inline constexpr int kSamples = 1000;
inline constexpr int kThin = 1;
inline constexpr double kInitRadius = 2.0;
inline constexpr int kRefresh = 0;

// NUTS / HMC adaptation controls (CmdStan defaults).
inline constexpr double kDelta = 0.8;
inline constexpr int kMaxDepth = 10;
inline constexpr double kStepSize = 1.0;
inline constexpr double kStepsizeJitter = 0.0;
inline constexpr double kGamma = 0.05;
inline constexpr double kKappa = 0.75;
inline constexpr double kT0 = 10.0;
inline constexpr int kInitBuffer = 75;
inline constexpr int kTermBuffer = 50;
inline constexpr int kWindow = 25;

// WALNUTS controls.
inline constexpr int kWalnutsMaxStepHalvings = 5;
inline constexpr double kWalnutsMaxError = 2.0;
inline constexpr double kWalnutsInitStepSize = 1.0;

// Shared L-BFGS defaults (Optimize, single-path & multi-path Pathfinder).
inline constexpr int kLbfgsHistorySize = 5;
inline constexpr double kLbfgsInitAlpha = 0.001;
inline constexpr double kLbfgsTolObj = 1e-12;
inline constexpr double kLbfgsTolRelObj = 1e4;
inline constexpr double kLbfgsTolGrad = 1e-8;
inline constexpr double kLbfgsTolRelGrad = 1e7;
inline constexpr double kLbfgsTolParam = 1e-8;

// Pathfinder controls.
inline constexpr int kPathfinderNumDraws = 1000;
inline constexpr int kPathfinderNumElboDraws = 25;
inline constexpr int kPathfinderMaxLbfgsIters = 1000;
}  // namespace defaults

class WaRng;

// What a run needs from whoever owns the model.
struct AlgorithmHost {
  // The CSV columns, and the row that fills them at unconstrained `q`,
  // drawing generated quantities from `rng`. A domain_error is a rejected
  // row. With no row, the columns are the unconstrained parameters.
  std::vector<std::string> names;
  std::function<void(const double* q, double* out, WaRng& rng)> row;
  // What the service logs: level 0 info, 1 warning, 2 error.
  std::function<void(int level, const std::string& text)> log;
  // Pathfinder only: called for each recorded L-BFGS iterate (iter, lp).
  std::function<void(int32_t iter, double lp)> path;
  // Asked on the calling thread about every 100 ms; true stops the run.
  std::function<bool()> poll;
};

struct AlgorithmResult {
  int64_t n_columns = 0;
  int64_t n_rows = 0;
  // Row-major, n_columns per draw.
  std::vector<double> values;
  // Per draw, where the algorithm has them: the model's log density at the
  // draw, the approximation's, and the Pathfinder path the draw came from.
  std::vector<double> lp;
  std::vector<double> lp_approx;
  std::vector<double> path;
  // ADVI only: the columns at the mean of the approximation.
  std::vector<double> mean;
  // Pathfinder only: selection and Pareto-k summary metadata.
  double khat = std::numeric_limits<double>::quiet_NaN();
  int32_t selected_iter = -1;
  double selected_elbo = std::numeric_limits<double>::quiet_NaN();
  double elapsed_ms = 0.0;
  int return_code = 0;  // 0 = success
  bool interrupted = false;
  std::string message;

  int64_t rows() const {
    return n_columns > 0 ? (int64_t)values.size() / n_columns : n_rows;
  }
};

// ---- fixed_param -----------------------------------------------------------
// The parameters stay at the starting point; only generated quantities move.
struct FixedParamConfig {
  uint32_t seed = defaults::kSeed;
  int chain_id = defaults::kChainId;
  int samples = defaults::kSamples;
  int thin = defaults::kThin;
  double init_radius = defaults::kInitRadius;
  const double* init = nullptr;      // unconstrained, or null for random
  int refresh = defaults::kRefresh;  // log progress every `refresh` draws
};

// One chain. stan::services::sample::fixed_param.
AlgorithmResult run_fixed_param(Executor& ex, const AlgorithmHost& host,
                                const FixedParamConfig& cfg);

// ---- Laplace ---------------------------------------------------------------
struct LaplaceConfig {
  uint32_t seed = defaults::kSeed;
  int draws = defaults::kSamples;
  // CmdStan's jacobian flag, as OptimizeConfig::jacobian: the mode must
  // come from an optimize with the same setting, and the executor's
  // program must match it.
  bool jacobian = true;
  bool calculate_lp = true;
  int refresh = defaults::kRefresh;
};

// Draws from the normal approximation at `mode` (unconstrained, usually
// run_optimize's). stan::services::laplace_sample. lp is log_p__, lp_approx
// is log_q__.
AlgorithmResult run_laplace(Executor& ex, const AlgorithmHost& host,
                            const double* mode, const LaplaceConfig& cfg);

// ---- Pathfinder -----------------------------------------------------------
// Single-path and multi-path Pathfinder (without save_single_paths; Stan
// 2.41's multi-path service still reads out of bounds when save_single_paths
// is enabled, and this API never writes separate single-path outputs).
struct PathfinderRunConfig {
  uint32_t seed = defaults::kSeed;
  int chain_id = defaults::kChainId;  // Stan's stride_id
  int num_paths = 1;                  // >= 1
  int num_draws = defaults::kPathfinderNumDraws;
  int num_psis_draws =
      defaults::kPathfinderNumDraws;  // multi-path resampled draws
  int num_elbo_draws = defaults::kPathfinderNumElboDraws;
  int max_lbfgs_iters = defaults::kPathfinderMaxLbfgsIters;
  int history_size = defaults::kLbfgsHistorySize;
  double init_alpha = defaults::kLbfgsInitAlpha;
  double tol_obj = defaults::kLbfgsTolObj;
  double tol_rel_obj = defaults::kLbfgsTolRelObj;
  double tol_grad = defaults::kLbfgsTolGrad;
  double tol_rel_grad = defaults::kLbfgsTolRelGrad;
  double tol_param = defaults::kLbfgsTolParam;
  double init_radius = defaults::kInitRadius;
  // n_params unconstrained values, or null.
  const double* inits = nullptr;
  bool psis_resample = true;  // multi-path PSIS resampling toggle
  bool calculate_lp = true;
  int refresh = defaults::kRefresh;
};

// The maximum rows a run under `cfg` returns, or 0 for options the run would
// refuse (or if num_paths * num_draws overflows int64_t).
int64_t pathfinder_max_draws(const PathfinderRunConfig& cfg);

// Pure-double single-path and multi-path Pathfinder matching Stan 2.41's
// !save_single_paths behavior.
AlgorithmResult run_pathfinder_paths(Executor& ex, const AlgorithmHost& host,
                                     const PathfinderRunConfig& cfg);

// ---- ADVI ------------------------------------------------------------------
struct VariationalConfig {
  uint32_t seed = defaults::kSeed;
  int chain_id = defaults::kChainId;
  bool fullrank = false;
  int iter = 10000;
  int grad_samples = 1;
  int elbo_samples = 100;
  double eta = 1.0;
  bool adapt_engaged = true;
  int adapt_iter = 50;
  double tol_rel_obj = 0.01;
  int eval_elbo = 100;
  int output_samples = defaults::kSamples;
  double init_radius = defaults::kInitRadius;
  const double* init = nullptr;  // unconstrained, or null for random
};

// stan::services::experimental::advi::meanfield / fullrank. lp is log_p__,
// lp_approx is log_g__.
AlgorithmResult run_variational(Executor& ex, const AlgorithmHost& host,
                                const VariationalConfig& cfg);

}  // namespace stanli

#endif
