#ifndef STANLI_WALNUTS_HPP
#define STANLI_WALNUTS_HPP

#include <stanli/stanlir_model_runner.hpp>
#include <stanli/nuts.hpp>  // DrawObserver, ProgressObserver, shared with NUTS

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace stanli {

// WALNUTS: within-orbit adaptive step-length NUTS (arXiv:2506.18746),
// via the vendored walnutpie implementation. Where NUTS picks one step
// size per chain and lives with it, WALNUTS halves the step within a
// trajectory wherever the local error demands it, which is what makes
// funnel-like geometry tractable without cranking delta.
struct WalnutsConfig {
  uint32_t seed = 0;
  int chain_id = defaults::kChainId;
  int warmup = defaults::kWarmup;
  int samples = defaults::kSamples;
  // Trajectory doublings cap, the analogue of NUTS max_depth.
  int max_depth = defaults::kMaxDepth;
  // Within-trajectory step control: a macro step may be cut in half up
  // to this many times, and the joint density may drift at most
  // max_error nats across a macro step before halving kicks in.
  int max_step_halvings = defaults::kWalnutsMaxStepHalvings;
  double max_error = defaults::kWalnutsMaxError;
  // Initial macro step size; warmup's Adam optimizer adapts it.
  double init_step_size = defaults::kWalnutsInitStepSize;
  // Initialization on the unconstrained scale, same contract as
  // NutsConfig: uniform(-init_radius, init_radius) with finite lp and
  // gradient required, or an explicit point.
  double init_radius = defaults::kInitRadius;
  const double* init = nullptr;
  // Optional cooperative interruption, matching NutsConfig: `stop` is read
  // across chains and `poll` is asked periodically; setting `stop` or
  // returning true abandons the run cleanly and sets *interrupted (when
  // non-null).
  std::atomic<bool>* stop = nullptr;
  std::function<bool()> poll;
  bool* interrupted = nullptr;
  // Streaming consumers can omit the returned unconstrained draw matrix.
  // `stats`, `on_stored`, `observe`, and `progress` still receive every draw.
  bool retain_draws = true;
  // Streaming C callers that did not request walnuts_stats can omit retaining
  // per-draw {rev_fail__, max_halvings__} rows in WalnutsExtraStats.
  bool retain_extra_rows = true;
  // Called on the chain's own thread right after a post-warmup draw is
  // produced, before `observe` and `progress`. A throw fails the chain.
  std::function<void(int64_t row, const double* q, const SamplerRow& stats)>
      on_stored;
};

// Per-chain WALNUTS-specific outputs alongside the 7 standard SamplerStats
// columns: adapted diagonal inverse mass matrix, per-draw
// {rev_fail__, max_halvings__}, and split warmup/sampling wall times.
struct WalnutsExtraStats {
  std::vector<double> inv_metric;
  std::vector<WalnutsExtraRow> extra_rows;
  double warmup_seconds = 0.0;
  double sampling_seconds = 0.0;
};

// Runs adaptive-walnuts warmup then fixed-parameter WALNUTS sampling.
// Returns one unconstrained parameter vector per stored draw (empty when
// `cfg.retain_draws` is false). `stats`, when non-null, receives per-draw rows
// shaped like SamplerStats with WALNUTS's diagnostics (see walnuts.cpp).
// `extra`, when non-null, receives WALNUTS-specific diagnostics, adapted
// inverse metric, and split timing.
std::vector<std::vector<double>> run_walnuts(
    Executor& ex, const WalnutsConfig& cfg, SamplerStats* stats = nullptr,
    const DrawObserver& observe = {}, const ProgressObserver& progress = {},
    WalnutsExtraStats* extra = nullptr);

// ---- multi-chain -----------------------------------------------------------

// Called on the chain's OWN thread as each post-warmup draw is stored.
using WalnutsStoredDrawWriter = std::function<void(
    int chain, int64_t row, const double* q, const SamplerRow& stats)>;

struct WalnutsChainResult {
  std::vector<std::vector<double>> draws;
  SamplerStats stats;
  WalnutsExtraStats extra;
  double seconds = 0.0;
  bool interrupted = false;
  // Empty on success. A chain that fails records its message here and leaves
  // the remaining chains intact, matching ChainResult in nuts.hpp.
  std::string error;
};

// Run one WALNUTS chain per executor using the same parallel chain runner as
// run_nuts_chains(). Chain c uses (seed, chain_id + c) for both initialization
// and transitions, producing bitwise-identical draws for any n_threads.
// `observe`, when non-null, is forwarded only when execs.size() == 1.
std::vector<WalnutsChainResult> run_walnuts_chains(
    const std::vector<Executor*>& execs, const WalnutsConfig& cfg,
    int n_threads = 1, const ChainProgressObserver& progress = {},
    int progress_refresh = 1, const std::function<bool()>& poll = {},
    const WalnutsStoredDrawWriter& write = {}, const double* inits = nullptr,
    const DrawObserver& observe = {});

}  // namespace stanli

#endif
