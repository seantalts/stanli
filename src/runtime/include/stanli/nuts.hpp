#ifndef STANLI_NUTS_HPP
#define STANLI_NUTS_HPP

#include <stanli/algorithms.hpp>
#include <stanli/diagnose.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/threading.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

class WaRng;

enum class Metric { Unit, Diag, Dense };

// The chain generator's state (stan::rng_t, mixmax): its counter, its checksum
// and its rng_state_words() - 2 state words, in the order its stream operator
// writes them.
using RngState = std::vector<uint64_t>;
size_t rng_state_words();
RngState save_rng_state(WaRng& rng);
// Throws std::invalid_argument when the state is not one the generator can
// hold.
void restore_rng_state(WaRng& rng, const RngState& state);

// Where a chain stands after a run: everything a later run needs to continue
// it as if it had never stopped, apart from the inverse metric, which travels
// separately. Momentum is resampled at every transition, so it is not state.
struct ChainState {
  std::vector<double> q;  // the position after the last transition
  RngState rng;           // after that transition's generated quantities
  double step_size = 0;   // the nominal step size in use
};

struct NutsConfig {
  uint32_t seed = 0;
  // CmdStan's chain id, which is what makes chain c of a run a different
  // stream of the same seed rather than a different seed:
  // create_rng(seed, id). CmdStan numbers chains from 1.
  int chain_id = defaults::kChainId;
  int warmup = defaults::kWarmup;
  int samples = defaults::kSamples;
  // Keep every `thin`-th post-warmup draw. `samples` counts transitions,
  // not kept draws, exactly as CmdStan's num_samples does, so a run with
  // thin=2 keeps samples/2 rows.
  int thin = defaults::kThin;
  double delta = defaults::kDelta;  // target acceptance statistic
  // CmdStan's `metric`. Unit takes no inv_metric.
  Metric metric = Metric::Diag;
  // Starting inverse metric: n values for Diag, n*n for Dense (symmetric, so
  // row- and column-major agree), null for the identity. Checked with
  // stan::services::util::validate_{diag,dense}_inv_metric.
  const double* inv_metric = nullptr;
  // CmdStan's `stepsize`: the starting step size, which also centres dual
  // averaging at log(10 * step_size).
  double step_size = defaults::kStepSize;
  // CmdStan's `stepsize_jitter`: each transition scales the step size by a
  // uniform factor in [1 - jitter, 1 + jitter]. 0 draws nothing from the
  // chain's generator, so it leaves every other draw unchanged.
  double stepsize_jitter = defaults::kStepsizeJitter;
  // CmdStan's dual averaging controls (`adapt gamma`, `kappa`, `t0`), with
  // its defaults.
  double gamma = defaults::kGamma;
  double kappa = defaults::kKappa;
  double t0 = defaults::kT0;
  // CmdStan's metric adaptation windows (`adapt init_buffer`, `term_buffer`,
  // `window`), with its defaults. Stan shrinks them, with a warning, when
  // warmup is too short for all three.
  int init_buffer = defaults::kInitBuffer;
  int term_buffer = defaults::kTermBuffer;
  int window = defaults::kWindow;
  // CmdStan's `adapt engaged`. When false no step size search or adaptation
  // runs, and warmup iterations are plain transitions.
  bool adapt = true;
  // With `adapt` true, false adapts only the step size and leaves the metric
  // as supplied. Ignored for the unit metric and when `adapt` is false.
  bool adapt_metric = true;
  // stan::mcmc::base_nuts defaults this to 5; CmdStan sets 10 and so must
  // we, or trajectories cap at 31 leapfrogs instead of 1023 and any model
  // needing deep trees is silently under-explored.
  int max_depth = defaults::kMaxDepth;
  // Emit warmup draws ahead of the sampling draws, as CmdStan's
  // save_warmup does. They are not draws from the posterior; they exist
  // to diagnose adaptation.
  bool save_warmup = false;
  // Initialization, on the UNCONSTRAINED scale. CmdStan draws
  // uniform(-init_radius, init_radius) and rejects any draw whose log
  // density or gradient is not finite, retrying up to 100 times; radius 0
  // means start at the origin (CmdStan's `init=0`), which gets one
  // attempt because retrying an identical point cannot help.
  double init_radius = defaults::kInitRadius;
  // An explicit starting point, or null. Length must be n_params(). The
  // unconstrained scale is the sampler's contract: a caller starting from
  // constrained values unconstrains them once, at its own boundary
  // (CompiledModel::transform_inits), rather than teaching every sampler
  // entry point a second kind of start.
  const double* init = nullptr;
  // Continue a chain instead of starting one: start exactly at resume->q,
  // with resume->rng as the generator state and resume->step_size as the step
  // size, skipping initialization. Requires warmup == 0 and adapt == false.
  const ChainState* resume = nullptr;
  // Post-warmup transitions done before this run. Thinning keeps transition
  // i when (sample_offset + i) % thin == 0, and progress refreshes count from
  // it, so a continued run keeps the schedule of one long run.
  int64_t sample_offset = 0;
  // Cooperative interruption. A chain reads `stop` before every transition
  // and returns the draws it has once it is set. `poll`, when present, is
  // asked on the chain's own thread about every 100 ms; a true answer sets
  // `stop` and ends the run.
  std::atomic<bool>* stop = nullptr;
  std::function<bool()> poll;
  // Streaming consumers can omit the returned unconstrained draw matrix.
  // Diagnostics and on_stored still receive every kept transition.
  bool retain_draws = true;
  // Called on the chain's own thread right after a draw is stored, with the
  // zero-based stored row index, unconstrained point, live chain RNG and
  // sampler diagnostics. Generated quantities advance this same RNG before
  // the next transition, as in CmdStan. A throw fails the chain.
  std::function<void(int64_t row, const double* q, WaRng& rng,
                     const SamplerRow& stats)>
      on_stored;
  // Send the sampler's own messages to emit_message, one block per chain and
  // transition, each line prefixed "Chain [id]": the "current Metropolis
  // proposal is about to be rejected" notice CmdStan prints when a check
  // throws mid-trajectory, and the adaptation-window warnings. Off, they are
  // dropped, as before.
  bool log_messages = false;
};

// One row per stored draw, in CmdStan's column order:
//   lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__,
//   divergent__, energy__
// This is the sampler-level oracle the gradient rig cannot be: comparing
// these against a CmdStan run catches configuration divergence (a wrong
// max tree depth, a wrong adaptation target) that pointwise gradient
// verification is structurally blind to.
struct SamplerStats {
  std::vector<SamplerRow> rows;
};

// Per-chain information that belongs to the run rather than to one stored
// draw. Diagnostic counts cover every post-warmup transition, including the
// ones thinning drops, and the two times are measured independently so a
// parallel multi-chain caller can report each chain honestly.
struct SamplingReport {
  double warmup_seconds = 0;
  double sampling_seconds = 0;
  int64_t n_divergent = 0;
  int64_t n_max_treedepth = 0;
  bool interrupted = false;
  // The sampler's nominal step size and inverse metric after warmup (the
  // values CmdStan writes as "Step size" and the adapted metric). inv_metric
  // is n values for Diag, n*n for Dense (column-major), empty for Unit.
  double step_size = 0;
  std::vector<double> inv_metric;
  // Post-warmup transitions this run completed, and the chain's state after
  // the last of them.
  int64_t sample_transitions = 0;
  ChainState end;
};

// Optional per-transition observer for streaming consumers (the browser
// worker's live plots): called after every transition with the phase and
// the current unconstrained point.
using DrawObserver =
    std::function<void(int64_t i, bool warmup, const double* q)>;

// Optional lightweight observer for console progress. Unlike DrawObserver it
// does not expose the position, so multi-chain execution can queue the small
// event and dispatch it on the calling thread. `i` is zero-based within the
// current phase and the callback runs after that transition completes.
// `n_divergent` and `n_max_treedepth` count the post-warmup transitions so
// far, as SamplingReport does at the end; both are zero during warmup.
using ProgressObserver = std::function<void(
    int64_t i, bool warmup, int64_t n_divergent, int64_t n_max_treedepth)>;

// Throws std::invalid_argument when cfg's metric, inv_metric and step_size
// are unusable for an n-parameter model. run_nuts calls this first.
void validate_metric_config(const NutsConfig& cfg, int64_t n_params);

// NUTS over the executor's log_prob_grad with the metric cfg.metric
// (stan::mcmc::adapt_{unit,diag,dense}_e_nuts). Returns one unconstrained
// parameter vector per stored draw. `stats`, when non-null, receives one row
// per stored draw.
std::vector<std::vector<double>> run_nuts(Executor& ex, const NutsConfig& cfg,
                                          SamplerStats* stats = nullptr,
                                          const DrawObserver& observe = {},
                                          const ProgressObserver& progress = {},
                                          SamplingReport* report = nullptr);

// ---- multi-chain -----------------------------------------------------------

struct ChainResult {
  std::vector<std::vector<double>> draws;
  SamplerStats stats;
  SamplingReport report;
  // Empty on success. A chain that fails does not take the run down with
  // it -- CmdStan reports a failed chain and keeps the others -- so the
  // caller decides what a partial run is worth.
  std::string error;
};

// Called on the thread that invoked run_nuts_chains, never on a sampler
// worker. `chain` is the zero-based index into the supplied executor list.
using ChainProgressObserver =
    std::function<void(int chain, int64_t i, bool warmup, int64_t n_divergent,
                       int64_t n_max_treedepth)>;

// Called on the chain's OWN thread as each draw is stored, for every chain.
using StoredDrawWriter =
    std::function<void(int chain, int64_t row, const double* q, WaRng& rng,
                       const SamplerRow& stats)>;

// CmdStan-style refresh selection. `i` is zero-based within the phase. The
// first transition, every `refresh`-th transition within the phase, and the
// phase's final transition are reported.
bool should_report_progress(const NutsConfig& cfg, int64_t i, bool warmup,
                            int refresh);

// Run one chain per executor. Chain c uses create_rng(seed, chain_id + c),
// which is CmdStan's convention, so a matched seed means a matched stream
// per chain. Each executor must be distinct: the arenas are per-evaluation
// mutable state.
//
// n_threads <= 1 runs sequentially. Larger values are honoured only on a
// thread_safe_build(); elsewhere they are clamped to 1, because the
// alternative is a wrong answer rather than a slow one.
//
// `poll` is asked on the calling thread about every 100 ms; a true answer
// stops every chain after its current transition.
//
// `inits`, when non-null, holds one unconstrained starting point per chain,
// chain-major with n_params values each; it replaces cfg.init for every
// chain and runs under the same threading as the draw-from-radius case.
// `inv_metrics`, when non-null, is the same for the starting inverse metric:
// chain-major, n_params values per chain for Diag or n_params^2 for Dense,
// replacing cfg.inv_metric. `resumes`, when non-null, holds one ChainState per
// chain and replaces cfg.resume.
std::vector<ChainResult> run_nuts_chains(
    const std::vector<Executor*>& execs, const NutsConfig& cfg,
    int n_threads = 1, const ChainProgressObserver& progress = {},
    int progress_refresh = 1, const std::function<bool()>& poll = {},
    const StoredDrawWriter& write = {}, const double* inits = nullptr,
    const double* inv_metrics = nullptr, const ChainState* resumes = nullptr);

// Build `n` executors over the same compiled graph, copying it out of an
// already-bound one. The caller keeps ownership; `src` is not modified.
// Data and constant fills are already in the graph's slot values, so the
// copies come out bound.
std::vector<std::unique_ptr<Executor>> clone_executors(const Executor& src,
                                                       int n);

// The exact starting point run_nuts draws for (seed, chain_id): CmdStan's
// stream via create_rng, uniform(-init_radius, init_radius), finite log
// density and gradient required, up to 100 attempts. The init is the
// first thing run_nuts consumes from its fresh generator, so a fresh
// generator here reproduces it byte for byte. This is what lets a
// sampler comparison start every sampler from the SAME point: init
// policy belongs to the service layer (stan::services::util::initialize
// in Stan's stack), not to any one sampler, so every sampler this
// runtime drives shares this one. Throws as run_nuts does when no
// acceptable point is found.
std::vector<double> cmdstan_init_point(Executor& ex, uint32_t seed,
                                       int chain_id, double init_radius,
                                       const double* init);

}  // namespace stanli

#endif
