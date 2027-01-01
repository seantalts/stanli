// WALNUTS over the executor's gradient, via the vendored walnutpie
// headers. This is the only C++20 translation unit in the runtime
// (walnutpie is written against concepts); it deliberately includes no
// stan-math, only the executor interface and Eigen, so the newer
// standard never touches the rest of the build.
#include <stanli/rejection.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/walnuts.hpp>
#include "chain_runner.hpp"
#include "service_poll.hpp"

#include <Eigen/Dense>

#include <walnutpie/adaptive_walnuts.hpp>
#include <walnutpie/config.hpp>
#include <walnutpie/walnuts.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace stanli {

namespace {

// walnutpie's model interface: a const callable setting logp and grad.
// Mutating the executor through a pointer keeps the callable const the
// way the LogpGrad concept wants; the arenas are per-evaluation state.
struct ExecLogpGrad {
  Executor* ex;
  std::atomic<bool>* stop = nullptr;
  detail::ThrottledPoll* throttle = nullptr;
  bool* stopped = nullptr;
  std::exception_ptr* pending_error = nullptr;
  int64_t* eval_count = nullptr;
  void operator()(const Eigen::VectorXd& x, double& logp,
                  Eigen::VectorXd& grad) const {
    const int64_t n = ex->n_params();
    auto reject = [&]() {
      logp = -std::numeric_limits<double>::infinity();
      grad.resize(n);
      grad.setZero();
    };
    if ((stopped != nullptr && *stopped) ||
        (stop != nullptr && stop->load(std::memory_order_relaxed))) {
      if (stopped != nullptr) *stopped = true;
      return reject();
    }
    if (throttle != nullptr) {
      bool requested = false;
      try {
        requested = throttle->stop_requested();
      } catch (...) {
        // Vendored walnutpie wraps this callable in `noexcept` catching only
        // std::exception; stash non-standard exceptions (and poll failures) to
        // rethrow cleanly outside the noexcept boundary instead of calling
        // std::terminate().
        if (pending_error != nullptr && !*pending_error)
          *pending_error = std::current_exception();
        if (stopped != nullptr) *stopped = true;
        return reject();
      }
      if (requested) {
        if (stopped != nullptr) *stopped = true;
        if (stop != nullptr) stop->store(true, std::memory_order_relaxed);
        return reject();
      }
    }
    for (int64_t i = 0; i < n; ++i) ex->params_data()[i] = x(i);
    grad.resize(n);
    // The catch matters when this callable is used directly (the step
    // search below); through walnutpie it also intercepts non-standard
    // exceptions before they can hit NoExceptLogpGrad's `noexcept`.
    if (eval_count != nullptr) ++(*eval_count);
    try {
      logp = ex->gradient(grad.data());
    } catch (const std::exception& e) {
      if (ends_run(e)) {
        if (pending_error != nullptr && !*pending_error)
          *pending_error = std::current_exception();
        if (stopped != nullptr) *stopped = true;
        return reject();
      }
      logp = -std::numeric_limits<double>::infinity();
    } catch (...) {
      if (pending_error != nullptr && !*pending_error)
        *pending_error = std::current_exception();
      if (stopped != nullptr) *stopped = true;
      return reject();
    }
    // walnutpie assumes the density throws or is finite: its acceptance
    // statistic is exp(-|logp - logp_next|), and a NaN there -- which
    // stanli's kernels produce freely, log of a negative is a NaN and
    // not an exception -- poisons the Adam step-size estimate for good,
    // surfacing as "macro_time must be in (0, inf)" at the end of
    // warmup. Out-of-support points therefore report exactly what
    // walnutpie's own exception path reports: -inf, zero gradient. A
    // non-finite gradient at a finite logp gets the same treatment,
    // because one more leapfrog step through it turns the position and
    // then the momentum into NaN anyway.
    if (!std::isfinite(logp) || !grad.allFinite()) reject();
  }
};

// The chain handler walnutpie calls back on: collects stored draws,
// per-draw stats, and forwards to the streaming and progress observers. Stats
// rows keep SamplerStats' 7-column CmdStan shape:
//   lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__, divergent__,
//   energy__
// WALNUTS-specific per-draw fields ({rev_fail__, max_halvings__}) go to
// `extra` when non-null.
struct CollectHandler {
  std::vector<std::vector<double>>* out;
  bool retain_draws = true;
  bool retain_extra_rows = true;
  SamplerStats* stats;
  WalnutsExtraStats* extra = nullptr;
  const DrawObserver* observe;
  const ProgressObserver* progress;
  const std::function<void(int64_t, const double*, const SamplerRow&)>*
      on_stored;
  bool* stopped = nullptr;
  const walnutpie::TransitionStats* last_stats = nullptr;
  int64_t* eval_count = nullptr;
  int max_depth = 10;
  int64_t n_div = 0;
  int64_t n_td = 0;
  int64_t warm_i = 0;
  int64_t samp_i = 0;
  double cur_step = std::numeric_limits<double>::quiet_NaN();

  void on_warmup(const Eigen::VectorXd& q, double /*lp*/, double step,
                 const Eigen::VectorXd& /*inv_mass*/) {
    if (stopped != nullptr && *stopped) return;
    cur_step = step;
    if (*observe) (*observe)(warm_i, true, q.data());
    if (*progress) (*progress)(warm_i, true, 0, 0);
    ++warm_i;
  }
  void on_warmup_complete(double step, const Eigen::VectorXd& /*inv_mass*/) {
    cur_step = step;
  }
  void on_sample(const Eigen::VectorXd& q, double lp) {
    if (stopped != nullptr && *stopped) return;
    if (retain_draws) out->emplace_back(q.data(), q.data() + q.size());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    double accept_stat = nan, treedepth = nan, n_leapfrog = nan,
           divergent = nan, energy = nan, rev_fail = nan, max_halvings = nan;
    if (last_stats != nullptr) {
      accept_stat = last_stats->accept_stat();
      treedepth = static_cast<double>(last_stats->depth);
      n_leapfrog =
          eval_count != nullptr ? static_cast<double>(*eval_count) : nan;
      divergent = last_stats->divergent ? 1.0 : 0.0;
      energy = last_stats->energy;
      rev_fail = last_stats->rev_fail ? 1.0 : 0.0;
      max_halvings = static_cast<double>(last_stats->max_halvings);
      if (last_stats->divergent) ++n_div;
      if (static_cast<int>(last_stats->depth) >= max_depth) ++n_td;
    }
    const SamplerRow row{lp,         accept_stat, cur_step, treedepth,
                         n_leapfrog, divergent,   energy};
    if (stats) stats->rows.push_back(row);
    if (extra && retain_extra_rows)
      extra->extra_rows.push_back({rev_fail, max_halvings});
    if (on_stored != nullptr && *on_stored) (*on_stored)(samp_i, q.data(), row);
    if (*observe) (*observe)(samp_i, false, q.data());
    if (*progress) (*progress)(samp_i, false, n_div, n_td);
    ++samp_i;
  }
  // walnutpie treats a throwing density as logp = -inf, which rejects the
  // point as NUTS does. An error that ends the run cannot leave walnutpie's
  // noexcept wrapper, so it is kept here and thrown after the transition.
  std::exception_ptr fatal = nullptr;
  void on_logp_exception(const Eigen::VectorXd& /*q*/,
                         const std::exception& e) noexcept {
    if (!fatal && ends_run(e)) fatal = std::current_exception();
  }
  void rethrow_fatal() const {
    if (fatal) std::rethrow_exception(fatal);
  }
};

}  // namespace

std::vector<std::vector<double>> run_walnuts(Executor& ex,
                                             const WalnutsConfig& cfg,
                                             SamplerStats* stats,
                                             const DrawObserver& observe,
                                             const ProgressObserver& progress,
                                             WalnutsExtraStats* extra) {
  const ActiveChainScope running;
  const int64_t n = ex.n_params();
  if (cfg.interrupted != nullptr) *cfg.interrupted = false;
  if (stats) stats->rows.clear();
  if (extra) {
    extra->inv_metric.clear();
    extra->extra_rows.clear();
    extra->warmup_seconds = 0.0;
    extra->sampling_seconds = 0.0;
  }
  bool stopped = false;
  detail::ThrottledPoll throttle(cfg.poll ? &cfg.poll : nullptr);
  std::vector<std::vector<double>> draws;
  const auto finish_interrupted = [&]() {
    if (cfg.interrupted != nullptr) *cfg.interrupted = true;
    return draws;
  };
  const auto check_stop = [&]() -> bool {
    if (stopped) return true;
    if (cfg.stop != nullptr && cfg.stop->load(std::memory_order_relaxed)) {
      stopped = true;
      return true;
    }
    if (throttle.stop_requested()) {
      stopped = true;
      if (cfg.stop != nullptr) cfg.stop->store(true, std::memory_order_relaxed);
      return true;
    }
    return false;
  };
  if (check_stop()) return finish_interrupted();

  // The sampler's generator, a distinct stream per (seed, chain) pair.
  // The INIT does not come from here -- it comes from the CmdStan stream
  // below, shared with run_nuts -- but WALNUTS's own consumption pattern
  // has no CmdStan analogue to match, so for the step search and the
  // transitions reproducibility per seed is the whole contract.
  std::seed_seq seq{cfg.seed, static_cast<uint32_t>(cfg.chain_id)};
  std::mt19937_64 rng(seq);

  // The SAME starting point run_nuts draws for this (seed, chain_id) --
  // CmdStan's stream, first acceptable draw. Init policy is the service
  // layer's, not any one sampler's, and sharing it is what makes a
  // NUTS-vs-WALNUTS run with a matched seed a controlled comparison: both
  // samplers start from the identical point, and how each handles a bad
  // one is visible rather than papered over. (An earlier version chose
  // the best of 16 candidates here, which hid walnutpie's tail-init
  // sensitivity from the comparison; that sensitivity is reported
  // upstream instead.)
  const std::vector<double> q0 =
      cmdstan_init_point(ex, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.init);
  if (check_stop()) return finish_interrupted();
  Eigen::VectorXd q =
      Eigen::Map<const Eigen::VectorXd>(q0.data(), (Eigen::Index)n);

  if (cfg.retain_draws) draws.reserve((size_t)cfg.samples);
  int64_t eval_count = 0;
  CollectHandler handler{
      &draws,   cfg.retain_draws, cfg.retain_extra_rows, stats,   extra,
      &observe, &progress,        &cfg.on_stored,        &stopped};
  handler.eval_count = &eval_count;
  handler.max_depth = cfg.max_depth;
  ExecLogpGrad logp_grad{
      &ex,      cfg.stop,       cfg.poll ? &throttle : nullptr,
      &stopped, &handler.fatal, &eval_count};

  // Stan's find_reasonable_epsilon, on the unit metric: one leapfrog step
  // from the init, double or halve until the Hamiltonian error crosses
  // log(2). WALNUTS needs this MORE than NUTS does: NUTS's progressive
  // sampling still moves off a divergent trajectory's partial tree, but a
  // WALNUTS extension whose energy error survives max_step_halvings
  // simply fails, so a chain whose step is far too large for its
  // neighborhood does not move at all and Adam only learns from the ~1%
  // per iteration it drifts. From a tail init that deadlock lasted the
  // whole warmup.
  double step0 = cfg.init_step_size;
  {
    std::normal_distribution<double> stdnorm(0.0, 1.0);
    Eigen::VectorXd rho(n);
    for (int64_t i = 0; i < n; ++i) rho(i) = stdnorm(rng);
    double lp_q;
    Eigen::VectorXd g(n);
    logp_grad(q, lp_q, g);
    handler.rethrow_fatal();
    if (check_stop()) return finish_interrupted();
    const double h0 = lp_q - 0.5 * rho.squaredNorm();
    const auto h_err = [&](double step) {
      Eigen::VectorXd r = rho + 0.5 * step * g;
      Eigen::VectorXd q2 = q + step * r;
      double lp2;
      Eigen::VectorXd g2(n);
      logp_grad(q2, lp2, g2);
      r += 0.5 * step * g2;
      return (lp2 - 0.5 * r.squaredNorm()) - h0;
    };
    const double thresh = std::log(2.0);
    const bool shrink = !(std::fabs(h_err(step0)) < thresh);
    handler.rethrow_fatal();
    if (check_stop()) return finish_interrupted();
    constexpr double kMaxStep = 1e7;
    constexpr double kMinStep = 1e-16;
    for (int it = 0; it < 60; ++it) {
      if (check_stop()) return finish_interrupted();
      const double err = std::fabs(h_err(step0));
      handler.rethrow_fatal();
      if (check_stop()) return finish_interrupted();
      if (shrink ? (err < thresh) : (!(err <= thresh))) break;
      const double next = step0 * (shrink ? 0.5 : 2.0);
      if (shrink ? (next < kMinStep) : (next > kMaxStep)) break;
      step0 = next;
    }
    if (check_stop()) return finish_interrupted();
    // Growing overshoots by construction: the loop stops at the first
    // step past the threshold, so hand back the last one under it.
    if (!shrink) step0 *= 0.5;
  }

  const walnutpie::SamplingConfig sampling_cfg =
      walnutpie::SamplingConfigBuilder{}
          .min_max_iter((size_t)cfg.samples, (size_t)cfg.samples)
          .max_trajectory_doublings((size_t)cfg.max_depth)
          .max_step_halvings((size_t)cfg.max_step_halvings)
          .max_hamiltonian_error(cfg.max_error)
          .build();

  // Warmup itself stays walnutpie's algorithm, untouched: only the two
  // inputs its API asks the caller for -- the starting position and the
  // starting step -- are chosen more carefully above.
  const walnutpie::InitChainConfig init_cfg(step0, q, Eigen::VectorXd::Ones(n));
  const walnutpie::WarmupConfig warmup_cfg =
      walnutpie::WarmupConfigBuilder{}
          .min_max_iter((size_t)cfg.warmup, (size_t)cfg.warmup)
          .build();
  walnutpie::AdaptiveWalnuts<ExecLogpGrad, std::mt19937_64, CollectHandler>
      adaptive(rng, handler, logp_grad, init_cfg, warmup_cfg, sampling_cfg);
  handler.rethrow_fatal();
  auto run_steps = [&](const int& count, auto&& step) {
    for (int i = 0; i < count; ++i) {
      if (check_stop()) return false;
      eval_count = 0;
      step();
      handler.rethrow_fatal();
      if (check_stop()) return false;
    }
    return true;
  };
  const auto warmup_started = std::chrono::steady_clock::now();
  const bool warmup_ok = run_steps(cfg.warmup, adaptive);
  if (extra) {
    extra->warmup_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      warmup_started)
            .count();
  }
  if (!warmup_ok) return finish_interrupted();

  // sampler() freezes the adapted step size, mass matrix, and micro-step
  // floor, and fires on_warmup_complete; the draws it produces are the
  // Markov chain.
  auto sampler = adaptive.sampler();
  handler.rethrow_fatal();
  if (extra) {
    const Eigen::VectorXd& inv_m = sampler.inverse_mass_matrix_diagonal();
    extra->inv_metric.assign(inv_m.data(), inv_m.data() + inv_m.size());
  }
  handler.last_stats = &sampler.last_stats();
  const auto sampling_started = std::chrono::steady_clock::now();
  const bool sampling_ok = run_steps(cfg.samples, sampler);
  if (extra) {
    extra->sampling_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      sampling_started)
            .count();
  }
  if (!sampling_ok) return finish_interrupted();

  return draws;
}

std::vector<WalnutsChainResult> run_walnuts_chains(
    const std::vector<Executor*>& execs, const WalnutsConfig& cfg,
    int n_threads, const ChainProgressObserver& progress, int progress_refresh,
    const std::function<bool()>& poll, const WalnutsStoredDrawWriter& write,
    const double* inits, const DrawObserver& observe) {
  const size_t n_chains = execs.size();
  std::vector<WalnutsChainResult> out(n_chains);
  std::atomic<bool> local_stop{false};
  std::atomic<bool>* const stop = cfg.stop ? cfg.stop : &local_stop;

  const auto run_one = [&](size_t c, const ProgressObserver& one_progress,
                           const std::function<bool()>& chain_poll) {
    WalnutsConfig cc = cfg;
    cc.chain_id = cfg.chain_id + (int)c;
    if (inits) cc.init = inits + (int64_t)c * execs[c]->n_params();
    cc.stop = stop;
    cc.poll = chain_poll;
    cc.interrupted = &out[c].interrupted;
    if (write)
      cc.on_stored = [&write, c](int64_t row, const double* q,
                                 const SamplerRow& stats) {
        write((int)c, row, q, stats);
      };
    const DrawObserver chain_observe = n_chains == 1 ? observe : DrawObserver{};
    const auto started = std::chrono::steady_clock::now();
    try {
      out[c].draws =
          run_walnuts(*execs[c], cc, cc.retain_draws ? &out[c].stats : nullptr,
                      chain_observe, one_progress, &out[c].extra);
    } catch (const std::exception& e) {
      out[c].error = e.what();
    }
    out[c].seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started)
                         .count();
  };

  detail::run_chains_parallel(
      n_chains, n_threads, stop, progress,
      [&](int64_t i, bool warmup) {
        return detail::should_report_chain_progress(
            cfg.warmup, cfg.samples, 0, i, warmup, progress_refresh);
      },
      poll, run_one);
  return out;
}

}  // namespace stanli
