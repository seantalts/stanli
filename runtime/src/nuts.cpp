#include <stanli/eigen_instances.hpp>  // first: see the header
#include <stanli/nuts.hpp>

#include <stanli/math_checks.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/row_kernel.hpp>
#include "initialize.hpp"
#include "pure_executor_model.hpp"
#include "pure_nuts.hpp"
#include "service_poll.hpp"
#include "x87_control.hpp"

#include <stan/callbacks/logger.hpp>
#include <stan/mcmc/stepsize_adapter.hpp>
#include <stan/services/util/create_rng.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <sstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

namespace stanli {

namespace {

void validate_diag_inv_metric(const Eigen::VectorXd& inv_metric,
                              stan::callbacks::logger& logger) {
  try {
    stanli::checks::check_finite("check_finite", "inv_metric", inv_metric);
    stanli::checks::check_positive("check_positive", "inv_metric", inv_metric);
  } catch (const std::domain_error&) {
    logger.error("Inverse Euclidean metric not positive definite.");
    throw std::domain_error("Initialization failure");
  }
}

void validate_dense_inv_metric(const Eigen::MatrixXd& inv_metric,
                               stan::callbacks::logger& logger) {
  try {
    if (inv_metric.size() > 0)
      stanli::checks::check_pos_definite("check_pos_definite", "inv_metric",
                                         inv_metric);
  } catch (const std::domain_error&) {
    logger.error("Inverse Euclidean metric not positive definite.");
    throw std::domain_error("Initialization failure");
  }
}

struct RecordingLogger : stan::callbacks::logger {
  std::string message;
  void error(const std::string& m) override {
    if (!message.empty()) message += " ";
    message += m;
  }
};

class ChainLogger : public stan::callbacks::logger {
 public:
  ChainLogger(bool enabled, int chain_id)
      : enabled_(enabled),
        prefix_("Chain [" + std::to_string(chain_id) + "] ") {}
  ~ChainLogger() override {
    try {
      flush();
    } catch (...) {
    }
  }

  void info(const std::string& m) override { add(m); }
  void info(const std::stringstream& m) override { add(m.str()); }
  void warn(const std::string& m) override { add(m); }
  void warn(const std::stringstream& m) override { add(m.str()); }
  void error(const std::string& m) override { add(m); }
  void error(const std::stringstream& m) override { add(m.str()); }
  void fatal(const std::string& m) override { add(m); }
  void fatal(const std::stringstream& m) override { add(m.str()); }

  void flush() {
    if (pending_.empty()) return;
    pending_.pop_back();
    std::string text;
    text.swap(pending_);
    emit_message(text);
  }

 private:
  void add(const std::string& m) {
    if (!enabled_) return;
    std::size_t at = 0;
    for (;;) {
      const std::size_t end = m.find('\n', at);
      const std::size_t len = (end == std::string::npos ? m.size() : end) - at;
      if (len > 0) pending_ += prefix_;
      pending_.append(m, at, len);
      pending_ += '\n';
      if (end == std::string::npos) break;
      at = end + 1;
    }
  }

  bool enabled_;
  std::string prefix_;
  std::string pending_;
};

// adapt_unit_e_nuts over a diagonal or dense metric: dual-averaging step
// size adaptation and no metric windows.
template <class Base>
class adapt_stepsize_only_nuts : public Base,
                                 public stan::mcmc::stepsize_adapter {
 public:
  using Base::Base;

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s = Base::transition(init_sample, logger);
    if (this->adapt_flag_)
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());
    return s;
  }

  void disengage_adaptation() noexcept {
    stan::mcmc::base_adapter::disengage_adaptation();
    this->stepsize_adaptation_.complete_adaptation(this->nom_epsilon_);
  }
};

template <class Sampler>
struct has_metric_windows : std::true_type {};
template <class Base>
struct has_metric_windows<adapt_stepsize_only_nuts<Base>> : std::false_type {};

struct NutsSamplerOps {
  bool has_metric_windows;
  bool has_inv_metric;
  void (*seed)(void*, const Eigen::VectorXd&);
  void (*set_inv_metric)(void*, const double*, Eigen::Index);
  void (*set_stepsize_params)(void*, double, double, double, double, double,
                              double, int);
  void (*set_window_params)(void*, int, int, int, int,
                            stan::callbacks::logger&);
  void (*engage_adaptation)(void*);
  void (*init_stepsize)(void*, stan::callbacks::logger&);
  stan::mcmc::sample (*transition)(void*, stan::mcmc::sample&,
                                   stan::callbacks::logger&);
  void (*get_sampler_params)(void*, std::vector<double>&);
  void (*disengage_adaptation)(void*);
  double (*get_nominal_stepsize)(void*);
  void (*copy_inv_metric)(void*, std::vector<double>&);
};

template <Metric M, class Sampler>
const NutsSamplerOps& nuts_sampler_ops() {
  static const NutsSamplerOps kOps{
      /*has_metric_windows=*/(M != Metric::Unit &&
                              has_metric_windows<Sampler>::value),
      /*has_inv_metric=*/(M != Metric::Unit),
      [](void* p, const Eigen::VectorXd& q) {
        static_cast<Sampler*>(p)->seed(q);
      },
      [](void* p, const double* m, Eigen::Index n) {
        if constexpr (M == Metric::Diag) {
          static_cast<Sampler*>(p)->set_metric(
              Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(m, n)));
        } else if constexpr (M == Metric::Dense) {
          static_cast<Sampler*>(p)->set_metric(
              Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(m, n, n)));
        } else {
          (void)p;
          (void)m;
          (void)n;
        }
      },
      [](void* p, double init_step, double jitter, double delta, double gamma,
         double kappa, double t0, int max_depth) {
        auto* s = static_cast<Sampler*>(p);
        s->set_nominal_stepsize(init_step);
        s->set_stepsize_jitter(jitter);
        auto& sa = s->get_stepsize_adaptation();
        sa.set_mu(std::log(10.0 * init_step));
        sa.set_delta(delta);
        sa.set_gamma(gamma);
        sa.set_kappa(kappa);
        sa.set_t0(t0);
        s->set_max_depth(max_depth);
      },
      [](void* p, int warmup, int init_buf, int term_buf, int window,
         stan::callbacks::logger& logger) {
        if constexpr (M != Metric::Unit && has_metric_windows<Sampler>::value) {
          static_cast<Sampler*>(p)->set_window_params(warmup, init_buf,
                                                      term_buf, window, logger);
        } else {
          (void)p;
          (void)warmup;
          (void)init_buf;
          (void)term_buf;
          (void)window;
          (void)logger;
        }
      },
      [](void* p) { static_cast<Sampler*>(p)->engage_adaptation(); },
      [](void* p, stan::callbacks::logger& logger) {
        static_cast<Sampler*>(p)->init_stepsize(logger);
      },
      [](void* p, stan::mcmc::sample& s, stan::callbacks::logger& logger) {
        return static_cast<Sampler*>(p)->transition(s, logger);
      },
      [](void* p, std::vector<double>& sp) {
        static_cast<Sampler*>(p)->get_sampler_params(sp);
      },
      [](void* p) { static_cast<Sampler*>(p)->disengage_adaptation(); },
      [](void* p) { return static_cast<Sampler*>(p)->get_nominal_stepsize(); },
      [](void* p, std::vector<double>& out) {
        if constexpr (M != Metric::Unit) {
          const auto& inv = static_cast<Sampler*>(p)->z().inv_e_metric_;
          out.assign(inv.data(), inv.data() + inv.size());
        } else {
          (void)p;
          (void)out;
        }
      },
  };
  return kOps;
}

std::vector<std::vector<double>> run_nuts_impl(
    Executor& ex, const NutsConfig& cfg, WaRng& chain_rng, void* sampler,
    const NutsSamplerOps& ops, SamplerStats* stats, const DrawObserver& observe,
    const ProgressObserver& progress, SamplingReport* report);

}  // namespace

size_t rng_state_words() { return (size_t)stan::rng_t::N + 2; }

namespace {

RngState engine_words(const stan::rng_t& engine) {
  std::ostringstream text;
  text << engine;
  std::istringstream in(text.str());
  uint64_t n = 0;
  RngState words(rng_state_words());
  in >> n;
  for (auto& w : words) in >> w;
  if (in.fail() || n != (uint64_t)stan::rng_t::N)
    throw std::logic_error("unexpected mixmax state text: " + text.str());
  return words;
}

}  // namespace

RngState save_rng_state(WaRng& rng) {
  RngState words = engine_words(rng.gen());
  // boost's mixmax reader refuses counter == N, the state whose next draw
  // refills the buffer. A copy that has made that draw holds the refilled
  // buffer at counter 2; the same buffer at counter 1 is the same stream.
  if (words[0] == (uint64_t)stan::rng_t::N) {
    stan::rng_t next = rng.gen();
    next();
    words = engine_words(next);
    words[0] = 1;
  }
  return words;
}

void restore_rng_state(WaRng& rng, const RngState& state) {
  if (state.size() != rng_state_words())
    throw std::invalid_argument("the RNG state has the wrong length");
  std::ostringstream text;
  text << stan::rng_t::N;
  for (uint64_t w : state) text << ' ' << w;
  std::istringstream in(text.str());
  stan::rng_t engine;
  in >> engine;
  if (in.fail()) throw std::invalid_argument("the RNG state is not valid");
  rng.gen() = engine;
}

void validate_metric_config(const NutsConfig& cfg, int64_t n_params) {
  if (!(cfg.step_size > 0) || !std::isfinite(cfg.step_size))
    throw std::invalid_argument("step_size must be positive and finite");
  if (cfg.metric == Metric::Unit) {
    if (cfg.inv_metric)
      throw std::invalid_argument("unit_e metric takes no inv_metric");
    return;
  }
  if (!cfg.inv_metric) return;
  RecordingLogger logger;
  try {
    if (cfg.metric == Metric::Diag) {
      validate_diag_inv_metric(
          Eigen::Map<const Eigen::VectorXd>(cfg.inv_metric, n_params), logger);
    } else {
      validate_dense_inv_metric(
          Eigen::Map<const Eigen::MatrixXd>(cfg.inv_metric, n_params, n_params),
          logger);
    }
  } catch (const std::domain_error& e) {
    throw std::invalid_argument(logger.message.empty() ? e.what()
                                                       : logger.message);
  }
}

std::vector<std::vector<double>> run_nuts(Executor& ex, const NutsConfig& cfg,
                                          SamplerStats* stats,
                                          const DrawObserver& observe,
                                          const ProgressObserver& progress,
                                          SamplingReport* report) {
  if (report) *report = SamplingReport{};
  validate_metric_config(cfg, ex.n_params());
  // Every chain counts while it runs, whether a chain pool, a sequential
  // run or another sampling call on another thread runs it, so that the
  // teams of all the chains in this process share the cores (row_threads).
  const ActiveChainScope running;
  using rng_t = stan::rng_t;
  PureExecutorModel model(ex);
  WaRng chain_rng(cfg.seed, cfg.chain_id);
  rng_t& rng = chain_rng.gen();
  switch (cfg.metric) {
    case Metric::Unit: {
      pure_mcmc::adapt_unit_e_nuts<PureExecutorModel, rng_t> sampler(model,
                                                                     rng);
      return run_nuts_impl(ex, cfg, chain_rng, &sampler,
                           nuts_sampler_ops<Metric::Unit, decltype(sampler)>(),
                           stats, observe, progress, report);
    }
    case Metric::Dense:
      if (cfg.adapt && !cfg.adapt_metric) {
        adapt_stepsize_only_nuts<
            pure_mcmc::dense_e_nuts<PureExecutorModel, rng_t>>
            sampler(model, rng);
        return run_nuts_impl(
            ex, cfg, chain_rng, &sampler,
            nuts_sampler_ops<Metric::Dense, decltype(sampler)>(), stats,
            observe, progress, report);
      } else {
        pure_mcmc::adapt_dense_e_nuts<PureExecutorModel, rng_t> sampler(model,
                                                                        rng);
        return run_nuts_impl(
            ex, cfg, chain_rng, &sampler,
            nuts_sampler_ops<Metric::Dense, decltype(sampler)>(), stats,
            observe, progress, report);
      }
    case Metric::Diag:
      break;
  }
  if (cfg.adapt && !cfg.adapt_metric) {
    adapt_stepsize_only_nuts<pure_mcmc::diag_e_nuts<PureExecutorModel, rng_t>>
        sampler(model, rng);
    return run_nuts_impl(ex, cfg, chain_rng, &sampler,
                         nuts_sampler_ops<Metric::Diag, decltype(sampler)>(),
                         stats, observe, progress, report);
  }
  pure_mcmc::adapt_diag_e_nuts<PureExecutorModel, rng_t> sampler(model, rng);
  return run_nuts_impl(ex, cfg, chain_rng, &sampler,
                       nuts_sampler_ops<Metric::Diag, decltype(sampler)>(),
                       stats, observe, progress, report);
}

namespace {

std::vector<std::vector<double>> run_nuts_impl(
    Executor& ex, const NutsConfig& cfg, WaRng& chain_rng, void* sampler,
    const NutsSamplerOps& ops, SamplerStats* stats, const DrawObserver& observe,
    const ProgressObserver& progress, SamplingReport* report) {
  using Clock = std::chrono::steady_clock;
  // CmdStan's generator, seeded CmdStan's way: same engine (mixmax in this
  // Stan version, ecuyer1988 in older ones -- create_rng is what tracks
  // that), same (0, 1, seed, chain) construction, chain 1 as the default
  // `id`. With the stream matched and the same draw order below, the
  // initial point is the same one CmdStan starts from.
  stan::rng_t& rng = chain_rng.gen();
  ChainLogger logger(cfg.log_messages, cfg.chain_id);

  const int64_t n = ex.n_params();
  Eigen::VectorXd q(n);

  // CmdStan draws uniform(-2, 2) on the unconstrained scale and REJECTS the
  // draw unless both the log density and its whole gradient are finite,
  // retrying up to 100 times (stan::services::util::initialize).
  if (cfg.resume) {
    if (cfg.warmup != 0 || cfg.adapt)
      throw std::invalid_argument(
          "a continued chain runs no warmup and no adaptation");
    if ((int64_t)cfg.resume->q.size() != n)
      throw std::invalid_argument(
          "the continued position has " + std::to_string(cfg.resume->q.size()) +
          " values, the model has " + std::to_string(n));
    if (!(cfg.resume->step_size > 0) || !std::isfinite(cfg.resume->step_size))
      throw std::invalid_argument(
          "the continued step size must be positive and finite");
    q = Eigen::Map<const Eigen::VectorXd>(cfg.resume->q.data(), n);
  } else {
    initialize_point(ex, rng, cfg.init_radius, cfg.init, q.data());
  }
  ops.seed(sampler, q);

  if (ops.has_inv_metric && cfg.inv_metric)
    ops.set_inv_metric(sampler, cfg.inv_metric, n);

  // Match CmdStan's service defaults, not base_hmc's 0.1 step size.
  // Initial dual averaging is centered on the requested step size BEFORE
  // init_stepsize searches; recentering on the result changes adaptation.
  const double initial_stepsize =
      cfg.resume ? cfg.resume->step_size : cfg.step_size;
  ops.set_stepsize_params(sampler, initial_stepsize, cfg.stepsize_jitter,
                          cfg.delta, cfg.gamma, cfg.kappa, cfg.t0,
                          cfg.max_depth);
  if (cfg.adapt) {
    if (ops.has_metric_windows)
      ops.set_window_params(sampler, cfg.warmup, cfg.init_buffer,
                            cfg.term_buffer, cfg.window, logger);
    ops.engage_adaptation(sampler);
    ops.init_stepsize(sampler, logger);
    logger.flush();
  }

  if (cfg.resume) restore_rng_state(chain_rng, cfg.resume->rng);

  stan::mcmc::sample s(q, 0, 0);

  const int thin = cfg.thin > 0 ? cfg.thin : 1;
  std::vector<std::vector<double>> draws;
  if (cfg.retain_draws)
    draws.reserve((size_t)((cfg.save_warmup ? cfg.warmup : 0) + cfg.samples) /
                      (size_t)thin +
                  1);
  int64_t stored = 0;
  if (stats) stats->rows.clear();

  Eigen::VectorXd qd(n);
  std::vector<double> sp;
  int64_t n_divergent = 0;
  int64_t n_max_treedepth = 0;
  int64_t sample_transitions = 0;
  // One transition, stored or not. Storing is what `keep` decides;
  // observing happens either way, because a progress consumer wants every
  // transition and a thinned run still passes through the ones it drops.
  const auto step = [&](int64_t i, bool warmup, bool keep) {
    s = ops.transition(sampler, s, logger);
    logger.flush();
    s.cont_params(qd);
    // The problem counts cover every post-warmup transition even when
    // thinning drops the row. Fetching the sampler parameters is
    // observational and does not touch the sampler RNG.
    const bool inspect = (keep && (stats || cfg.on_stored)) || !warmup;
    if (inspect) {
      sp.clear();
      ops.get_sampler_params(sampler, sp);
    }
    if (keep) {
      if (cfg.retain_draws) draws.emplace_back(qd.data(), qd.data() + n);
      if (stats || cfg.on_stored) {
        // get_sampler_params yields stepsize__, treedepth__, n_leapfrog__,
        // divergent__, energy__ in that order (stan::mcmc::base_nuts).
        const SamplerRow row{s.log_prob(),
                             s.accept_stat(),
                             sp.size() > 0 ? sp[0] : 0.0,
                             sp.size() > 1 ? sp[1] : 0.0,
                             sp.size() > 2 ? sp[2] : 0.0,
                             sp.size() > 3 ? sp[3] : 0.0,
                             sp.size() > 4 ? sp[4] : 0.0};
        if (stats) stats->rows.push_back(row);
        if (cfg.on_stored) cfg.on_stored(stored, qd.data(), chain_rng, row);
      }
      ++stored;
    }
    if (!warmup) {
      ++sample_transitions;
      if (sp.size() > 3 && sp[3] != 0.0) ++n_divergent;
      if (sp.size() > 1 && (int)sp[1] >= cfg.max_depth) ++n_max_treedepth;
      if (report) {
        report->n_divergent = n_divergent;
        report->n_max_treedepth = n_max_treedepth;
      }
    }
    if (observe) observe(i, warmup, qd.data());
    if (progress) progress(i, warmup, n_divergent, n_max_treedepth);
  };

  // Match Stan's timing boundary: initialization and stepsize search are
  // setup, not warmup transitions. In particular, warmup=0 should not report
  // model initialization as warmup time.
  detail::ThrottledPoll poll_throttle(cfg.poll ? &cfg.poll : nullptr);
  const auto stopping = [&]() {
    if (cfg.stop && cfg.stop->load()) return true;
    if (!poll_throttle.stop_requested()) return false;
    if (cfg.stop) cfg.stop->store(true);
    return true;
  };
  bool interrupted = false;

  const auto warmup_started = Clock::now();
  for (int i = 0; i < cfg.warmup && !interrupted; ++i) {
    if (stopping())
      interrupted = true;
    else
      step(i, true, cfg.save_warmup && (i % thin == 0));
  }
  const auto warmup_finished = Clock::now();
  if (report)
    report->warmup_seconds =
        std::chrono::duration<double>(warmup_finished - warmup_started).count();
  if (cfg.adapt) ops.disengage_adaptation(sampler);
  if (report) {
    report->step_size = ops.get_nominal_stepsize(sampler);
    if (ops.has_inv_metric) ops.copy_inv_metric(sampler, report->inv_metric);
  }
  const auto sampling_started = Clock::now();
  for (int i = 0; i < cfg.samples && !interrupted; ++i) {
    if (stopping())
      interrupted = true;
    else
      step(i, false, (cfg.sample_offset + i) % thin == 0);
  }
  if (report) {
    report->sampling_seconds =
        std::chrono::duration<double>(Clock::now() - sampling_started).count();
    report->interrupted = interrupted;
    report->sample_transitions = sample_transitions;
    s.cont_params(qd);
    report->end.q.assign(qd.data(), qd.data() + n);
    report->end.rng = save_rng_state(chain_rng);
    report->end.step_size = ops.get_nominal_stepsize(sampler);
  }
  return draws;
}

}  // namespace

std::vector<double> cmdstan_init_point(Executor& ex, uint32_t seed,
                                       int chain_id, double init_radius,
                                       const double* init) {
  stan::rng_t rng = stan::services::util::create_rng(seed, chain_id);
  std::vector<double> q((size_t)ex.n_params());
  initialize_point(ex, rng, init_radius, init, q.data());
  return q;
}

bool should_report_progress(const NutsConfig& cfg, int64_t i, bool warmup,
                            int refresh) {
  if (refresh <= 0) return false;
  const int64_t completed = i + 1;
  const int64_t phase_total = warmup ? cfg.warmup : cfg.samples;
  const int64_t numbered = warmup ? completed : cfg.sample_offset + completed;
  return completed == 1 || completed == phase_total || numbered % refresh == 0;
}

std::vector<std::unique_ptr<Executor>> clone_executors(const Executor& src,
                                                       int n) {
  std::vector<std::unique_ptr<Executor>> out;
  out.reserve((size_t)(n > 0 ? n : 0));
  for (int i = 0; i < n; ++i) out.push_back(std::make_unique<Executor>(src));
  return out;
}

std::vector<ChainResult> run_nuts_chains(
    const std::vector<Executor*>& execs, const NutsConfig& cfg, int n_threads,
    const ChainProgressObserver& progress, int progress_refresh,
    const std::function<bool()>& poll, const StoredDrawWriter& write,
    const double* inits, const double* inv_metrics, const ChainState* resumes) {
  const size_t n_chains = execs.size();
  std::vector<ChainResult> out(n_chains);
  std::atomic<bool> local_stop{false};
  std::atomic<bool>* const stop = cfg.stop ? cfg.stop : &local_stop;

  // One chain's work, by index. A chain that throws records its message
  // and leaves its draws empty rather than taking the run down: CmdStan
  // reports a failed chain and keeps the others, and a three-of-four run
  // is something the caller can decide about.
  const auto run_one = [&](size_t c, const ProgressObserver& one_progress,
                           const std::function<bool()>& chain_poll) {
    NutsConfig cc = cfg;
    cc.chain_id = cfg.chain_id + (int)c;
    if (inits) cc.init = inits + (int64_t)c * execs[c]->n_params();
    if (inv_metrics) {
      const int64_t n = execs[c]->n_params();
      cc.inv_metric =
          inv_metrics + (int64_t)c * (cfg.metric == Metric::Dense ? n * n : n);
    }
    if (resumes) cc.resume = resumes + c;
    cc.stop = stop;
    cc.poll = chain_poll;
    if (write)
      cc.on_stored = [&write, c](int64_t row, const double* q, WaRng& rng,
                                 const SamplerRow& stats) {
        write((int)c, row, q, rng, stats);
      };
    try {
      out[c].draws = run_nuts(*execs[c], cc, &out[c].stats, DrawObserver{},
                              one_progress, &out[c].report);
    } catch (const std::exception& e) {
      out[c].error = e.what();
    }
  };

  // Threads are honoured only where stan-math's autodiff stack is
  // thread_local. Everywhere else this clamps to sequential, because the
  // alternative is two chains silently sharing one nested var tape --
  // a wrong answer rather than a slow one.
  int threads = n_threads;
  if (threads > (int)n_chains) threads = (int)n_chains;
  if (!thread_safe_build()) threads = 1;

  if (threads <= 1) {
    std::exception_ptr progress_error;
    for (size_t c = 0; c < n_chains; ++c) {
      ProgressObserver one_progress;
      if (progress)
        one_progress = [&, c](int64_t i, bool warmup, int64_t ndiv,
                              int64_t ntd) {
          if (!should_report_progress(cfg, i, warmup, progress_refresh) ||
              progress_error)
            return;
          try {
            progress((int)c, i, warmup, ndiv, ntd);
          } catch (...) {
            progress_error = std::current_exception();
          }
        };
      run_one(c, one_progress, poll);
    }
    if (progress_error) std::rethrow_exception(progress_error);
    return out;
  }

  // A shared cursor rather than a static split: chains of the same model
  // still finish at different times (adaptation picks different
  // trajectories), so handing each thread a fixed third leaves cores idle.
  std::atomic<size_t> next{0};

  // The caller's poll runs on this thread, between progress events, so a
  // busy progress stream and a silent one both see it about every period.
  // It runs once before the pool starts as well: a stop that is already
  // pending is then seen by every chain ahead of its first transition.
  constexpr auto poll_period = std::chrono::milliseconds(100);
  detail::ThrottledPoll poll_throttle(poll ? &poll : nullptr);
  const auto maybe_poll = [&] {
    if (!stop->load() && poll_throttle.stop_requested()) stop->store(true);
  };
  maybe_poll();

  // R's console API is main-thread-only, and a Python callback from a new
  // native thread has avoidable interpreter overhead. Workers therefore
  // enqueue only these small fields; this calling thread drains them and
  // invokes the public observer while the pool runs.
  struct ProgressEvent {
    int chain;
    int64_t i;
    bool warmup;
    int64_t n_divergent;
    int64_t n_max_treedepth;
  };
  std::mutex progress_mutex;
  std::condition_variable progress_ready;
  std::deque<ProgressEvent> progress_events;
  int live_workers = 0;
  MessageQueue* const parent_message_queue = current_thread_message_queue();

  // Declared after all shared state so unwinding joins every launched worker
  // (e.g. if a later std::thread launch or a C++ poll callback throws) before
  // any captured state or the caller's borrowed MessageQueue is destroyed.
  struct PoolJoinGuard {
    std::vector<std::thread>& pool;
    std::atomic<bool>* stop_flag;
    bool active = true;
    ~PoolJoinGuard() {
      if (!active) return;
      stop_flag->store(true, std::memory_order_relaxed);
      for (auto& th : pool)
        if (th.joinable()) th.join();
    }
  };
  std::vector<std::thread> pool;
  pool.reserve((size_t)threads);
  PoolJoinGuard join_guard{pool, stop, true};

  const auto x87 = detail::X87ControlWord::of_this_thread();
  for (int t = 0; t < threads; ++t) {
    {
      std::lock_guard<std::mutex> lock(progress_mutex);
      ++live_workers;
    }
    try {
      pool.emplace_back([&, x87] {
        x87.apply_to_this_thread();
        const ScopedThreadMessageQueue scoped_message_queue(
            parent_message_queue);
        const ParallelChainsScope parallel_chains(threads);
        for (size_t c = next++; c < n_chains; c = next++) {
          ProgressObserver one_progress;
          if (progress)
            one_progress = [&, c](int64_t i, bool warmup, int64_t ndiv,
                                  int64_t ntd) {
              if (!should_report_progress(cfg, i, warmup, progress_refresh))
                return;
              {
                std::lock_guard<std::mutex> lock(progress_mutex);
                progress_events.push_back({(int)c, i, warmup, ndiv, ntd});
              }
              progress_ready.notify_one();
            };
          run_one(c, one_progress, {});
        }
        {
          // Completion is part of the condition-variable predicate, so mutate
          // it under the same mutex. Otherwise the final notify can race
          // between the caller's predicate check and its wait and be lost.
          std::lock_guard<std::mutex> lock(progress_mutex);
          --live_workers;
        }
        progress_ready.notify_one();
      });
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(progress_mutex);
        --live_workers;
      }
      throw;
    }
  }

  std::exception_ptr progress_error;
  if (progress || poll) {
    for (;;) {
      maybe_poll();
      ProgressEvent event{};
      {
        std::unique_lock<std::mutex> lock(progress_mutex);
        progress_ready.wait_for(lock, poll_period, [&] {
          return !progress_events.empty() || live_workers == 0;
        });
        if (progress_events.empty()) {
          if (live_workers == 0) break;
          continue;
        }
        event = progress_events.front();
        progress_events.pop_front();
      }
      // A public C++ observer is allowed to throw. Keep draining so workers
      // cannot block behind an abandoned queue, join every thread, and only
      // then let the exception escape; destroying a joinable std::thread
      // during unwinding would terminate the process.
      if (!progress_error) {
        try {
          progress(event.chain, event.i, event.warmup, event.n_divergent,
                   event.n_max_treedepth);
        } catch (...) {
          progress_error = std::current_exception();
        }
      }
    }
  }
  for (auto& th : pool) th.join();
  join_guard.active = false;
  if (progress_error) std::rethrow_exception(progress_error);
  return out;
}

}  // namespace stanli
