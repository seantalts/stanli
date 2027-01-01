// WALNUTS end to end through the vendored walnutpie sampler driving the
// executor's gradient. Statistical checks with fixed seeds, same shape as
// test_nuts.cpp so the two samplers stay comparable.
#include "density_ops.hpp"
#include "models.hpp"

#include <stanli/walnuts.hpp>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int failures = 0;
static void expect_in(const std::string& what, double got, double lo,
                      double hi) {
  if (!(got >= lo && got <= hi)) {
    ++failures;
    std::printf("FAIL %-18s got %.6g want in [%g, %g]\n", what.c_str(), got, lo,
                hi);
  }
}

int main() {
  using namespace stanli;

  // ---- 10-dim standard normal: mean 0, sd 1 ------------------------------
  {
    const int D = 10;
    OpList g;
    const int x = g.add_slot(D, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    WalnutsConfig cfg;
    cfg.seed = 20260811;
    cfg.warmup = 1000;
    cfg.samples = 2000;
    auto draws = run_walnuts(ex.executor(), cfg);
    if ((int)draws.size() != cfg.samples) {
      std::printf("FAIL draw count %zu\n", draws.size());
      return 1;
    }
    for (int d = 0; d < D; ++d) {
      double m = 0, m2 = 0;
      for (const auto& q : draws) m += q[d];
      m /= draws.size();
      for (const auto& q : draws) m2 += (q[d] - m) * (q[d] - m);
      const double sd = std::sqrt(m2 / (draws.size() - 1));
      expect_in("norm mean[" + std::to_string(d) + "]", m, -0.15, 0.15);
      expect_in("norm sd[" + std::to_string(d) + "]", sd, 0.85, 1.15);
    }
  }

  // ---- eight schools: posterior locations, no NaNs -----------------------
  {
    auto m = testmodels::eight_schools();
    OpListRunner ex(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, ex);

    WalnutsConfig cfg;
    cfg.seed = 8675309;
    cfg.warmup = 1000;
    cfg.samples = 2000;
    auto draws = run_walnuts(ex.executor(), cfg);

    double mu_mean = 0, tau_mean = 0;
    int nan_count = 0;
    for (const auto& q : draws) {
      for (double v : q)
        if (std::isnan(v)) ++nan_count;
      mu_mean += q[0];
      tau_mean += std::exp(q[1]);
    }
    mu_mean /= draws.size();
    tau_mean /= draws.size();
    expect_in("es nan_count", nan_count, 0, 0);
    expect_in("es mu mean", mu_mean, 2.5, 6.5);
    expect_in("es tau mean", tau_mean, 2.0, 6.0);
  }

  // ---- determinism: same seed, same chain; new seed, new chain -----------
  {
    OpList g;
    const int x = g.add_slot(3, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    WalnutsConfig cfg;
    cfg.seed = 42;
    cfg.warmup = 200;
    cfg.samples = 100;
    auto a = run_walnuts(ex.executor(), cfg);
    auto b = run_walnuts(ex.executor(), cfg);
    cfg.seed = 43;
    auto c = run_walnuts(ex.executor(), cfg);
    bool same = a == b;
    expect_in("same seed identical", same ? 1 : 0, 1, 1);
    bool differ = a != c;
    expect_in("new seed differs", differ ? 1 : 0, 1, 1);
  }

  // ---- NaN density regions must not poison step-size adaptation ----------
  // The target is normal_lpdf(x | 0, 1) + log(-x), and the log(-x) term
  // reaches lp through raw vector kernels: for x > 0 it is a NaN, not an
  // exception, exactly like posteriordb's dogs_log (where this was
  // found). Trajectories cross x = 0 constantly, and a NaN log density
  // fed walnutpie's exp(-|logp diff|) acceptance statistic straight into
  // the Adam step-size estimate, where one NaN is permanent; these seeds
  // died at the end of warmup with "macro_time must be in (0, inf)". The
  // wrapper now reports non-finite points as -inf with a zero gradient,
  // walnutpie's own convention for a throwing density.
  {
    for (uint32_t seed = 1; seed <= 5; ++seed) {
      OpList g;
      const int x = g.add_slot(1, true);
      const int nx = g.add_slot(1, false);
      g.add_op(OP_NEG, {x}, nx);
      const int lx = g.add_slot(1, false);
      g.add_op(OP_LOGV, {nx}, lx);
      const int zero = g.add_slot(1, false);
      const int one = g.add_slot(1, false);
      const int nlp = g.add_slot(1, false);
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, nlp);
      const int lp = g.add_slot(1, false);
      g.add_op(OP_ADD, {nlp, lx}, lp);
      g.result_slot = lp;
      OpListRunner ex(std::move(g));
      ex.value_ptr(zero)[0] = 0.0;
      ex.value_ptr(one)[0] = 1.0;

      WalnutsConfig cfg;
      cfg.seed = seed;
      cfg.warmup = 300;
      cfg.samples = 200;
      bool threw = false;
      int bad = 0;
      size_t n_draws = 0;
      try {
        auto draws = run_walnuts(ex.executor(), cfg);
        n_draws = draws.size();
        for (const auto& q : draws)
          if (!(q[0] < 0.0)) ++bad;  // outside support, or NaN
      } catch (const std::exception&) {
        threw = true;
      }
      const std::string tag = "nan-region seed " + std::to_string(seed);
      expect_in(tag + " threw", threw ? 1 : 0, 0, 0);
      expect_in(tag + " draw count", (int)n_draws, cfg.samples, cfg.samples);
      expect_in(tag + " bad draws", bad, 0, 0);
    }
  }

  // ---- observer: sees every stored draw, phases in order -----------------
  {
    OpList g;
    const int x = g.add_slot(2, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    WalnutsConfig cfg;
    cfg.seed = 7;
    cfg.warmup = 50;
    cfg.samples = 60;
    int n_warm = 0, n_samp = 0;
    auto draws = run_walnuts(
        ex.executor(), cfg, nullptr,
        [&](int64_t, bool warm, const double*) { (warm ? n_warm : n_samp)++; });
    expect_in("observer warmup", n_warm, 50, 50);
    expect_in("observer samples", n_samp, 60, 60);
    expect_in("draws", (double)draws.size(), 60, 60);
  }

  // ---- inits are shared with NUTS ----------------------------------------
  // The comparison contract: for a matched (seed, chain_id), WALNUTS
  // starts from the exact point run_nuts draws, so a NUTS-vs-WALNUTS run
  // is a controlled comparison rather than two samplers from two places.
  // The first-draw check works because both consume the init before
  // anything else touches their streams.
  {
    OpList g;
    const int x = g.add_slot(4, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    const auto p1 = cmdstan_init_point(ex.executor(), 99, 1, 2.0, nullptr);
    const auto p2 = cmdstan_init_point(ex.executor(), 99, 1, 2.0, nullptr);
    const auto p3 = cmdstan_init_point(ex.executor(), 99, 2, 2.0, nullptr);
    expect_in("init deterministic", p1 == p2 ? 1 : 0, 1, 1);
    expect_in("init chain-distinct", p1 != p3 ? 1 : 0, 1, 1);
    for (double v : p1) expect_in("init in radius", v, -2.0, 2.0);
  }

  // ---- chain_id streams and the stats rows -------------------------------
  {
    OpList g;
    const int x = g.add_slot(3, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    WalnutsConfig cfg;
    cfg.seed = 11;
    cfg.warmup = 100;
    cfg.samples = 50;
    SamplerStats stats;
    auto a = run_walnuts(ex.executor(), cfg, &stats);
    cfg.chain_id = 2;
    auto b = run_walnuts(ex.executor(), cfg);
    expect_in("chain_id 2 differs", a != b ? 1 : 0, 1, 1);
    {
      WalnutsConfig stream_cfg = cfg;
      stream_cfg.retain_draws = false;
      stream_cfg.retain_extra_rows = false;
      WalnutsExtraStats extra;
      auto streamed = run_walnuts(ex.executor(), stream_cfg, nullptr,
                                  DrawObserver{}, ProgressObserver{}, &extra);
      expect_in("streaming drops draws", (double)streamed.size(), 0, 0);
      expect_in("streaming drops extra_rows", (double)extra.extra_rows.size(),
                0, 0);
      expect_in("streaming keeps inv_metric", (double)extra.inv_metric.size(),
                3, 3);
    }
    expect_in("stats rows", (double)stats.rows.size(), 50, 50);
    std::vector<double> grad(3);
    for (size_t s = 0; s < a.size() && s < stats.rows.size(); ++s) {
      for (int d = 0; d < 3; ++d) ex.params_data()[d] = a[s][d];
      const double want = ex.gradient(grad.data());
      expect_in("stats lp__ " + std::to_string(s), stats.rows[s][0], want,
                want);
      expect_in("stats stepsize__ positive", stats.rows[s][2] > 0 ? 1 : 0, 1,
                1);
    }
  }

  // ---- multi-chain parallel vs sequential: bitwise identity, progress, poll
  {
    auto m = testmodels::eight_schools();
    OpListRunner base(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, base);
    const int kChains = 4;
    auto clones = clone_executors(base.executor(), kChains - 1);
    std::vector<Executor*> execs;
    execs.push_back(&base.executor());
    for (auto& c : clones) execs.push_back(c.get());

    WalnutsConfig cfg;
    cfg.seed = 20261229;
    cfg.chain_id = 3;
    cfg.warmup = 80;
    cfg.samples = 40;

    auto seq = run_walnuts_chains(execs, cfg, 1);
    const std::thread::id main_tid = std::this_thread::get_id();
    bool progress_on_main = true;
    int progress_events = 0;
    auto par = run_walnuts_chains(
        execs, cfg, kChains,
        [&](int /*chain*/, int64_t /*i*/, bool /*wu*/, int64_t /*ndiv*/,
            int64_t /*ntd*/) {
          if (std::this_thread::get_id() != main_tid) progress_on_main = false;
          ++progress_events;
        },
        40);

    expect_in("par progress on main thread", progress_on_main ? 1 : 0, 1, 1);
    expect_in("par progress events > 0", progress_events > 0 ? 1 : 0, 1, 1);
    for (int c = 0; c < kChains; ++c) {
      expect_in("seq chain ok " + std::to_string(c), seq[c].error.empty(), 1,
                1);
      expect_in("par chain ok " + std::to_string(c), par[c].error.empty(), 1,
                1);
      expect_in("par seconds >= 0", par[c].seconds >= 0.0 ? 1 : 0, 1, 1);
      const bool draws_same = seq[c].draws == par[c].draws;
      expect_in("par draws bitwise identical chain " + std::to_string(c),
                draws_same ? 1 : 0, 1, 1);
      bool stats_same = seq[c].stats.rows.size() == par[c].stats.rows.size();
      for (size_t s = 0; stats_same && s < seq[c].stats.rows.size(); ++s) {
        const auto& a = seq[c].stats.rows[s];
        const auto& b = par[c].stats.rows[s];
        if (std::memcmp(&a[0], &b[0], sizeof(double)) != 0 ||
            std::memcmp(&a[2], &b[2], sizeof(double)) != 0)
          stats_same = false;
      }
      expect_in("par stats bitwise identical chain " + std::to_string(c),
                stats_same ? 1 : 0, 1, 1);
    }

    // Cooperative poll stops parallel chains cleanly.
    std::atomic<int> poll_calls{0};
    auto stopped = run_walnuts_chains(execs, cfg, kChains, {}, 0, [&]() {
      poll_calls.fetch_add(1, std::memory_order_relaxed);
      return true;
    });
    expect_in("par poll called", poll_calls.load() >= 1 ? 1 : 0, 1, 1);
    for (int c = 0; c < kChains; ++c) {
      expect_in("par poll chain interrupted " + std::to_string(c),
                stopped[c].interrupted ? 1 : 0, 1, 1);
      expect_in("par poll chain no error " + std::to_string(c),
                stopped[c].error.empty() ? 1 : 0, 1, 1);
    }

    // Worker exception safety: std::runtime_error from on_stored fails only
    // that chain, while exceptions reaching the outer worker catch (both a
    // non-std::exception `throw 42` and a throwing copy during worker setup)
    // run off the caller thread, wake/drain main-thread progress cleanly, and
    // rethrow on the caller thread without calling std::terminate.
    {
      const std::thread::id main_tid = std::this_thread::get_id();
      WalnutsConfig ecfg = cfg;
      ecfg.warmup = 10;
      ecfg.samples = 10;
      auto partial = run_walnuts_chains(
          execs, ecfg, kChains, {}, 0, {},
          [](int chain, int64_t row, const double*, const SamplerRow&) {
            if (chain == 1 && row == 2) throw std::runtime_error("boom");
          });
      for (int c = 0; c < kChains; ++c) {
        if (c == 1) {
          expect_in("par writer runtime_error recorded",
                    partial[c].error == "boom" ? 1 : 0, 1, 1);
        } else {
          expect_in("par writer sibling ok " + std::to_string(c),
                    partial[c].error.empty() &&
                            (int)partial[c].draws.size() == ecfg.samples
                        ? 1
                        : 0,
                    1, 1);
        }
      }

      int caught_int = 0;
      std::atomic<bool> threw_on_worker{false};
      std::atomic<int> prog_calls{0};
      std::atomic<bool> prog_on_main{true};
      try {
        (void)run_walnuts_chains(
            execs, ecfg, kChains,
            [&](int, int64_t, bool, int64_t, int64_t) {
              prog_calls.fetch_add(1, std::memory_order_relaxed);
              if (std::this_thread::get_id() != main_tid)
                prog_on_main.store(false, std::memory_order_relaxed);
            },
            1, {},
            [&](int chain, int64_t row, const double*, const SamplerRow&) {
              if (chain == 2 && row == 0) {
                if (std::this_thread::get_id() != main_tid)
                  threw_on_worker.store(true, std::memory_order_relaxed);
                throw 42;
              }
            });
      } catch (int v) {
        caught_int = v;
      }
      expect_in("par worker non-std::exception rethrown", caught_int, 42, 42);
      expect_in("par worker throw off main thread",
                threw_on_worker.load() ? 1 : 0, 1, 1);
      expect_in("par worker progress delivered", prog_calls.load() >= 1 ? 1 : 0,
                1, 1);
      expect_in("par worker progress on main thread",
                prog_on_main.load() ? 1 : 0, 1, 1);

      // Throwing copy constructor during worker setup (`WalnutsConfig cc =
      // cfg`) hits chain_runner.hpp's outer worker catch before walnuts.cpp's
      // inner try/catch.
      struct ThrowingCopyOnStored {
        std::thread::id main_tid;
        std::atomic<int>* worker_copies;
        std::atomic<bool>* threw_off_main;
        ThrowingCopyOnStored(std::thread::id mt, std::atomic<int>* wc,
                             std::atomic<bool>* tom)
            : main_tid(mt), worker_copies(wc), threw_off_main(tom) {}
        ThrowingCopyOnStored(const ThrowingCopyOnStored& o)
            : main_tid(o.main_tid),
              worker_copies(o.worker_copies),
              threw_off_main(o.threw_off_main) {
          if (std::this_thread::get_id() != main_tid) {
            if (worker_copies->fetch_add(1, std::memory_order_relaxed) == 1) {
              threw_off_main->store(true, std::memory_order_relaxed);
              throw std::runtime_error("copy-boom");
            }
          }
        }
        ThrowingCopyOnStored(ThrowingCopyOnStored&&) noexcept = default;
        void operator()(int64_t, const double*, const SamplerRow&) const {}
      };
      std::atomic<int> worker_copies{0};
      std::atomic<bool> copy_threw_off_main{false};
      std::atomic<bool> copy_prog_on_main{true};
      WalnutsConfig copy_cfg = ecfg;
      copy_cfg.on_stored =
          ThrowingCopyOnStored{main_tid, &worker_copies, &copy_threw_off_main};
      std::string caught_copy;
      try {
        (void)run_walnuts_chains(
            execs, copy_cfg, kChains,
            [&](int, int64_t, bool, int64_t, int64_t) {
              if (std::this_thread::get_id() != main_tid)
                copy_prog_on_main.store(false, std::memory_order_relaxed);
            },
            1);
      } catch (const std::runtime_error& e) {
        caught_copy = e.what();
      }
      expect_in("par worker copy-ctor exception rethrown",
                caught_copy == "copy-boom" ? 1 : 0, 1, 1);
      expect_in("par worker copy-ctor threw off main thread",
                copy_threw_off_main.load() ? 1 : 0, 1, 1);
      expect_in("par worker copy-ctor progress on main thread",
                copy_prog_on_main.load() ? 1 : 0, 1, 1);
    }
  }

  // ---- TransitionStats, extra stats, default max_error = 2.0, split timing -
  {
    OpList g;
    const int x = g.add_slot(3, true);
    const int zero = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(zero)[0] = 0.0;
    ex.value_ptr(one)[0] = 1.0;

    WalnutsConfig cfg;
    expect_in("default max_error", cfg.max_error, 2.0, 2.0);
    cfg.seed = 19;
    cfg.warmup = 150;
    cfg.samples = 100;
    SamplerStats stats;
    WalnutsExtraStats extra;
    auto draws = run_walnuts(ex.executor(), cfg, &stats, {}, {}, &extra);
    expect_in("diag draw count", (double)draws.size(), 100, 100);
    expect_in("diag stats count", (double)stats.rows.size(), 100, 100);
    expect_in("diag extra count", (double)extra.extra_rows.size(), 100, 100);
    expect_in("diag inv_metric size", (double)extra.inv_metric.size(), 3, 3);
    for (size_t i = 0; i < extra.inv_metric.size(); ++i) {
      expect_in(
          "inv_metric positive finite " + std::to_string(i),
          (std::isfinite(extra.inv_metric[i]) && extra.inv_metric[i] > 0.0) ? 1
                                                                            : 0,
          1, 1);
    }
    expect_in(
        "warmup_seconds >= 0",
        (std::isfinite(extra.warmup_seconds) && extra.warmup_seconds >= 0.0)
            ? 1
            : 0,
        1, 1);
    expect_in(
        "sampling_seconds >= 0",
        (std::isfinite(extra.sampling_seconds) && extra.sampling_seconds >= 0.0)
            ? 1
            : 0,
        1, 1);
    for (size_t s = 0; s < stats.rows.size(); ++s) {
      const auto& r = stats.rows[s];
      expect_in("accept_stat in [0,1]", r[1], 0.0, 1.0);
      expect_in("treedepth in [0,max_depth]", r[3], 0.0, cfg.max_depth);
      expect_in("n_leapfrog >= 1", r[4] >= 1.0 && std::isfinite(r[4]) ? 1 : 0,
                1, 1);
      expect_in("divergent in {0,1}", (r[5] == 0.0 || r[5] == 1.0) ? 1 : 0, 1,
                1);
      expect_in("energy finite", std::isfinite(r[6]) ? 1 : 0, 1, 1);
      const auto& er = extra.extra_rows[s];
      expect_in("rev_fail in {0,1}", (er[0] == 0.0 || er[0] == 1.0) ? 1 : 0, 1,
                1);
      expect_in("max_halvings in [0,max_step_halvings]", er[1], 0.0,
                cfg.max_step_halvings);
    }
  }

  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("OK\n");
  return 0;
}
