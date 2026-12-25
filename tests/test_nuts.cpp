// run_nuts initialization: the retry over random starts, and the failures
// when no start is finite. test_sampler_parity owns the sampled draws.
#include "density_ops.hpp"
#include "../runtime/src/pure_nuts.hpp"
#include <stan/services/util/create_rng.hpp>
#include <stanli/nuts.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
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

static void check_double_bits(const std::string& label, double got,
                              double want) {
  uint64_t bg = 0, bw = 0;
  std::memcpy(&bg, &got, sizeof(bg));
  std::memcpy(&bw, &want, sizeof(bw));
  if (bg != bw) {
    ++failures;
    std::printf("FAIL %-30s got %.17g want %.17g\n", label.c_str(), got, want);
  }
}

struct ParityNullLogger : stan::callbacks::logger {};

struct CorrelatedNormal {
  int d;
  mutable int64_t grad_calls = 0;

  size_t num_params_r() const { return static_cast<size_t>(d); }

  void neg_log_prob_grad(const Eigen::VectorXd& q, double& neg_lp,
                         Eigen::VectorXd& neg_g,
                         stan::callbacks::logger&) const {
    ++grad_calls;
    if (neg_g.size() != d) neg_g.resize(d);
    double v = 0.0;
    for (int i = 0; i < d; ++i) {
      const double scale = 1.0 + 0.35 * i;
      const double prev = (i > 0) ? q(i - 1) : 0.0;
      const double next = (i + 1 < d) ? q(i + 1) : 0.0;
      const double g = scale * q(i) - 0.25 * (prev + next);
      v += 0.5 * q(i) * g;
      neg_g(i) = g;
    }
    neg_lp = v;
  }
};

template <template <class, class> class Metric, class PureSampler>
static void run_metric_parity(const char* name, int d, bool adapt_metric) {
  using namespace stanli;
  using rng_t = stan::rng_t;
  using RefBase = stan::mcmc::base_nuts<CorrelatedNormal, Metric,
                                        pure_mcmc::pure_expl_leapfrog, rng_t>;

  CorrelatedNormal m_ref{d, 0};
  CorrelatedNormal m_new{d, 0};
  rng_t rng_ref = stan::services::util::create_rng(12345, 1);
  rng_t rng_new = stan::services::util::create_rng(12345, 1);
  ParityNullLogger logger;

  RefBase s_ref(m_ref, rng_ref);
  PureSampler s_new(m_new, rng_new);

  Eigen::VectorXd q0(d);
  for (int i = 0; i < d; ++i) q0(i) = 0.2 * (i + 1) - 0.5;
  s_ref.seed(q0);
  s_new.seed(q0);
  s_ref.set_nominal_stepsize(0.25);
  s_new.set_nominal_stepsize(0.25);
  s_ref.set_max_depth(10);
  s_new.set_max_depth(10);

  stan::mcmc::sample samp_ref(q0, 0, 0);
  stan::mcmc::sample samp_new(q0, 0, 0);
  std::vector<double> sp_ref, sp_new;
  Eigen::VectorXd q_ref(d), q_new(d);
  int64_t total_leapfrog = 0;
  const int iters = 150;

  for (int it = 0; it < iters; ++it) {
    if (adapt_metric && it == 50 && d > 0) {
      s_ref.init_stepsize(logger);
      s_new.init_stepsize(logger);
    }
    if (it == 100 && d > 0) {
      Eigen::VectorXd jump = q0 * -0.7;
      samp_ref = stan::mcmc::sample(jump, 0, 0);
      samp_new = stan::mcmc::sample(jump, 0, 0);
    }

    samp_ref = s_ref.transition(samp_ref, logger);
    samp_new = s_new.transition(samp_new, logger);

    check_double_bits(std::string(name) + " lp it=" + std::to_string(it),
                      samp_new.log_prob(), samp_ref.log_prob());
    check_double_bits(std::string(name) + " accept it=" + std::to_string(it),
                      samp_new.accept_stat(), samp_ref.accept_stat());
    samp_ref.cont_params(q_ref);
    samp_new.cont_params(q_new);
    for (int i = 0; i < d; ++i)
      check_double_bits(std::string(name) + " q[" + std::to_string(i) +
                            "] it=" + std::to_string(it),
                        q_new(i), q_ref(i));
    sp_ref.clear();
    sp_new.clear();
    s_ref.get_sampler_params(sp_ref);
    s_new.get_sampler_params(sp_new);
    if (sp_ref.size() != sp_new.size()) {
      ++failures;
      std::printf("FAIL %s sampler params size mismatch\n", name);
    } else {
      for (size_t k = 0; k < sp_ref.size(); ++k)
        check_double_bits(std::string(name) + " sp[" + std::to_string(k) +
                              "] it=" + std::to_string(it),
                          sp_new[k], sp_ref[k]);
    }
    total_leapfrog += static_cast<int64_t>(sp_new[2]);
  }

  const int64_t saved = m_ref.grad_calls - m_new.grad_calls;
  const int64_t expected_saved =
      iters - 1 - (d > 0 ? 1 : 0) - (adapt_metric && d > 0 ? 1 : 0);
  if (saved != expected_saved) {
    ++failures;
    std::printf(
        "FAIL %-12s grad_calls saved=%lld expected=%lld (ref=%lld new=%lld "
        "lf=%lld)\n",
        name, static_cast<long long>(saved),
        static_cast<long long>(expected_saved),
        static_cast<long long>(m_ref.grad_calls),
        static_cast<long long>(m_new.grad_calls),
        static_cast<long long>(total_leapfrog));
  }
}

int main() {
  using namespace stanli;

  // ---- initialization retry (the accel_gp class of failure) --------------
  // The target is finite only for x < 0 (it evaluates log(-x)), and
  // CmdStan's init draws uniform(-2, 2). boost::ecuyer1988's first output
  // for every small seed is the top of the range, +2.000, so EVERY seed's
  // first draw lands in the dead half and the retry path is provably
  // exercised. Before the retry landed, all of these failed outright, the
  // way accel_gp did on 3 of 5 seeds.
  {
    for (uint32_t seed = 1; seed <= 8; ++seed) {
      OpList g;
      const int x = g.add_slot(1, true);
      const int nx = g.add_slot(1, false);
      g.add_op(OP_NEG, {x}, nx);
      const int lx = g.add_slot(1, false);
      g.add_op(OP_LOGV, {nx}, lx);
      const int zero = g.add_slot(1, false);
      const int one = g.add_slot(1, false);
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {lx, zero, one}, lp);
      g.ops[(size_t)id].variant = 0x01;  // outcome active
      g.result_slot = lp;
      OpListRunner ex(std::move(g));
      ex.value_ptr(zero)[0] = 0.0;
      ex.value_ptr(one)[0] = 1.0;

      NutsConfig cfg;
      cfg.seed = seed;
      cfg.warmup = 100;
      cfg.samples = 50;
      try {
        auto draws = run_nuts(ex.executor(), cfg);
        expect_in("init-retry draws seed " + std::to_string(seed),
                  (double)draws.size(), cfg.samples, cfg.samples);
        for (const auto& q : draws)
          if (!(q[0] < 0.0)) {
            ++failures;
            std::printf("FAIL init-retry seed %u drew x >= 0\n", seed);
            break;
          }
      } catch (const std::exception& e) {
        ++failures;
        std::printf("FAIL init-retry seed %u threw: %s\n", seed, e.what());
      }
    }
  }
  // A target that is non-finite EVERYWHERE must fail with the clear
  // initialization error, not a stepsize mystery.
  {
    OpList g;
    const int x = g.add_slot(1, true);
    const int nanc = g.add_slot(1, false);
    const int one = g.add_slot(1, false);
    const int lp = g.add_slot(1, false);
    const int id =
        stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, nanc, one}, lp);
    g.ops[(size_t)id].variant = 0x01;
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    ex.value_ptr(nanc)[0] = std::nan("");
    ex.value_ptr(one)[0] = 1.0;
    NutsConfig cfg;
    cfg.seed = 7;
    cfg.warmup = 10;
    cfg.samples = 5;
    bool threw_init = false;
    try {
      run_nuts(ex.executor(), cfg);
    } catch (const std::exception& e) {
      threw_init =
          std::string(e.what()).find("initialization") != std::string::npos;
    }
    if (!threw_init) {
      ++failures;
      std::printf("FAIL all-NaN target: wanted the initialization error\n");
    }
  }
  // A target that throws must report what it threw, not just that no draw
  // was finite.
  {
    for (double radius : {2.0, 0.0}) {
      OpList g;
      const int x = g.add_slot(1, true);
      const int zero = g.add_slot(1, false);
      const int bad = g.add_slot(1, false);
      const int lp = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, bad}, lp);
      g.ops[(size_t)id].variant = 0x01;
      g.result_slot = lp;
      OpListRunner ex(std::move(g));
      ex.value_ptr(zero)[0] = 0.0;
      ex.value_ptr(bad)[0] = -1.0;
      NutsConfig cfg;
      cfg.seed = 11;
      cfg.warmup = 10;
      cfg.samples = 5;
      cfg.init_radius = radius;
      std::string what;
      try {
        run_nuts(ex.executor(), cfg);
      } catch (const std::exception& e) {
        what = e.what();
      }
      const std::string tag =
          "throwing target radius " + std::to_string(radius);
      if (what.find("initialization failed") == std::string::npos ||
          what.find("Scale parameter") == std::string::npos) {
        ++failures;
        std::printf("FAIL %s: got \"%s\"\n", tag.c_str(), what.c_str());
      }
    }
  }

  // ---- pure_nuts bit-exact parity vs stan::mcmc::base_nuts ---------------
  run_metric_parity<pure_mcmc::unit_e_metric,
                    pure_mcmc::unit_e_nuts<CorrelatedNormal, stan::rng_t>>(
      "unit_e", 5, false);
  run_metric_parity<pure_mcmc::diag_e_metric,
                    pure_mcmc::diag_e_nuts<CorrelatedNormal, stan::rng_t>>(
      "diag_e", 5, true);
  run_metric_parity<pure_mcmc::dense_e_metric,
                    pure_mcmc::dense_e_nuts<CorrelatedNormal, stan::rng_t>>(
      "dense_e", 5, true);
  // Zero-parameter edge case (guards null memcmp / empty Eigen scratch).
  run_metric_parity<pure_mcmc::diag_e_metric,
                    pure_mcmc::diag_e_nuts<CorrelatedNormal, stan::rng_t>>(
      "diag_e_0d", 0, false);

  if (failures == 0) std::printf("test_nuts OK\n");
  return failures == 0 ? 0 : 1;
}
