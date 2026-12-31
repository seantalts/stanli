// The algorithm services against Stan's own generator.
//
// tests/test_capi_algorithms.cpp checks distributions. This checks streams:
// that a seed names the run it names in Stan, which is the reason the
// algorithms write their rows through the service's generator instead of
// constraining draws afterwards. Each expectation here is computed with
// Stan Math's rng functions on stan::services::util::create_rng, with no
// stanli code between, so a wrong generator, a wrong chain id, a draw taken
// out of order or a generator copied instead of advanced all show up as
// different numbers rather than as a slightly different distribution.
#include "density_ops.hpp"
#include "test_helpers.hpp"
#include <stanli/algorithms.hpp>
#include <stanli/compile.hpp>
#include <stanli/estimate.hpp>
#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <stanli/rng_draw.hpp>

#include <stan/math.hpp>
#include <stan/services/util/create_rng.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static int failures = 0;
static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

using stanli_test::slurp;

// fixed_param on a model with no parameters. Initialization then draws
// nothing, so the service's stream is spent on generated quantities alone:
// y = normal_rng(5, 2) and k = poisson_rng(3), row after row, from
// create_rng(seed, chain).
static void test_fixed_param_stream() {
  using namespace stanli;
  DataMap data = DataMap::from_json(slurp("tests/fixtures/alg_noparam.json"));
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/alg_noparam.mir"), data);
  Executor ex(std::move(cm.program));
  expect("noparam has no parameters", ex.n_params() == 0);
  if (!cm.write_array || cm.write_array->columns.empty()) {
    ++failures;
    std::printf("FAIL noparam: expected a compiled write_array program\n");
    return;
  }
  Executor wex(std::move(cm.write_array->program));
  const auto columns = cm.write_array->columns;

  AlgorithmHost host;
  host.names = CompiledModel::csv_names(columns);
  host.row = [&](const double* /*q*/, double* out, WaRng& rng) {
    wex.run_forward_only(EvalState{&rng});
    int64_t at = 0;
    for (const auto& c : columns) {
      const double* p = std::as_const(wex).value_ptr(c.slot);
      for (int64_t i = 0; i < c.len; ++i) out[at++] = p[i];
    }
  };
  expect("noparam columns", host.names.size() == 2);

  for (int chain : {1, 3}) {
    FixedParamConfig cfg;
    cfg.seed = 20261009;
    cfg.chain_id = chain;
    cfg.samples = 50;
    const AlgorithmResult r = run_fixed_param(ex, host, cfg);
    expect("noparam fixed_param runs: " + r.message, r.return_code == 0);
    expect("noparam fixed_param rows", r.rows() == 50 && r.n_columns == 2);
    if (r.rows() != 50 || r.n_columns != 2) return;
    stan::rng_t rng = stan::services::util::create_rng(cfg.seed, chain);
    bool same = true;
    for (int i = 0; i < 50; ++i) {
      const double y = stan::math::normal_rng(5.0, 2.0, rng);
      const int k = stan::math::poisson_rng(3.0, rng);
      same &= r.values[(size_t)(2 * i)] == y &&
              r.values[(size_t)(2 * i + 1)] == (double)k;
    }
    expect("fixed_param draws Stan's stream for chain " + std::to_string(chain),
           same);
  }
}

// Laplace on a standard normal in D dimensions with the mode at the origin.
// The service draws D standard normals per row from create_rng(seed, 0) and
// maps them through the inverse Cholesky factor of the negative Hessian,
// which here is the identity up to finite-difference error. So row m is the
// m-th block of that stream, and log_q__ is minus half its squared norm.
static void test_laplace_stream() {
  using namespace stanli;
  const int D = 3;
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

  const AlgorithmHost host;  // no row: the columns are the parameters
  LaplaceConfig cfg;
  cfg.seed = 4242;
  cfg.draws = 200;
  const std::vector<double> mode(D, 0.0);
  const AlgorithmResult r = run_laplace(ex.executor(), host, mode.data(), cfg);
  expect("laplace runs: " + r.message, r.return_code == 0);
  expect("laplace rows", r.rows() == cfg.draws && r.n_columns == D);
  if (r.rows() != cfg.draws || r.n_columns != D) return;

  stan::rng_t rng = stan::services::util::create_rng(cfg.seed, 0);
  double worst = 0, worst_q = 0, p_lo = 0, p_hi = 0;
  for (int m = 0; m < cfg.draws; ++m) {
    double norm2 = 0;
    for (int d = 0; d < D; ++d) {
      const double z = stan::math::std_normal_rng(rng);
      norm2 += z * z;
      worst = std::fmax(worst, std::fabs(r.values[(size_t)(m * D + d)] - z));
    }
    worst_q = std::fmax(worst_q, std::fabs(r.lp_approx[(size_t)m] + norm2 / 2));
    // The model's density at the draw is the same quadratic plus whatever
    // constant the op list's normal carries.
    const double offset = r.lp[(size_t)m] + norm2 / 2;
    p_lo = m == 0 ? offset : std::fmin(p_lo, offset);
    p_hi = m == 0 ? offset : std::fmax(p_hi, offset);
  }
  // Finite-difference Hessian: its error scales the draws, nothing else.
  expect(
      "laplace draws are Stan's stream (worst " + std::to_string(worst) + ")",
      worst < 1e-6);
  expect("laplace log_q (worst " + std::to_string(worst_q) + ")",
         worst_q < 1e-6);
  expect("laplace log_p (spread " + std::to_string(p_hi - p_lo) + ")",
         p_hi - p_lo < 1e-6);
}

// A row that is rejected keeps the randomness it consumed, and fixed_param
// writes NaN for it and carries on, as CmdStan does.
static void test_rejected_row() {
  using namespace stanli;
  OpList g;
  const int x = g.add_slot(1, true);
  const int zero = g.add_slot(1, false);
  const int one = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  ex.value_ptr(zero)[0] = 0.0;
  ex.value_ptr(one)[0] = 1.0;

  AlgorithmHost host;
  host.names = {"x", "u"};
  int calls = 0;
  host.row = [&](const double* q, double* out, WaRng& rng) {
    out[0] = q[0];
    out[1] = stan::math::uniform_rng(0.0, 1.0, rng.gen());
    if (++calls == 2) throw std::domain_error("rejected on purpose");
  };
  FixedParamConfig cfg;
  cfg.seed = 7;
  cfg.samples = 3;
  const double init = 0.25;
  cfg.init = &init;
  const AlgorithmResult r = run_fixed_param(ex.executor(), host, cfg);
  expect("rejected row: run succeeds: " + r.message, r.return_code == 0);
  expect("rejected row: three rows", r.rows() == 3);
  if (r.rows() != 3) return;
  expect("rejected row is NaN",
         std::isnan(r.values[2]) && std::isnan(r.values[3]));
  expect("rows around it are kept", r.values[0] == 0.25 && r.values[4] == 0.25);
  // Row 3's uniform is the THIRD draw of its stream, not the second: had the
  // rejected row's draw been rolled back, rows 1 and 3 would be consecutive
  // draws of one stream and a rerun that rejects nothing would reproduce
  // row 3 as its row 2.
  calls = -100;  // never reject
  const AlgorithmResult clean = run_fixed_param(ex.executor(), host, cfg);
  expect("clean rerun", clean.return_code == 0 && clean.rows() == 3);
  if (clean.rows() != 3) return;
  expect("the rejected row consumed its draw",
         r.values[1] == clean.values[1] && r.values[5] == clean.values[5] &&
             clean.values[3] != clean.values[5]);
}

// Multi-path Pathfinder is held (Stan 2.40's multi-path service reads past
// the end of an array), so the C++ entry point runs one path and refuses
// more before touching the model.
static void test_pathfinder_single_only() {
  using namespace stanli;
  const int D = 3;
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

  const AlgorithmHost host;
  PathfinderRunConfig cfg;
  expect("pathfinder defaults to one path", cfg.num_paths == 1);
  cfg.seed = 99;
  cfg.num_draws = 300;
  expect("pathfinder capacity", pathfinder_max_draws(cfg) == 300);
  const AlgorithmResult r = run_pathfinder_paths(ex.executor(), host, cfg);
  expect("single path runs: " + r.message, r.return_code == 0);
  expect("single path rows", r.rows() == 300 && r.n_columns == D &&
                                 r.lp.size() == 300 && r.path.size() == 300);

  cfg.num_paths = 4;
  cfg.num_psis_draws = 250;
  cfg.psis_resample = true;
  expect("multi-path capacity (psis)", pathfinder_max_draws(cfg) == 250);
  const AlgorithmResult mp1 = run_pathfinder_paths(ex.executor(), host, cfg);
  const AlgorithmResult mp2 = run_pathfinder_paths(ex.executor(), host, cfg);
  expect("multi-path runs: " + mp1.message, mp1.return_code == 0);
  expect("multi-path rows", mp1.rows() == 250 && mp1.n_columns == D &&
                                mp1.lp.size() == 250 && mp1.path.size() == 250);
  bool all_finite = true;
  for (double v : mp1.values) all_finite = all_finite && std::isfinite(v);
  for (double v : mp1.lp) all_finite = all_finite && std::isfinite(v);
  expect("multi-path draws finite", all_finite);
  expect("multi-path reproducible by seed",
         mp1.values == mp2.values && mp1.lp == mp2.lp && mp1.path == mp2.path);

  cfg.psis_resample = false;
  expect("multi-path capacity (no psis)", pathfinder_max_draws(cfg) == 4 * 300);
  const AlgorithmResult mp_raw = run_pathfinder_paths(ex.executor(), host, cfg);
  expect("multi-path no-psis runs: " + mp_raw.message,
         mp_raw.return_code == 0 && mp_raw.rows() == 4 * 300);

  // calculate_lp = false skips PSIS resampling even when psis_resample = true
  // and routes through ordinary single-path emission (retaining num_elbo_draws
  // finite-lp draws per path and emitting NaN lp for the remaining fresh
  // draws).
  cfg.psis_resample = true;
  cfg.calculate_lp = false;
  cfg.num_draws = 15;
  cfg.num_elbo_draws = 5;
  expect("multi-path capacity (calculate_lp=false)",
         pathfinder_max_draws(cfg) == 4 * 15);
  const AlgorithmResult mp_nolp =
      run_pathfinder_paths(ex.executor(), host, cfg);
  expect("multi-path calculate_lp=false runs: " + mp_nolp.message,
         mp_nolp.return_code == 0 && mp_nolp.rows() == 4 * 15);
  int finite_lp = 0;
  int nan_lp = 0;
  for (double v : mp_nolp.lp) {
    if (std::isfinite(v))
      ++finite_lp;
    else if (std::isnan(v))
      ++nan_lp;
  }
  expect("multi-path calculate_lp=false retains ELBO draws and emits NaN extra",
         finite_lp == 4 * 5 && nan_lp == 4 * 10);

  // num_draws <= num_elbo_draws emits only retained ELBO draws.
  cfg.num_draws = 5;
  cfg.num_elbo_draws = 10;
  const AlgorithmResult mp_le = run_pathfinder_paths(ex.executor(), host, cfg);
  bool le_all_finite = true;
  for (double v : mp_le.lp) le_all_finite = le_all_finite && std::isfinite(v);
  expect("multi-path num_draws <= num_elbo_draws runs with finite lp",
         mp_le.return_code == 0 && mp_le.rows() == 4 * 5 && le_all_finite);

  // Stochastic GQ duplicate reuse: oversample draws so duplicate picks occur,
  // verify duplicate (path, lp_approx, lp) picks reuse the cached row without
  // re-consuming the GQ RNG stream.
  {
    int gq_calls = 0;
    AlgorithmHost gq_host;
    gq_host.names = {"gq_draw"};
    gq_host.row = [&](const double*, double* out_row, WaRng& rng) {
      ++gq_calls;
      out_row[0] = stan::math::normal_rng(0.0, 1.0, rng.gen());
    };
    PathfinderRunConfig gcfg;
    gcfg.seed = 123;
    gcfg.num_paths = 2;
    gcfg.num_draws = 5;
    gcfg.num_elbo_draws = 5;
    gcfg.psis_resample = true;
    gcfg.calculate_lp = true;
    gcfg.num_psis_draws = 40;
    const AlgorithmResult gr =
        run_pathfinder_paths(ex.executor(), gq_host, gcfg);
    bool dup_consistent = true;
    int dup_pairs = 0;
    for (size_t i = 0; i < gr.rows(); ++i) {
      for (size_t j = i + 1; j < gr.rows(); ++j) {
        if (gr.path[i] == gr.path[j] && gr.lp_approx[i] == gr.lp_approx[j] &&
            gr.lp[i] == gr.lp[j]) {
          ++dup_pairs;
          dup_consistent = dup_consistent && (gr.values[i] == gr.values[j]);
        }
      }
    }
    expect("multi-path stochastic GQ duplicate reuse",
           gr.return_code == 0 && gr.rows() == 40 && dup_pairs > 0 &&
               dup_consistent && gq_calls <= 2 * 5);
  }

  // 0-parameter model refuses cleanly (no crash or undefined behavior).
  {
    DataMap np_data =
        DataMap::from_json(slurp("tests/fixtures/alg_noparam.json"));
    CompiledModel np_cm =
        compile_model(slurp("tests/fixtures/alg_noparam.mir"), np_data);
    Executor np_ex(std::move(np_cm.program));
    PathfinderRunConfig zcfg;
    zcfg.seed = 11;
    zcfg.num_paths = 2;
    zcfg.num_draws = 5;
    zcfg.num_psis_draws = 5;
    const AlgorithmResult zr = run_pathfinder_paths(np_ex, host, zcfg);
    expect("multi-path 0-parameter model refuses cleanly",
           zr.return_code != 0 && zr.rows() == 0);
  }

  // Original stride_id preserved in path__ (chain_id + iter offset).
  {
    PathfinderRunConfig pcfg;
    pcfg.seed = 77;
    pcfg.chain_id = 10;
    pcfg.num_paths = 3;
    pcfg.num_draws = 5;
    pcfg.num_elbo_draws = 5;
    pcfg.psis_resample = false;
    pcfg.calculate_lp = false;
    const AlgorithmResult pr = run_pathfinder_paths(ex.executor(), host, pcfg);
    bool ids_ok = true;
    for (double pid : pr.path)
      ids_ok = ids_ok && (pid == 10.0 || pid == 11.0 || pid == 12.0);
    expect("multi-path stride_id preserves chain_id + iter offset",
           pr.return_code == 0 && ids_ok && pr.rows() == 3 * 5);
  }

  // All-paths-failed returns nonzero error (starting directly at the mode).
  cfg.calculate_lp = true;
  cfg.num_draws = 50;
  cfg.num_psis_draws = 25;
  const double at_mode[D] = {0.0, 0.0};
  cfg.inits = at_mode;
  const AlgorithmResult all_fail =
      run_pathfinder_paths(ex.executor(), host, cfg);
  expect("multi-path all-fail errors cleanly",
         all_fail.return_code != 0 && all_fail.rows() == 0);
  cfg.inits = nullptr;

  cfg.psis_resample = true;
  cfg.num_psis_draws = 0;
  expect("multi-path zero psis capacity", pathfinder_max_draws(cfg) == 0);
  const AlgorithmResult refused =
      run_pathfinder_paths(ex.executor(), host, cfg);
  expect("multi-path zero psis refused",
         refused.return_code != 0 && refused.rows() == 0 &&
             refused.message.find("num_psis_draws") != std::string::npos);

  // Check overflow-safe multiplication for large int32 inputs.
  cfg.psis_resample = false;
  cfg.num_paths = std::numeric_limits<int>::max();
  cfg.num_draws = std::numeric_limits<int>::max();
  expect("multi-path large int64 capacity",
         pathfinder_max_draws(cfg) ==
             (int64_t)std::numeric_limits<int>::max() *
                 (int64_t)std::numeric_limits<int>::max());
}

// Initialization must poll for cancellation before evaluating the point,
// including retries and invalid explicit inits.
static void test_init_cancellation() {
  using namespace stanli;
  const int D = 2;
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

  const double nan_init[2] = {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::quiet_NaN()};
  int polls = 0;
  AlgorithmHost host;
  host.poll = [&]() {
    ++polls;
    return true;
  };

  {
    polls = 0;
    FixedParamConfig cfg;
    cfg.init = nan_init;
    cfg.samples = 5;
    const AlgorithmResult r = run_fixed_param(ex.executor(), host, cfg);
    expect("fixed_param invalid init interrupted",
           r.return_code == 0 && r.interrupted && polls == 1);
  }
  {
    polls = 0;
    FixedParamConfig cfg;
    cfg.samples = 5;
    const AlgorithmResult r = run_fixed_param(ex.executor(), host, cfg);
    expect("fixed_param random init interrupted",
           r.return_code == 0 && r.interrupted && polls == 1);
  }
  {
    polls = 0;
    VariationalConfig cfg;
    cfg.init = nan_init;
    const AlgorithmResult r = run_variational(ex.executor(), host, cfg);
    expect("variational invalid init interrupted",
           r.return_code == 0 && r.interrupted && polls == 1);
  }
  {
    polls = 0;
    PathfinderRunConfig cfg;
    cfg.inits = nan_init;
    cfg.num_draws = 10;
    const AlgorithmResult r = run_pathfinder_paths(ex.executor(), host, cfg);
    expect("pathfinder invalid init interrupted",
           r.return_code == 0 && r.interrupted && polls == 1);
  }
  {
    polls = 0;
    OptimizeConfig cfg;
    cfg.init = nan_init;
    const OptimizeResult r = run_optimize(ex.executor(), host, cfg);
    expect("optimize invalid init interrupted",
           r.return_code == 0 && r.interrupted && polls == 1);
  }
}

// fixed_param, Laplace, and Pathfinder honor cfg.refresh: emit progress
// messages when refresh > 0 and stay silent when refresh == 0.
static void test_refresh_progress() {
  using namespace stanli;
  const int D = 2;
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

  std::vector<std::string> msgs;
  AlgorithmHost host;
  host.log = [&](int level, const std::string& text) {
    if (level == 0) msgs.push_back(text);
  };
  const auto has = [&](const std::string& needle) {
    for (const auto& m : msgs)
      if (m.find(needle) != std::string::npos) return true;
    return false;
  };
  const auto count = [&](const std::string& needle) {
    int n = 0;
    for (const auto& m : msgs)
      if (m.find(needle) != std::string::npos) ++n;
    return n;
  };

  // fixed_param
  {
    msgs.clear();
    FixedParamConfig cfg;
    cfg.samples = 3;
    cfg.refresh = 1;
    const AlgorithmResult r = run_fixed_param(ex.executor(), host, cfg);
    expect("fixed_param refresh=1 runs: " + r.message, r.return_code == 0);
    expect("fixed_param refresh=1 emits 3 iteration messages",
           count("Iteration:") == 3);

    msgs.clear();
    cfg.refresh = 0;
    const AlgorithmResult silent = run_fixed_param(ex.executor(), host, cfg);
    expect("fixed_param refresh=0 runs: " + silent.message,
           silent.return_code == 0);
    expect("fixed_param refresh=0 is silent", msgs.empty());
  }

  // Laplace
  {
    const double mode[2] = {0.0, 0.0};
    msgs.clear();
    LaplaceConfig cfg;
    cfg.draws = 3;
    cfg.refresh = 1;
    const AlgorithmResult r = run_laplace(ex.executor(), host, mode, cfg);
    expect("laplace refresh=1 runs: " + r.message, r.return_code == 0);
    expect("laplace refresh=1 emits Hessian/Cholesky/draws progress",
           has("Calculating Hessian") &&
               has("Calculating inverse of Cholesky factor") &&
               has("Generating draws") && count("iteration:") == 3);

    msgs.clear();
    cfg.refresh = 0;
    const AlgorithmResult silent = run_laplace(ex.executor(), host, mode, cfg);
    expect("laplace refresh=0 runs: " + silent.message,
           silent.return_code == 0);
    expect("laplace refresh=0 is silent", msgs.empty());
  }

  // Pathfinder
  {
    msgs.clear();
    PathfinderRunConfig cfg;
    cfg.seed = 99;
    cfg.num_draws = 10;
    cfg.refresh = 1;
    const AlgorithmResult r = run_pathfinder_paths(ex.executor(), host, cfg);
    expect("pathfinder refresh=1 runs: " + r.message, r.return_code == 0);
    expect(
        "pathfinder refresh=1 emits init/table/best progress",
        has("Initial log joint density") && has("Best Iter:") && has("ELBO"));

    msgs.clear();
    cfg.refresh = 0;
    const AlgorithmResult silent =
        run_pathfinder_paths(ex.executor(), host, cfg);
    expect("pathfinder refresh=0 runs: " + silent.message,
           silent.return_code == 0);
    expect("pathfinder refresh=0 is silent", msgs.empty());
  }
}

int main() {
  test_pathfinder_single_only();
  test_fixed_param_stream();
  test_laplace_stream();
  test_rejected_row();
  test_init_cancellation();
  test_refresh_progress();
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("all algorithm stream tests passed\n");
  return 0;
}
