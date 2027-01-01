// The older single-path Pathfinder entry, run_pathfinder: determinism, the
// init it shares with NUTS, an explicit init, the per-iterate observer, and
// the Pareto k-hat diagnostic. test_capi expect_pathfinder checks its draws
// through the ABI and test_algorithms pins the service's stream.
#include "models.hpp"

#include <stanli/estimate.hpp>
#include <stanli/nuts.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
static void expect_in(const std::string& what, double got, double lo,
                      double hi) {
  if (!(got >= lo && got <= hi)) {
    ++failures;
    std::printf("FAIL %-28s got %.6g want in [%g, %g]\n", what.c_str(), got, lo,
                hi);
  }
}

int main() {
  using namespace stanli;

  // ---- determinism -----------------------------------------------------
  {
    OpListRunner ex(testmodels::std_normal(3));
    ex.value_ptr(1)[0] = 0.0;
    ex.value_ptr(2)[0] = 1.0;

    PathfinderConfig a;
    a.seed = 7;
    a.num_draws = 50;
    PathfinderResult r1 = run_pathfinder(ex.executor(), a);
    PathfinderResult r2 = run_pathfinder(ex.executor(), a);
    expect("same seed, same draws", r1.draws == r2.draws);

    PathfinderConfig b = a;
    b.seed = 8;
    PathfinderResult r3 = run_pathfinder(ex.executor(), b);
    expect("new seed, new draws", r1.draws != r3.draws);
  }

  // ---- inits are shared with NUTS --------------------------------------
  // The comparison contract, same as WALNUTS's: for a matched (seed,
  // chain_id) Pathfinder starts its L-BFGS from the exact point run_nuts
  // draws, so a NUTS-vs-Pathfinder run compares methods and not starting
  // places. Path iterate 0 is that point, so its lp is the oracle.
  {
    OpListRunner ex(testmodels::std_normal(4));
    ex.value_ptr(1)[0] = 0.0;
    ex.value_ptr(2)[0] = 1.0;

    PathfinderConfig cfg;
    cfg.seed = 99;
    cfg.chain_id = 3;
    cfg.num_draws = 50;
    PathfinderResult r = run_pathfinder(ex.executor(), cfg);
    const auto p = cmdstan_init_point(ex.executor(), cfg.seed, cfg.chain_id,
                                      cfg.init_radius, nullptr);
    for (size_t i = 0; i < p.size(); ++i) ex.params_data()[i] = p[i];
    const double init_lp = ex.forward();
    expect("path non-empty", !r.path.empty());
    if (!r.path.empty())
      expect_in("path starts at the NUTS init", r.path[0].lp, init_lp - 1e-8,
                init_lp + 1e-8);
  }

  // ---- explicit init ---------------------------------------------------
  {
    OpListRunner ex(testmodels::std_normal(2));
    ex.value_ptr(1)[0] = 0.0;
    ex.value_ptr(2)[0] = 1.0;

    const double start[2] = {1.5, -1.5};
    PathfinderConfig cfg;
    cfg.seed = 11;
    cfg.num_draws = 50;
    cfg.init = start;
    PathfinderResult r = run_pathfinder(ex.executor(), cfg);
    ex.params_data()[0] = start[0];
    ex.params_data()[1] = start[1];
    const double want = ex.forward();
    expect("explicit init path non-empty", !r.path.empty());
    if (!r.path.empty())
      expect_in("path starts at the explicit init", r.path[0].lp, want - 1e-8,
                want + 1e-8);
  }

  // ---- per-iterate observer fires live ---------------------------------
  {
    auto m = testmodels::eight_schools();
    OpListRunner ex(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, ex);

    std::vector<PathIterate> seen;
    PathfinderConfig cfg;
    cfg.seed = 4242;
    cfg.num_draws = 100;
    PathfinderResult r = run_pathfinder(
        ex.executor(), cfg, [&](const PathIterate& it) { seen.push_back(it); });
    expect("observer saw every iterate", seen.size() == r.path.size());
    // The ELBO picks an iterate on the way up, never the starting point.
    expect("selected iterate past the start",
           r.selected_iter > 0 && r.selected_iter < (int)r.path.size() &&
               r.path[(size_t)r.selected_iter].lp > r.path[0].lp);
    for (size_t i = 0; i < seen.size() && i < r.path.size(); ++i)
      expect("observer iterate " + std::to_string(i),
             seen[i].iter == r.path[i].iter && seen[i].lp == r.path[i].lp);
  }

  // ---- the selected iterate and its ELBO -------------------------------
  // The first num_elbo_draws draws are the selected iterate's ELBO draws,
  // so its ELBO is their mean of lp - lp_approx, at full precision. Asking
  // for fewer draws than that changes neither the selection nor the ELBO.
  {
    auto m = testmodels::eight_schools();
    OpListRunner ex(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, ex);
    PathfinderConfig cfg;
    cfg.seed = 4242;
    cfg.num_draws = 100;
    const PathfinderResult r = run_pathfinder(ex.executor(), cfg);
    Eigen::ArrayXd ratio(cfg.num_elbo_draws);
    for (int i = 0; i < cfg.num_elbo_draws; ++i)
      ratio(i) = r.lp[(size_t)i] - r.lp_approx[(size_t)i];
    expect("selected ELBO is the mean over the ELBO draws",
           r.selected_elbo == ratio.mean());

    PathfinderConfig few = cfg;
    few.num_draws = 10;
    const PathfinderResult s = run_pathfinder(ex.executor(), few);
    expect("fewer draws than ELBO draws keeps num_draws",
           s.draws.size() == (size_t)few.num_draws);
    expect("fewer draws keeps the selected iterate",
           s.selected_iter == r.selected_iter);
    expect("fewer draws keeps the ELBO", s.selected_elbo == r.selected_elbo);
    expect("fewer draws are the leading draws",
           std::equal(s.draws.begin(), s.draws.end(), r.draws.begin()));
  }

  // ---- pareto_khat -----------------------------------------------------
  // Input is log importance ratios; psis_smooth_tail fits generalized Pareto
  // to exponentiated weight excesses exp(l_i - m) - exp(cutoff - m).
  {
    std::mt19937 rng(5);
    std::exponential_distribution<double> exp1(1.0);
    // Log of exponential weights has an exponential weight tail (shape ~0).
    std::vector<double> log_exp(4000);
    for (double& v : log_exp) v = std::log(exp1(rng));
    expect_in("khat of log(exp) weights", pareto_khat(log_exp), -0.2, 0.2);

    // Exponential log ratios produce Pareto(shape=1) weights.
    std::vector<double> exp_lr(4000);
    for (double& v : exp_lr) v = exp1(rng);
    expect_in("khat of exp log-ratios (Pareto weights)", pareto_khat(exp_lr),
              0.7, 1.3);

    // Log of Cauchy weights has Pareto(shape=1) weight tail.
    std::cauchy_distribution<double> cauchy(0.0, 1.0);
    std::vector<double> c(4000);
    for (double& v : c) v = std::log(std::fabs(cauchy(rng)) + 1e-12);
    expect_in("khat of log|Cauchy| weights", pareto_khat(c), 0.7, 1.4);

    expect("khat of too few points is not a number",
           std::isnan(pareto_khat(std::vector<double>{1.0, 2.0, 3.0})));
    {
      std::vector<double> r_nan(25, 0.0);
      r_nan[24] = std::numeric_limits<double>::quiet_NaN();
      expect("khat with NaN returns NaN", std::isnan(pareto_khat(r_nan)));
    }
    {
      std::vector<double> r_inf(25, -std::numeric_limits<double>::infinity());
      for (size_t i = 20; i < 25; ++i) r_inf[i] = (double)(i - 19);
      expect("khat with -inf cutoff returns NaN",
             std::isnan(pareto_khat(r_inf)));
    }
    {
      // S=80 -> M=16, grid=34, j=8 hits theta[8] == 0 exactly when weight
      // excesses have xstar=1 and xmax=3 (before shifting by max log ratio).
      std::vector<double> r_zero_k(80, 0.0);
      for (size_t i = 64; i < 79; ++i) r_zero_k[i] = std::log(2.0);
      r_zero_k[79] = std::log(4.0);
      const double kh = pareto_khat(r_zero_k);
      expect("khat at exact theta==0 grid point stays finite",
             std::isfinite(kh));
    }
    // Small tail sizes M = 5..9 (S = 25, 30, 35, 40, 45).
    for (size_t M = 5; M <= 9; ++M) {
      const size_t S = 5 * M;
      std::vector<double> strictly_inc(S, 0.0);
      for (size_t i = 0; i < M; ++i)
        strictly_inc[S - M + i] = 0.25 * static_cast<double>(i + 1);
      expect("khat small tail strictly increasing stays finite (M=" +
                 std::to_string(M) + ")",
             std::isfinite(pareto_khat(strictly_inc)));

      // Positive tied tail minimum (x[0] > 0, x[1] == x[0]): still fits.
      std::vector<double> tied_pos(S, 0.0);
      for (size_t i = 0; i < M; ++i)
        tied_pos[S - M + i] = (i < 2) ? 0.5 : 0.5 + 0.3 * (double)(i - 1);
      expect("khat small tail positive tie stays finite (M=" +
                 std::to_string(M) + ")",
             std::isfinite(pareto_khat(tied_pos)));

      // Constant tail strictly above cutoff -> 0.0 (no bogus GPD fit).
      std::vector<double> const_tail(S, 0.0);
      for (size_t i = 0; i < M; ++i) const_tail[S - M + i] = 1.0;
      expect("khat small constant tail above cutoff returns 0 (M=" +
                 std::to_string(M) + ")",
             pareto_khat(const_tail) == 0.0);

      // Zero quartile (at least floor(M/4 + 0.5) tail entries tied at cutoff).
      std::vector<double> zero_qt(S, 0.0);
      const size_t q1_count = static_cast<size_t>(std::floor(M / 4.0 + 0.5));
      for (size_t i = q1_count; i < M; ++i)
        zero_qt[S - M + i] = 0.5 * static_cast<double>(i + 1 - q1_count);
      expect("khat small tail zero quartile returns 0 (M=" + std::to_string(M) +
                 ")",
             pareto_khat(zero_qt) == 0.0);
    }
  }

  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("OK\n");
  return 0;
}
