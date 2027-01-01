// Multi-chain summaries and convergence diagnostics.
//
// The estimators are stan's own (stan/analyze/mcmc/): rank-normalized
// split-Rhat and bulk/tail ESS from Vehtari et al. 2021, and stan's MCSE.
// That is deliberate reuse rather than convenience -- these are the
// numbers `stansummary` prints, and a diagnostic that disagreed with
// CmdStan's by a little would be worse than none at all.
//
// The one estimator written here is E-BFMI, which stan computes inside
// its diagnostic services rather than exposing: see ebfmi() below.
//
// Living in the runtime rather than in the Python wrapper is what lets
// the CLI, the wheel and the browser report the same numbers.
#ifndef STANLI_DIAGNOSE_HPP
#define STANLI_DIAGNOSE_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace stanli {

// Draws are chain-major and packed: draw i of chain c, column j lives at
// draws[(c * n_draws + i) * n_cols + j]. This is the layout the C ABI
// fills and the layout numpy reshapes to (chains, draws, cols) for free.
struct DrawSet {
  const double* draws = nullptr;
  int64_t n_chains = 0;
  int64_t n_draws = 0;
  int64_t n_cols = 0;
  const double* at(int64_t chain, int64_t draw) const {
    return draws + ((chain * n_draws) + draw) * n_cols;
  }
};

// One row of the summary table, in stansummary's column order plus the
// rank-normalized pair that replaced the old single Rhat.
struct ParamSummary {
  std::string name;
  double mean = 0, sd = 0;
  double mcse_mean = 0, mcse_sd = 0;
  double q5 = 0, q50 = 0, q95 = 0;
  double ess_bulk = 0, ess_tail = 0;
  // rhat is max(bulk, tail): a parameter is converged only if both are,
  // and one number is what a user scans a table for.
  double rhat = 0, rhat_bulk = 0, rhat_tail = 0;
  // The quantiles summarize was asked for, in the order of its `probs`;
  // empty unless it was asked for any.
  std::vector<double> quantiles;
};

// Canonical sampler diagnostic columns, in CmdStan's order. Every C++, C ABI,
// and language binding table derives column order, count, and names from here.
#define STANLI_SAMPLER_COLUMNS(X)     \
  X(COL_LP, "lp__")                   \
  X(COL_ACCEPT_STAT, "accept_stat__") \
  X(COL_STEPSIZE, "stepsize__")       \
  X(COL_TREEDEPTH, "treedepth__")     \
  X(COL_N_LEAPFROG, "n_leapfrog__")   \
  X(COL_DIVERGENT, "divergent__")     \
  X(COL_ENERGY, "energy__")

enum SamplerCol {
#define STANLI_SAMPLER_COL_ENUM(id, name) id,
  STANLI_SAMPLER_COLUMNS(STANLI_SAMPLER_COL_ENUM)
#undef STANLI_SAMPLER_COL_ENUM
      N_SAMPLER_COLS
};

inline constexpr const char* kSamplerColumnNames[N_SAMPLER_COLS] = {
#define STANLI_SAMPLER_COL_NAME(id, name) name,
    STANLI_SAMPLER_COLUMNS(STANLI_SAMPLER_COL_NAME)
#undef STANLI_SAMPLER_COL_NAME
};

using SamplerRow = std::array<double, N_SAMPLER_COLS>;

// WALNUTS per-draw extra columns stored alongside the standard SamplerRow.
#define STANLI_WALNUTS_EXTRA_COLUMNS(X) \
  X(COL_REV_FAIL, "rev_fail__")         \
  X(COL_MAX_HALVINGS, "max_halvings__")

enum WalnutsExtraCol {
#define STANLI_WALNUTS_EXTRA_ENUM(id, name) id,
  STANLI_WALNUTS_EXTRA_COLUMNS(STANLI_WALNUTS_EXTRA_ENUM)
#undef STANLI_WALNUTS_EXTRA_ENUM
      N_WALNUTS_EXTRA_COLS
};

inline constexpr const char* kWalnutsExtraColumnNames[N_WALNUTS_EXTRA_COLS] = {
#define STANLI_WALNUTS_EXTRA_NAME(id, name) name,
    STANLI_WALNUTS_EXTRA_COLUMNS(STANLI_WALNUTS_EXTRA_NAME)
#undef STANLI_WALNUTS_EXTRA_NAME
};

using WalnutsExtraRow = std::array<double, N_WALNUTS_EXTRA_COLS>;

// Canonical per-parameter summary statistic columns, in STANLI_STAT_* order.
#define STANLI_SUMMARY_STAT_COLUMNS(X) \
  X(STAT_MEAN, "mean")                 \
  X(STAT_MCSE_MEAN, "mcse_mean")       \
  X(STAT_SD, "sd")                     \
  X(STAT_MCSE_SD, "mcse_sd")           \
  X(STAT_Q5, "q5")                     \
  X(STAT_Q50, "q50")                   \
  X(STAT_Q95, "q95")                   \
  X(STAT_ESS_BULK, "ess_bulk")         \
  X(STAT_ESS_TAIL, "ess_tail")         \
  X(STAT_RHAT, "r_hat")

enum SummaryStatCol {
#define STANLI_SUMMARY_STAT_ENUM(id, name) id,
  STANLI_SUMMARY_STAT_COLUMNS(STANLI_SUMMARY_STAT_ENUM)
#undef STANLI_SUMMARY_STAT_ENUM
      N_SUMMARY_STATS
};

inline constexpr const char* kSummaryStatNames[N_SUMMARY_STATS] = {
#define STANLI_SUMMARY_STAT_NAME(id, name) name,
    STANLI_SUMMARY_STAT_COLUMNS(STANLI_SUMMARY_STAT_NAME)
#undef STANLI_SUMMARY_STAT_NAME
};

// Betancourt's checks, in the form his stan_utility asks them.
// Thresholds are named constants below rather than buried in the
// formatter, because a user who wants to argue with one should be able
// to find it.
struct FitDiagnostics {
  int64_t n_chains = 0, n_draws = 0;
  int max_depth = 10;  // the configured limit, to interpret saturation

  std::vector<int64_t> divergent_by_chain;
  std::vector<int64_t> max_treedepth_by_chain;
  std::vector<double> ebfmi_by_chain;
  std::vector<double> stepsize_by_chain;     // adapted, final
  std::vector<double> accept_stat_by_chain;  // mean over post-warmup

  int64_t n_divergent = 0;
  int64_t n_max_treedepth = 0;

  // Worst over all parameters, with the parameter named: a summary line
  // that says "1.04" without saying which parameter is not actionable.
  double max_rhat = 0;
  std::string max_rhat_param;
  double min_ess_bulk = 0;
  std::string min_ess_bulk_param;
  double min_ess_tail = 0;
  std::string min_ess_tail_param;
};

// Thresholds. Rhat 1.01 and ESS 100/chain are Vehtari et al. 2021, which
// is what the rank-normalized estimators above are from -- Betancourt's
// older 1.1 was calibrated for the older estimator and is too loose for
// this one. E-BFMI 0.3 is Stan's current threshold; Betancourt's
// original paper says 0.2 and Stan tightened it.
inline constexpr double kRhatThreshold = 1.01;
inline constexpr double kEssPerChainThreshold = 100.0;
inline constexpr double kEbfmiThreshold = 0.3;

// E-BFMI, the energy Bayesian fraction of missing information
// (Betancourt, "A Conceptual Introduction to Hamiltonian Monte Carlo",
// eq. 66). The estimator is the ratio of the mean square of successive
// energy differences to the marginal energy variance:
//
//   E-BFMI = sum_i (E_i - E_{i-1})^2 / sum_i (E_i - mean(E))^2
//
// Low values mean the momentum resampling is not moving the chain across
// the energy distribution, so the sampler explores the tails badly --
// the failure mode a heavy-tailed posterior produces and that Rhat and
// ESS are both blind to. Returns NaN for fewer than 2 draws or a
// degenerate (zero-variance) energy sequence.
double ebfmi(const double* energy, int64_t n, int64_t stride);

// Per-parameter summary over all chains. `names` may be shorter than
// n_cols; missing names come out empty.
std::vector<ParamSummary> summarize(const DrawSet& d,
                                    const std::vector<std::string>& names);

// The same, also filling ParamSummary::quantiles with the quantile of each
// column at every probability in `probs` (each in [0, 1]), by
// stan::math::quantile, which is what stansummary's --percentiles uses.
std::vector<ParamSummary> summarize(const DrawSet& d,
                                    const std::vector<std::string>& names,
                                    const std::vector<double>& probs);

// Whole-fit diagnostics. `stats` is the sampler columns in the same
// chain-major packing as `d`, N_SAMPLER_COLS wide; pass a null stats
// pointer to compute only the Rhat/ESS half.
FitDiagnostics diagnose(const DrawSet& d,
                        const std::vector<ParamSummary>& summary,
                        const double* stats, int max_depth);

// Whole-fit diagnostics computed directly from `d`, without computing the
// summary statistics that diagnostics do not use (mean, sd, quantiles, MCSE).
// Produces the exact same FitDiagnostics as diagnose(d, summarize(d, names),
// stats, max_depth).
FitDiagnostics diagnose_draws(const DrawSet& d,
                              const std::vector<std::string>& names,
                              const double* stats, int max_depth);

// Overload reading parameter names from a C array of `d.n_cols` pointers
// (each entry may be null, treated as empty; `names` itself may be null).
FitDiagnostics diagnose_draws(const DrawSet& d, const char* const* names,
                              const double* stats, int max_depth);

// stansummary's table. Column widths adapt to the data.
std::string format_summary(const std::vector<ParamSummary>& s);

// How format_summary_with lays the table out. sig_figs > 0 prints every
// statistic with that many significant digits, as stansummary's --sig_figs
// does; otherwise the default fixed-point layout. Non-empty `percentiles`
// (in percent, the probs given to summarize times 100) replaces the 5%, 50%
// and 95% columns with ParamSummary::quantiles.
struct SummaryFormat {
  int sig_figs = 0;
  std::vector<double> percentiles;
};
std::string format_summary_with(const std::vector<ParamSummary>& s,
                                const SummaryFormat& format);

// Betancourt's checks as prose: one line per check, each either a
// confirmation or a specific complaint with the number that failed and
// what to do about it. Empty problems produce "no problems detected".
std::string format_diagnostics(const FitDiagnostics& d);

// The same report with its verdict as numbers: checks that failed, and
// checks that could not be computed.
struct DiagnosticReport {
  std::string text;
  int failed = 0;
  int unavailable = 0;
};
DiagnosticReport diagnostic_report(const FitDiagnostics& d);

// What one finished chain reports about its own post-warmup transitions.
struct ChainProblems {
  int64_t n_divergent = 0;
  int64_t n_max_treedepth = 0;
  double ebfmi = 0;  // NaN when undefined
};

// The warnings printed after sampling, one paragraph per problem found, in
// CmdStanR's wording and order: divergences, maximum treedepth, E-BFMI.
// Empty when nothing is wrong. `transitions_per_chain` counts post-warmup
// transitions. A chain with undefined E-BFMI is reported only when it ran at
// least three transitions, below which the estimator has nothing to say.
std::string format_sampling_warnings(const std::vector<ChainProblems>& chains,
                                     int64_t transitions_per_chain,
                                     int max_depth);

}  // namespace stanli

#endif
