#include <stanli/eigen_instances.hpp>  // first: see the header
#include <stanli/diagnose.hpp>
#include <stanli/threading.hpp>

#include <boost/accumulators/accumulators.hpp>
#include <boost/accumulators/statistics/stats.hpp>
#include <boost/accumulators/statistics/variance.hpp>
#include <boost/math/distributions/normal.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/autocorrelation.hpp>
#include <stan/math/prim/fun/mean.hpp>
#include <stan/math/prim/fun/quantile.hpp>
#include <stan/math/prim/fun/variance.hpp>
#include <unsupported/Eigen/FFT>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <limits>
#if !defined(__EMSCRIPTEN__)
#include <system_error>
#include <thread>
#endif
#include <utility>
#include <vector>

namespace stanli {

namespace {

// Local copies of stan::analyze::{is_finite_and_varies, rhat}: their upstream
// headers include <stan/math/prim.hpp> solely for Eigen::MatrixXd.
bool is_finite_and_varies(const Eigen::MatrixXd& chains) {
  const size_t num_chains = chains.cols();
  const size_t num_samples = chains.rows();
  if (num_samples < 2) return false;
  Eigen::VectorXd first_draws = Eigen::VectorXd::Zero(num_chains);
  for (size_t i = 0; i < num_chains; ++i) {
    first_draws(i) = chains.col(i)(0);
    for (size_t j = 0; j < num_samples; ++j) {
      if (!std::isfinite(chains.col(i)(j))) return false;
    }
    if (chains.col(i).isApproxToConstant(first_draws(i))) return false;
  }
  if (num_chains > 1 && first_draws.isApproxToConstant(first_draws(0))) {
    return false;
  }
  return true;
}

double rhat(const Eigen::MatrixXd& chains) {
  const Eigen::Index num_chains = chains.cols();
  const Eigen::Index num_draws = chains.rows();
  Eigen::RowVectorXd within_chain_means = chains.colwise().mean();
  double across_chain_mean = within_chain_means.mean();
  double between_variance =
      num_draws *
      (within_chain_means.array() - across_chain_mean).square().sum() /
      (num_chains - 1);
  double within_variance = ((chains.rowwise() - within_chain_means)
                                .array()
                                .square()
                                .colwise()
                                .sum() /
                            (num_draws - 1.0))
                               .sum() /
                           num_chains;
  return std::sqrt((between_variance / within_variance + num_draws - 1) /
                   num_draws);
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int64_t kColTile = 32;

// Per-worker reusable scratch buffers so we never reallocate Eigen matrices or
// rebuild Eigen::FFT twiddle tables on every column/chain.
struct WorkerScratch {
  Eigen::MatrixXd split_draws;
  Eigen::MatrixXd z;
  Eigen::MatrixXd draws_ctr;
  Eigen::MatrixXd split_ctr;
  std::vector<std::pair<double, int>> val_idx;

  // FFT + ESS scratch (reused across all chains and columns in this worker).
  Eigen::FFT<double> fft;
  Eigen::VectorXd centered_signal;
  Eigen::Matrix<std::complex<double>, Eigen::Dynamic, 1> freqvec;
  Eigen::Matrix<std::complex<double>, Eigen::Dynamic, 1> ac_tmp;
  Eigen::MatrixXd acov;
  Eigen::VectorXd chain_mean;
  Eigen::VectorXd chain_var;
  Eigen::VectorXd cov_col;
  Eigen::VectorXd rho_hat_t;
  Eigen::VectorXd acov_t;
};

// Precomputes boost::math::quantile(normal(0, 1), (i + 1 - 0.375) / (N + 0.25))
// for i = 0..N-1. Shared read-only across worker threads; exact 0-ULP match to
// stan::analyze::rank_transform for untied ranks.
std::vector<double> make_rank_normal_table(Eigen::Index size) {
  std::vector<double> table;
  if (size <= 0) return table;
  table.resize((size_t)size);
  const boost::math::normal_distribution<double> dist;
  const double denom = (double)size + 0.25;
  for (Eigen::Index i = 0; i < size; ++i) {
    const double p = ((double)(i + 1) - 0.375) / denom;
    table[(size_t)i] = boost::math::quantile(dist, p);
  }
  return table;
}

// Exact match to stan::analyze::rank_transform(chains), writing into pre-sized
// `out` and leaving `val_idx` sorted by value so callers can read exact
// quantiles in O(1) without sorting again.
void rank_transform_into(const Eigen::MatrixXd& chains,
                         const std::vector<double>& z_table,
                         std::vector<std::pair<double, int>>& val_idx,
                         Eigen::MatrixXd& out) {
  const Eigen::Index rows = chains.rows();
  const Eigen::Index cols = chains.cols();
  const Eigen::Index size = rows * cols;
  val_idx.resize((size_t)size);
  const double* src = chains.data();
  for (Eigen::Index i = 0; i < size; ++i) {
    val_idx[(size_t)i] = {src[i], (int)i};
  }
  std::sort(val_idx.begin(), val_idx.end(),
            [](const std::pair<double, int>& a,
               const std::pair<double, int>& b) { return a.first < b.first; });

  out.resize(rows, cols);
  double* dst = out.data();
  const boost::math::normal_distribution<double> dist;
  const double denom = (double)size + 0.25;
  for (Eigen::Index i = 0; i < size; ++i) {
    Eigen::Index j = i + 1;
    if (j == size || val_idx[(size_t)j].first != val_idx[(size_t)i].first) {
      dst[val_idx[(size_t)i].second] = z_table[(size_t)i];
      continue;
    }
    double sum_ranks = (double)j;
    Eigen::Index count = 1;
    while (j < size && val_idx[(size_t)j].first == val_idx[(size_t)i].first) {
      sum_ranks += (double)(j + 1);
      ++j;
      ++count;
    }
    const double avg_rank = sum_ranks / (double)count;
    const double p = (avg_rank - 0.375) / denom;
    const double q = boost::math::quantile(dist, p);
    for (Eigen::Index k = i; k < j; ++k) {
      dst[val_idx[(size_t)k].second] = q;
    }
    i = j - 1;
  }
}

// Rank-transforms |split_draws - median| directly into `out` without allocating
// an intermediate folded matrix.
void rank_transform_folded_into(const Eigen::MatrixXd& split_draws,
                                double median,
                                const std::vector<double>& z_table,
                                std::vector<std::pair<double, int>>& val_idx,
                                Eigen::MatrixXd& out) {
  const Eigen::Index rows = split_draws.rows();
  const Eigen::Index cols = split_draws.cols();
  const Eigen::Index size = rows * cols;
  val_idx.resize((size_t)size);
  const double* src = split_draws.data();
  for (Eigen::Index i = 0; i < size; ++i) {
    val_idx[(size_t)i] = {std::abs(src[i] - median), (int)i};
  }
  std::sort(val_idx.begin(), val_idx.end(),
            [](const std::pair<double, int>& a,
               const std::pair<double, int>& b) { return a.first < b.first; });

  out.resize(rows, cols);
  double* dst = out.data();
  const boost::math::normal_distribution<double> dist;
  const double denom = (double)size + 0.25;
  for (Eigen::Index i = 0; i < size; ++i) {
    Eigen::Index j = i + 1;
    if (j == size || val_idx[(size_t)j].first != val_idx[(size_t)i].first) {
      dst[val_idx[(size_t)i].second] = z_table[(size_t)i];
      continue;
    }
    double sum_ranks = (double)j;
    Eigen::Index count = 1;
    while (j < size && val_idx[(size_t)j].first == val_idx[(size_t)i].first) {
      sum_ranks += (double)(j + 1);
      ++j;
      ++count;
    }
    const double avg_rank = sum_ranks / (double)count;
    const double p = (avg_rank - 0.375) / denom;
    const double q = boost::math::quantile(dist, p);
    for (Eigen::Index k = i; k < j; ++k) {
      dst[val_idx[(size_t)k].second] = q;
    }
    i = j - 1;
  }
}

// Exact match to stan::math::quantile(vec, p) given `val_idx` already sorted by
// `.first` (with no NaNs).
double quantile_from_sorted(const std::vector<std::pair<double, int>>& val_idx,
                            double p) {
  const size_t n_sample = val_idx.size();
  if (n_sample == 0) return kNaN;
  if (n_sample == 1) return val_idx[0].first;
  if (p == 0.0) return val_idx[0].first;
  if (p == 1.0) return val_idx[n_sample - 1].first;
  const size_t nm1 = n_sample - 1;
  const double index = (double)nm1 * p;
  const size_t lo = static_cast<size_t>(index);
  const double h = index - (double)lo;
  if (h == 0.0) return val_idx[lo].first;
  return (1.0 - h) * val_idx[lo].first + h * val_idx[lo + 1].first;
}

// Exact match to stan::analyze::ess(chains), reusing `ws.fft` and buffers.
double ess_with_workspace(const Eigen::MatrixXd& chains, WorkerScratch& ws) {
  const Eigen::Index num_chains = chains.cols();
  const Eigen::Index draws_per_chain = chains.rows();
  if (draws_per_chain < 4) {
    return kNaN;
  }

  ws.acov.resize(draws_per_chain, num_chains);
  ws.chain_mean.resize(num_chains);
  ws.chain_var.resize(num_chains);
  ws.cov_col.resize(draws_per_chain);

  const size_t N = (size_t)draws_per_chain;
  const size_t M = stan::math::internal::fft_next_good_size(N);
  const size_t Mt2 = 2 * M;
  if ((size_t)ws.centered_signal.size() != Mt2) {
    ws.centered_signal.resize((Eigen::Index)Mt2);
    ws.freqvec.resize((Eigen::Index)Mt2);
    ws.ac_tmp.resize((Eigen::Index)Mt2);
  }

  for (Eigen::Index i = 0; i < num_chains; ++i) {
    Eigen::Map<const Eigen::VectorXd> draw_col(chains.col(i).data(),
                                               draws_per_chain);
    const double col_mean = draw_col.mean();
    ws.chain_mean(i) = col_mean;

    // Exact match to stan::analyze::autocorrelation(draw_col, cov_col, fft).
    ws.centered_signal.setZero();
    ws.centered_signal.head(draws_per_chain) = draw_col.array() - col_mean;
    ws.fft.fwd(ws.freqvec, ws.centered_signal);
    ws.freqvec = ws.freqvec.cwiseAbs2();
    ws.fft.inv(ws.ac_tmp, ws.freqvec);
    ws.cov_col =
        ws.ac_tmp.head(draws_per_chain).real().array() / (double)(N * N * 2);
    ws.cov_col /= ws.cov_col(0);

    boost::accumulators::accumulator_set<
        double, boost::accumulators::stats<boost::accumulators::tag::variance>>
        acc;
    for (Eigen::Index n = 0; n < draws_per_chain; ++n) {
      acc(draw_col(n));
    }
    ws.acov.col(i) = ws.cov_col.array() * boost::accumulators::variance(acc);
    ws.chain_var(i) =
        ws.acov(0, i) * (double)draws_per_chain / (double)(draws_per_chain - 1);
  }

  const double w_chain_var = stan::math::mean(ws.chain_var);
  double var_plus =
      w_chain_var * (double)(draws_per_chain - 1) / (double)draws_per_chain;
  if (num_chains > 1) {
    var_plus += stan::math::variance(ws.chain_mean);
  }

  ws.rho_hat_t.setZero(draws_per_chain);
  double rho_hat_even = 1.0;
  ws.rho_hat_t(0) = rho_hat_even;

  ws.acov_t.resize(num_chains);
  for (Eigen::Index i = 0; i < num_chains; ++i) {
    ws.acov_t(i) = ws.acov(1, i);
  }
  double rho_hat_odd = 1.0 - (w_chain_var - ws.acov_t.mean()) / var_plus;
  ws.rho_hat_t(1) = rho_hat_odd;

  size_t t = 1;
  while (t < (size_t)draws_per_chain - 4 && (rho_hat_even + rho_hat_odd > 0) &&
         !std::isnan(rho_hat_even + rho_hat_odd)) {
    for (Eigen::Index i = 0; i < num_chains; ++i) {
      ws.acov_t(i) = ws.acov.col(i)((Eigen::Index)(t + 1));
    }
    rho_hat_even = 1.0 - (w_chain_var - ws.acov_t.mean()) / var_plus;
    for (Eigen::Index i = 0; i < num_chains; ++i) {
      ws.acov_t(i) = ws.acov.col(i)((Eigen::Index)(t + 2));
    }
    rho_hat_odd = 1.0 - (w_chain_var - ws.acov_t.mean()) / var_plus;
    if ((rho_hat_even + rho_hat_odd) >= 0) {
      ws.rho_hat_t((Eigen::Index)(t + 1)) = rho_hat_even;
      ws.rho_hat_t((Eigen::Index)(t + 2)) = rho_hat_odd;
    }
    if (ws.rho_hat_t((Eigen::Index)(t + 1)) +
            ws.rho_hat_t((Eigen::Index)(t + 2)) >
        ws.rho_hat_t((Eigen::Index)(t - 1)) + ws.rho_hat_t((Eigen::Index)t)) {
      ws.rho_hat_t((Eigen::Index)(t + 1)) =
          (ws.rho_hat_t((Eigen::Index)(t - 1)) +
           ws.rho_hat_t((Eigen::Index)t)) /
          2.0;
      ws.rho_hat_t((Eigen::Index)(t + 2)) = ws.rho_hat_t((Eigen::Index)(t + 1));
    }
    t += 2;
  }

  const auto max_t = t;
  if (rho_hat_even > 0) {
    ws.rho_hat_t((Eigen::Index)(max_t + 1)) = rho_hat_even;
  }

  const double draws_total = (double)(num_chains * draws_per_chain);
  double tau_hat = -1.0 + 2.0 * ws.rho_hat_t.head((Eigen::Index)max_t).sum() +
                   ws.rho_hat_t((Eigen::Index)(max_t + 1));
  tau_hat = std::max(tau_hat, 1.0 / std::log10(draws_total));
  return draws_total / tau_hat;
}

void split_chains_into(const Eigen::MatrixXd& samples, Eigen::MatrixXd& out) {
  const Eigen::Index num_chains = samples.cols();
  const Eigen::Index num_draws = samples.rows();
  const Eigen::Index half = num_draws / 2;
  const Eigen::Index tail_start = (num_draws + 1) / 2;
  out.resize(half, num_chains * 2);
  for (Eigen::Index i = 0; i < num_chains; ++i) {
    out.col(2 * i) = samples.col(i).head(half);
    out.col(2 * i + 1) = samples.col(i).segment(tail_start, half);
  }
}

struct SplitRankDiag {
  double rhat = kNaN;
  double rhat_bulk = kNaN;
  double rhat_tail = kNaN;
  double ess_bulk = kNaN;
  double ess_tail = kNaN;
  // Exact quantiles of split_draws (valid iff `valid == true`).
  double q5 = kNaN;
  double q50 = kNaN;
  double q95 = kNaN;
  bool valid = false;
};

// Computes split rank-normalized R-hat (bulk & tail) and ESS (bulk & tail)
// in one shared pass over `split_draws`, matching Stan's
// split_rank_normalized_rhat and split_rank_normalized_ess bit-for-bit.
SplitRankDiag compute_split_rank_diag(const Eigen::MatrixXd& split_draws,
                                      const std::vector<double>& z_table,
                                      WorkerScratch& ws) {
  SplitRankDiag r;
  if (!is_finite_and_varies(split_draws)) {
    return r;
  }
  r.valid = true;

  // Bulk rank-normalization: runs once and feeds both rhat_bulk and ess_bulk,
  // while leaving ws.val_idx sorted so q5/q50/q95 are O(1).
  rank_transform_into(split_draws, z_table, ws.val_idx, ws.z);
  r.q5 = quantile_from_sorted(ws.val_idx, 0.05);
  r.q50 = quantile_from_sorted(ws.val_idx, 0.50);
  r.q95 = quantile_from_sorted(ws.val_idx, 0.95);

  r.rhat_bulk = rhat(ws.z);
  const bool can_ess = split_draws.rows() >= 4;
  if (can_ess) {
    r.ess_bulk = ess_with_workspace(ws.z, ws);
  }

  // Tail R-hat on |split_draws - median|.
  rank_transform_folded_into(split_draws, r.q50, z_table, ws.val_idx, ws.z);
  r.rhat_tail = rhat(ws.z);
  r.rhat = (std::isnan(r.rhat_bulk) || std::isnan(r.rhat_tail))
               ? kNaN
               : std::max(r.rhat_bulk, r.rhat_tail);

  if (can_ess) {
    ws.z = (split_draws.array() <= r.q5).cast<double>();
    const double ess_tail_05 = ess_with_workspace(ws.z, ws);
    ws.z = (split_draws.array() >= r.q95).cast<double>();
    const double ess_tail_95 = ess_with_workspace(ws.z, ws);
    if (std::isnan(ess_tail_05)) {
      r.ess_tail = ess_tail_95;
    } else if (std::isnan(ess_tail_95)) {
      r.ess_tail = ess_tail_05;
    } else {
      r.ess_tail = std::min(ess_tail_05, ess_tail_95);
    }
  }
  return r;
}

int64_t choose_n_threads(int64_t n_cols, int64_t n_total) {
#if !defined(__EMSCRIPTEN__)
  constexpr int64_t kParallelMinCols = 32;
  constexpr int64_t kParallelMinDraws = 64;
  if (n_cols < kParallelMinCols || n_total < kParallelMinDraws) return 1;
  unsigned int hw = std::thread::hardware_concurrency();
  if (stanli::cran_limit_cores()) hw = std::min<unsigned int>(hw, 2u);
  if (hw <= 1) return 1;
  return std::max<int64_t>(1, std::min<int64_t>((int64_t)hw, n_cols / 16));
#else
  (void)n_cols;
  (void)n_total;
  return 1;
#endif
}

int64_t choose_tile_cols(int64_t slice_cols, int64_t rows, int64_t cols) {
  if (slice_cols <= 1) return 1;
  constexpr int64_t kMaxTileBytes = 4 * 1024 * 1024;
  const int64_t elems_per_col = (rows > 0 && cols > 0) ? rows * cols : 1;
  const int64_t bytes_per_col =
      std::max<int64_t>(1, elems_per_col * (int64_t)sizeof(double));
  const int64_t max_by_mem =
      std::max<int64_t>(1, kMaxTileBytes / bytes_per_col);
  return std::max<int64_t>(1, std::min({kColTile, slice_cols, max_by_mem}));
}

template <typename Fn>
void run_parallel_slices(int64_t n_cols, int64_t n_threads, Fn&& fn) {
  if (n_threads <= 1) {
    fn(0, 0, n_cols);
    return;
  }
#if !defined(__EMSCRIPTEN__)
  std::vector<std::exception_ptr> errors((size_t)n_threads);
  std::vector<std::thread> threads;
  threads.reserve((size_t)(n_threads - 1));
  struct JoinGuard {
    std::vector<std::thread>& ts;
    ~JoinGuard() {
      for (auto& th : ts) {
        if (th.joinable()) th.join();
      }
    }
  } join_guard{threads};

  const int64_t q = n_cols / n_threads;
  const int64_t r = n_cols % n_threads;
  const auto slice_lo = [q, r](int64_t t) { return q * t + std::min(t, r); };
  const auto slice_hi = [q, r](int64_t t) {
    return q * (t + 1) + std::min(t + 1, r);
  };

  int64_t fallback_start = n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    const int64_t lo = slice_lo(t);
    const int64_t hi = slice_hi(t);
    try {
      threads.emplace_back([&, t, lo, hi]() {
        try {
          fn(t, lo, hi);
        } catch (...) {
          errors[(size_t)t] = std::current_exception();
        }
      });
    } catch (const std::system_error&) {
      fallback_start = t;
      break;
    }
  }

  const auto run_local = [&](int64_t t) {
    const int64_t lo = slice_lo(t);
    const int64_t hi = slice_hi(t);
    try {
      fn(t, lo, hi);
    } catch (...) {
      errors[(size_t)t] = std::current_exception();
    }
  };
  run_local(0);
  for (int64_t t = fallback_start; t < n_threads; ++t) {
    run_local(t);
  }

  for (auto& th : threads) {
    if (th.joinable()) th.join();
  }
  for (const auto& ep : errors) {
    if (ep) std::rethrow_exception(ep);
  }
#else
  fn(0, 0, n_cols);
#endif
}

void fill_sampler_diagnostics(const DrawSet& d, const double* stats,
                              int max_depth, FitDiagnostics& fd) {
  fd.n_chains = d.n_chains;
  fd.n_draws = d.n_draws;
  fd.max_depth = max_depth;

  if (stats != nullptr && d.n_chains > 0) {
    fd.divergent_by_chain.assign((size_t)d.n_chains, 0);
    fd.max_treedepth_by_chain.assign((size_t)d.n_chains, 0);
    fd.ebfmi_by_chain.assign((size_t)d.n_chains, kNaN);
    fd.stepsize_by_chain.assign((size_t)d.n_chains, kNaN);
    fd.accept_stat_by_chain.assign((size_t)d.n_chains, kNaN);
    for (int64_t c = 0; c < d.n_chains; ++c) {
      if (d.n_draws <= 0) continue;
      const double* base = stats + c * d.n_draws * N_SAMPLER_COLS;
      double acc = 0;
      for (int64_t i = 0; i < d.n_draws; ++i) {
        const double* row = base + i * N_SAMPLER_COLS;
        if (row[COL_DIVERGENT] != 0) fd.divergent_by_chain[(size_t)c]++;
        if ((int)row[COL_TREEDEPTH] >= max_depth)
          fd.max_treedepth_by_chain[(size_t)c]++;
        acc += row[COL_ACCEPT_STAT];
      }
      if (d.n_draws > 0) {
        fd.accept_stat_by_chain[(size_t)c] = acc / (double)d.n_draws;
        // The adapted stepsize is constant post-warmup; the last row
        // reports it, and taking the last rather than the first says so.
        fd.stepsize_by_chain[(size_t)c] =
            base[(d.n_draws - 1) * N_SAMPLER_COLS + COL_STEPSIZE];
      }
      fd.ebfmi_by_chain[(size_t)c] =
          ebfmi(base + COL_ENERGY, d.n_draws, N_SAMPLER_COLS);
      fd.n_divergent += fd.divergent_by_chain[(size_t)c];
      fd.n_max_treedepth += fd.max_treedepth_by_chain[(size_t)c];
    }
  }
}

struct PartialDiag {
  double max_rhat = 0;
  int64_t max_rhat_col = -1;
  double min_ess_bulk = 0;
  int64_t min_ess_bulk_col = -1;
  double min_ess_tail = 0;
  int64_t min_ess_tail_col = -1;
  bool first_rhat = true;
  bool first_bulk = true;
  bool first_tail = true;

  void consider(int64_t col, double rhat, double ess_bulk, double ess_tail) {
    if (!std::isnan(rhat) && (first_rhat || rhat > max_rhat)) {
      max_rhat = rhat;
      max_rhat_col = col;
      first_rhat = false;
    }
    if (!std::isnan(ess_bulk) && (first_bulk || ess_bulk < min_ess_bulk)) {
      min_ess_bulk = ess_bulk;
      min_ess_bulk_col = col;
      first_bulk = false;
    }
    if (!std::isnan(ess_tail) && (first_tail || ess_tail < min_ess_tail)) {
      min_ess_tail = ess_tail;
      min_ess_tail_col = col;
      first_tail = false;
    }
  }
};

template <typename NameLookup>
FitDiagnostics diagnose_draws_impl(const DrawSet& d, NameLookup&& name_at,
                                   const double* stats, int max_depth) {
  FitDiagnostics fd;
  fill_sampler_diagnostics(d, stats, max_depth, fd);

  const int64_t n_total =
      (d.n_chains > 0 && d.n_draws > 0) ? d.n_chains * d.n_draws : 0;
  const int64_t half = d.n_draws > 0 ? d.n_draws / 2 : 0;
  const int64_t tail_start = d.n_draws > 0 ? (d.n_draws + 1) / 2 : 0;
  const bool has_middle_draw = (d.n_draws > 0) && ((d.n_draws & 1) != 0);

  if (d.n_cols <= 0 || n_total <= 0 || d.draws == nullptr || half < 2) {
    fd.max_rhat = kNaN;
    fd.min_ess_bulk = kNaN;
    fd.min_ess_tail = kNaN;
    return fd;
  }

  const Eigen::Index split_cols = (Eigen::Index)(2 * d.n_chains);
  const Eigen::Index split_rows = (Eigen::Index)half;
  const std::vector<double> z_table =
      make_rank_normal_table(split_rows * split_cols);

  const int64_t n_threads = choose_n_threads(d.n_cols, n_total);
  std::vector<PartialDiag> partials((size_t)n_threads);

  run_parallel_slices(
      d.n_cols, n_threads, [&](int64_t t, int64_t col_begin, int64_t col_end) {
        if (col_begin >= col_end) return;
        WorkerScratch ws;
        const int64_t tile_cols =
            choose_tile_cols(col_end - col_begin, split_rows, split_cols);
        std::vector<Eigen::MatrixXd> tile_split((size_t)tile_cols);
        for (int64_t b = 0; b < tile_cols; ++b) {
          tile_split[(size_t)b].resize(split_rows, split_cols);
        }
        std::vector<uint8_t> middle_nan((size_t)tile_cols, 0);
        PartialDiag& local = partials[(size_t)t];

        for (int64_t tb = col_begin; tb < col_end; tb += tile_cols) {
          const int64_t tile_len = std::min(tile_cols, col_end - tb);
          if (has_middle_draw) {
            std::fill(middle_nan.begin(), middle_nan.begin() + tile_len, 0);
          }

          // Cache-friendly tiled extraction directly into split-chain matrices:
          // each draw row is read sequentially for `tile_len` adjacent columns.
          for (int64_t c = 0; c < d.n_chains; ++c) {
            for (int64_t i = 0; i < half; ++i) {
              const double* row = d.at(c, i) + tb;
              for (int64_t b = 0; b < tile_len; ++b) {
                tile_split[(size_t)b]((Eigen::Index)i, (Eigen::Index)(2 * c)) =
                    row[b];
              }
            }
            if (has_middle_draw) {
              const double* mid = d.at(c, half) + tb;
              for (int64_t b = 0; b < tile_len; ++b) {
                if (std::isnan(mid[b])) middle_nan[(size_t)b] = 1;
              }
            }
            for (int64_t i = 0; i < half; ++i) {
              const double* row = d.at(c, tail_start + i) + tb;
              for (int64_t b = 0; b < tile_len; ++b) {
                tile_split[(size_t)b]((Eigen::Index)i,
                                      (Eigen::Index)(2 * c + 1)) = row[b];
              }
            }
          }

          for (int64_t b = 0; b < tile_len; ++b) {
            if (has_middle_draw && middle_nan[(size_t)b]) continue;
            const SplitRankDiag r =
                compute_split_rank_diag(tile_split[(size_t)b], z_table, ws);
            local.consider(tb + b, r.rhat, r.ess_bulk, r.ess_tail);
          }
        }
      });

  // Deterministic reduction in ascending column/slice order so tie-breaking
  // matches the sequential 0..n_cols-1 scan identically.
  PartialDiag merged;
  for (int64_t t = 0; t < n_threads; ++t) {
    const PartialDiag& p = partials[(size_t)t];
    if (!p.first_rhat && (merged.first_rhat || p.max_rhat > merged.max_rhat)) {
      merged.max_rhat = p.max_rhat;
      merged.max_rhat_col = p.max_rhat_col;
      merged.first_rhat = false;
    }
    if (!p.first_bulk &&
        (merged.first_bulk || p.min_ess_bulk < merged.min_ess_bulk)) {
      merged.min_ess_bulk = p.min_ess_bulk;
      merged.min_ess_bulk_col = p.min_ess_bulk_col;
      merged.first_bulk = false;
    }
    if (!p.first_tail &&
        (merged.first_tail || p.min_ess_tail < merged.min_ess_tail)) {
      merged.min_ess_tail = p.min_ess_tail;
      merged.min_ess_tail_col = p.min_ess_tail_col;
      merged.first_tail = false;
    }
  }

  if (merged.first_rhat) {
    fd.max_rhat = kNaN;
  } else {
    fd.max_rhat = merged.max_rhat;
    fd.max_rhat_param = name_at(merged.max_rhat_col);
  }
  if (merged.first_bulk) {
    fd.min_ess_bulk = kNaN;
  } else {
    fd.min_ess_bulk = merged.min_ess_bulk;
    fd.min_ess_bulk_param = name_at(merged.min_ess_bulk_col);
  }
  if (merged.first_tail) {
    fd.min_ess_tail = kNaN;
  } else {
    fd.min_ess_tail = merged.min_ess_tail;
    fd.min_ess_tail_param = name_at(merged.min_ess_tail_col);
  }
  return fd;
}

std::string fmt(double v, int prec = 4) {
  if (std::isnan(v)) return "nan";
  char buf[64];
  // Large counts (n_leapfrog, ESS on a long run) read better without a
  // decimal point; small ones need the precision.
  if (std::fabs(v) >= 1e5 || (v != 0 && std::fabs(v) < 1e-3))
    std::snprintf(buf, sizeof buf, "%.*g", prec, v);
  else
    std::snprintf(buf, sizeof buf, "%.*f", prec, v);
  return buf;
}

}  // namespace

double ebfmi(const double* energy, int64_t n, int64_t stride) {
  if (n < 2) return kNaN;
  double mean = 0;
  for (int64_t i = 0; i < n; ++i) mean += energy[i * stride];
  mean /= (double)n;
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) {
    const double e = energy[i * stride];
    if (i > 0) {
      const double d = e - energy[(i - 1) * stride];
      num += d * d;
    }
    const double c = e - mean;
    den += c * c;
  }
  // A constant energy sequence is not "perfectly mixed", it is a chain
  // that never moved; reporting 0/0 as a number would read as a pass.
  if (den == 0) return kNaN;
  return num / den;
}

std::vector<ParamSummary> summarize(const DrawSet& d,
                                    const std::vector<std::string>& names) {
  return summarize(d, names, {});
}

std::vector<ParamSummary> summarize(const DrawSet& d,
                                    const std::vector<std::string>& names,
                                    const std::vector<double>& probs) {
  std::vector<ParamSummary> out;
  if (d.n_cols <= 0) return out;
  out.resize((size_t)d.n_cols);

  const int64_t n_total =
      (d.n_chains > 0 && d.n_draws > 0) ? d.n_chains * d.n_draws : 0;
  const auto fill_nan = [&probs](ParamSummary& s) {
    s.mean = s.sd = s.mcse_mean = s.mcse_sd = kNaN;
    s.q5 = s.q50 = s.q95 = kNaN;
    s.quantiles.assign(probs.size(), kNaN);
    s.ess_bulk = s.ess_tail = kNaN;
    s.rhat = s.rhat_bulk = s.rhat_tail = kNaN;
  };

  for (int64_t j = 0; j < d.n_cols; ++j) {
    if (j < (int64_t)names.size()) out[(size_t)j].name = names[(size_t)j];
  }

  if (n_total <= 0 || d.draws == nullptr) {
    for (auto& s : out) fill_nan(s);
    return out;
  }

  const int64_t half = d.n_draws / 2;
  const bool even_draws = (d.n_draws & 1) == 0;
  const Eigen::Index split_size =
      half >= 2 ? (Eigen::Index)(half * 2 * d.n_chains) : 0;
  const std::vector<double> z_table = make_rank_normal_table(split_size);

  const int64_t n_threads = choose_n_threads(d.n_cols, n_total);
  run_parallel_slices(
      d.n_cols, n_threads, [&](int64_t, int64_t col_begin, int64_t col_end) {
        if (col_begin >= col_end) return;
        WorkerScratch ws;
        const int64_t tile_cols =
            choose_tile_cols(col_end - col_begin, d.n_draws, d.n_chains);
        std::vector<Eigen::MatrixXd> tile_m((size_t)tile_cols);
        for (int64_t b = 0; b < tile_cols; ++b) {
          tile_m[(size_t)b].resize((Eigen::Index)d.n_draws,
                                   (Eigen::Index)d.n_chains);
        }

        for (int64_t tb = col_begin; tb < col_end; tb += tile_cols) {
          const int64_t tile_len = std::min(tile_cols, col_end - tb);
          for (int64_t c = 0; c < d.n_chains; ++c) {
            for (int64_t i = 0; i < d.n_draws; ++i) {
              const double* row = d.at(c, i) + tb;
              for (int64_t b = 0; b < tile_len; ++b) {
                tile_m[(size_t)b]((Eigen::Index)i, (Eigen::Index)c) = row[b];
              }
            }
          }

          for (int64_t b = 0; b < tile_len; ++b) {
            ParamSummary& s = out[(size_t)(tb + b)];
            const Eigen::MatrixXd& m = tile_m[(size_t)b];
            const Eigen::Map<const Eigen::VectorXd> flat(m.data(), m.size());
            if (flat.hasNaN()) {
              fill_nan(s);
              continue;
            }

            s.mean = flat.mean();
            const double sample_var =
                n_total > 1 ? (flat.array() - s.mean).square().sum() /
                                  (double)(n_total - 1)
                            : 0.0;
            // Sample sd (n-1), matching stansummary.
            s.sd = n_total > 1 ? std::sqrt(sample_var) : 0.0;

            // The rank-normalized estimators need a finite, varying split
            // matrix; they return NaN otherwise.
            SplitRankDiag diag;
            if (half >= 2) {
              split_chains_into(m, ws.split_draws);
              diag = compute_split_rank_diag(ws.split_draws, z_table, ws);
            }
            s.rhat_bulk = diag.rhat_bulk;
            s.rhat_tail = diag.rhat_tail;
            s.rhat = diag.rhat;
            s.ess_bulk = diag.ess_bulk;
            s.ess_tail = diag.ess_tail;

            // When n_draws is even, split_draws has the exact same multiset of
            // elements as flat, so q5/q50/q95 are already computed in O(1).
            if (even_draws && diag.valid) {
              s.q5 = diag.q5;
              s.q50 = diag.q50;
              s.q95 = diag.q95;
            } else {
              s.q5 = stan::math::quantile(flat, 0.05);
              s.q50 = stan::math::quantile(flat, 0.50);
              s.q95 = stan::math::quantile(flat, 0.95);
            }
            s.quantiles.clear();
            for (double p : probs)
              s.quantiles.push_back(stan::math::quantile(flat, p));

            // MCSE for mean and sd, matching stan::analyze::mcse_mean /
            // stan::analyze::mcse_sd bit-for-bit while reusing `ws.fft`.
            const bool m_ok = m.rows() >= 4 && is_finite_and_varies(m);
            if (m_ok) {
              s.mcse_mean = std::sqrt(sample_var / ess_with_workspace(m, ws));
            } else {
              s.mcse_mean = kNaN;
            }
            if (m.rows() >= 8 && m_ok) {
              ws.draws_ctr = (m.array() - s.mean).abs().matrix();
              split_chains_into(ws.draws_ctr, ws.split_ctr);
              const double ess_mean = ess_with_workspace(ws.split_ctr, ws);
              const double evar = ws.draws_ctr.array().square().mean();
              const double fourth_moment = ws.draws_ctr.array().pow(4).mean();
              const double varvar =
                  (fourth_moment - std::pow(evar, 2)) / ess_mean;
              const double varsd = varvar / evar / 4.0;
              s.mcse_sd = std::sqrt(varsd);
            } else {
              s.mcse_sd = kNaN;
            }
          }
        }
      });

  return out;
}

FitDiagnostics diagnose(const DrawSet& d,
                        const std::vector<ParamSummary>& summary,
                        const double* stats, int max_depth) {
  FitDiagnostics fd;
  fill_sampler_diagnostics(d, stats, max_depth, fd);

  // Worst-over-parameters, skipping NaN (a constant column carries no
  // information about convergence and must not become the reported worst).
  bool first_rhat = true, first_bulk = true, first_tail = true;
  for (const auto& s : summary) {
    if (!std::isnan(s.rhat) && (first_rhat || s.rhat > fd.max_rhat)) {
      fd.max_rhat = s.rhat;
      fd.max_rhat_param = s.name;
      first_rhat = false;
    }
    if (!std::isnan(s.ess_bulk) &&
        (first_bulk || s.ess_bulk < fd.min_ess_bulk)) {
      fd.min_ess_bulk = s.ess_bulk;
      fd.min_ess_bulk_param = s.name;
      first_bulk = false;
    }
    if (!std::isnan(s.ess_tail) &&
        (first_tail || s.ess_tail < fd.min_ess_tail)) {
      fd.min_ess_tail = s.ess_tail;
      fd.min_ess_tail_param = s.name;
      first_tail = false;
    }
  }
  if (first_rhat) fd.max_rhat = kNaN;
  if (first_bulk) fd.min_ess_bulk = kNaN;
  if (first_tail) fd.min_ess_tail = kNaN;
  return fd;
}

FitDiagnostics diagnose_draws(const DrawSet& d,
                              const std::vector<std::string>& names,
                              const double* stats, int max_depth) {
  return diagnose_draws_impl(
      d,
      [&names](int64_t col) -> std::string {
        return (col >= 0 && col < (int64_t)names.size()) ? names[(size_t)col]
                                                         : std::string();
      },
      stats, max_depth);
}

FitDiagnostics diagnose_draws(const DrawSet& d, const char* const* names,
                              const double* stats, int max_depth) {
  return diagnose_draws_impl(
      d,
      [names](int64_t col) -> std::string {
        return (names != nullptr && col >= 0 && names[col] != nullptr)
                   ? std::string(names[col])
                   : std::string();
      },
      stats, max_depth);
}

std::string format_summary(const std::vector<ParamSummary>& s) {
  size_t w = 8;
  for (const auto& r : s) w = std::max(w, r.name.size());
  const auto pad = [](std::string v, size_t n, bool left) {
    if (v.size() >= n) return v;
    const std::string sp(n - v.size(), ' ');
    return left ? v + sp : sp + v;
  };
  static constexpr int kNum = 11;
  std::string out = pad("name", w, true);
  for (const char* h : {"Mean", "MCSE", "StdDev", "5%", "50%", "95%",
                        "ESS_bulk", "ESS_tail", "R_hat"})
    out += pad(h, kNum, false);
  out += "\n";
  for (const auto& r : s) {
    out += pad(r.name, w, true);
    out += pad(fmt(r.mean), kNum, false);
    out += pad(fmt(r.mcse_mean), kNum, false);
    out += pad(fmt(r.sd), kNum, false);
    out += pad(fmt(r.q5), kNum, false);
    out += pad(fmt(r.q50), kNum, false);
    out += pad(fmt(r.q95), kNum, false);
    out += pad(fmt(r.ess_bulk, 0), kNum, false);
    out += pad(fmt(r.ess_tail, 0), kNum, false);
    out += pad(fmt(r.rhat, 3), kNum, false);
    out += "\n";
  }
  return out;
}

std::string format_summary_with(const std::vector<ParamSummary>& s,
                                const SummaryFormat& format) {
  if (format.sig_figs <= 0 && format.percentiles.empty())
    return format_summary(s);
  const auto number = [&format](double v, int fixed_prec) {
    if (format.sig_figs <= 0) return fmt(v, fixed_prec);
    if (std::isnan(v)) return std::string("nan");
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*g", format.sig_figs, v);
    return std::string(buf);
  };
  std::vector<std::string> headers = {"Mean", "MCSE", "StdDev"};
  if (format.percentiles.empty()) {
    headers.insert(headers.end(), {"5%", "50%", "95%"});
  } else {
    for (double p : format.percentiles) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%g%%", p);
      headers.push_back(buf);
    }
  }
  headers.insert(headers.end(), {"ESS_bulk", "ESS_tail", "R_hat"});
  std::vector<std::vector<std::string>> rows;
  for (const auto& r : s) {
    std::vector<std::string> row = {r.name, number(r.mean, 4),
                                    number(r.mcse_mean, 4), number(r.sd, 4)};
    if (format.percentiles.empty()) {
      for (double q : {r.q5, r.q50, r.q95}) row.push_back(number(q, 4));
    } else {
      for (size_t i = 0; i < format.percentiles.size(); ++i)
        row.push_back(
            number(i < r.quantiles.size() ? r.quantiles[i] : kNaN, 4));
    }
    row.push_back(fmt(r.ess_bulk, 0));
    row.push_back(fmt(r.ess_tail, 0));
    row.push_back(number(r.rhat, 3));
    rows.push_back(std::move(row));
  }
  size_t name_width = 8, width = 11;
  for (const auto& row : rows) {
    name_width = std::max(name_width, row[0].size());
    for (size_t i = 1; i < row.size(); ++i)
      width = std::max(width, row[i].size() + 2);
  }
  const auto pad = [](const std::string& v, size_t n, bool left) {
    if (v.size() >= n) return v;
    const std::string sp(n - v.size(), ' ');
    return left ? v + sp : sp + v;
  };
  std::string out = pad("name", name_width, true);
  for (const auto& h : headers) out += pad(h, width, false);
  out += "\n";
  for (const auto& row : rows) {
    out += pad(row[0], name_width, true);
    for (size_t i = 1; i < row.size(); ++i) out += pad(row[i], width, false);
    out += "\n";
  }
  return out;
}

std::string format_diagnostics(const FitDiagnostics& d) {
  return diagnostic_report(d).text;
}

DiagnosticReport diagnostic_report(const FitDiagnostics& d) {
  std::string out;
  int problems = 0;
  int unavailable = 0;
  const auto line = [&out](const std::string& s) { out += s + "\n"; };
  char buf[512];

  const int64_t n_total = d.n_chains * d.n_draws;
  if (!d.divergent_by_chain.empty()) {
    if (d.n_divergent > 0) {
      ++problems;
      std::snprintf(buf, sizeof buf,
                    "%lld of %lld transitions (%.1f%%) diverged. The "
                    "posterior is biased: raise adapt_delta above the "
                    "current target or reparameterize.",
                    (long long)d.n_divergent, (long long)n_total,
                    100.0 * (double)d.n_divergent / (double)n_total);
      line(buf);
    } else {
      line("No divergent transitions.");
    }

    if (d.n_max_treedepth > 0) {
      ++problems;
      std::snprintf(buf, sizeof buf,
                    "%lld of %lld transitions saturated the maximum "
                    "treedepth of %d. This costs efficiency, not "
                    "validity: raise max_depth.",
                    (long long)d.n_max_treedepth, (long long)n_total,
                    d.max_depth);
      line(buf);
    } else {
      std::snprintf(buf, sizeof buf,
                    "No transitions saturated the maximum treedepth of %d.",
                    d.max_depth);
      line(buf);
    }

    int bad_e = 0, missing_e = 0;
    double worst_e = 0;
    for (size_t c = 0; c < d.ebfmi_by_chain.size(); ++c) {
      const double e = d.ebfmi_by_chain[c];
      if (!std::isfinite(e)) {
        ++missing_e;
        continue;
      }
      if (e < kEbfmiThreshold) {
        if (bad_e == 0 || e < worst_e) worst_e = e;
        ++bad_e;
      }
    }
    if (bad_e > 0) {
      ++problems;
      std::snprintf(buf, sizeof buf,
                    "E-BFMI is below %.1f in %d of %lld chains (lowest "
                    "%.2f). The momentum resampling is not moving the "
                    "chain across the energy distribution, so the tails "
                    "are explored badly; reparameterize.",
                    kEbfmiThreshold, bad_e, (long long)d.n_chains, worst_e);
      line(buf);
    } else if (missing_e == 0) {
      std::snprintf(buf, sizeof buf, "E-BFMI is above %.1f in every chain.",
                    kEbfmiThreshold);
      line(buf);
    }
    if (missing_e > 0) {
      ++unavailable;
      line("E-BFMI is unavailable in " + std::to_string(missing_e) +
           (missing_e == 1 ? " chain" : " chains") +
           " (too few draws or non-varying energy).");
    }
  }

  if (std::isnan(d.max_rhat)) {
    ++unavailable;
    line("R-hat is unavailable (too few draws or non-varying parameters).");
  } else {
    char num1[64], num2[64];
    if (d.max_rhat > kRhatThreshold) {
      ++problems;
      std::snprintf(num1, sizeof num1, "%.3f", d.max_rhat);
      std::snprintf(num2, sizeof num2, "%.2f", kRhatThreshold);
      line(std::string("R-hat reaches ") + num1 + " (" + d.max_rhat_param +
           "), above " + num2 +
           ". The chains have not mixed; run longer warmup or reparameterize.");
    } else {
      std::snprintf(num1, sizeof num1, "%.2f", kRhatThreshold);
      std::snprintf(num2, sizeof num2, "%.3f", d.max_rhat);
      line(std::string("R-hat is below ") + num1 +
           " for every parameter (worst " + num2 + ", " + d.max_rhat_param +
           ").");
    }
  }

  // ESS is judged per chain, which is how the Vehtari et al. threshold is
  // stated: 100 per chain, not 100 overall.
  const double ess_floor = kEssPerChainThreshold * (double)d.n_chains;
  if (std::isnan(d.min_ess_bulk)) {
    ++unavailable;
    line("Bulk ESS is unavailable (too few draws or non-varying parameters).");
  } else {
    char num1[64], num2[64], num3[64];
    if (d.min_ess_bulk < ess_floor) {
      ++problems;
      std::snprintf(num1, sizeof num1, "%.0f", d.min_ess_bulk);
      std::snprintf(num2, sizeof num2, "%.0f", ess_floor);
      std::snprintf(num3, sizeof num3, "%.0f", kEssPerChainThreshold);
      line(std::string("Bulk ESS falls to ") + num1 + " (" +
           d.min_ess_bulk_param + "), below " + num2 + " (" + num3 +
           " per chain). The central estimates are noisy; draw more samples.");
    } else {
      std::snprintf(num1, sizeof num1, "%.0f", kEssPerChainThreshold);
      std::snprintf(num2, sizeof num2, "%.0f", d.min_ess_bulk);
      line(std::string("Bulk ESS is at least ") + num1 +
           " per chain for every parameter (worst " + num2 + ", " +
           d.min_ess_bulk_param + ").");
    }
  }
  if (std::isnan(d.min_ess_tail)) {
    ++unavailable;
    line("Tail ESS is unavailable (too few draws or non-varying parameters).");
  } else {
    char num1[64], num2[64];
    if (d.min_ess_tail < ess_floor) {
      ++problems;
      std::snprintf(num1, sizeof num1, "%.0f", d.min_ess_tail);
      std::snprintf(num2, sizeof num2, "%.0f", ess_floor);
      line(std::string("Tail ESS falls to ") + num1 + " (" +
           d.min_ess_tail_param + "), below " + num2 +
           ". The 5% and 95% quantiles are unreliable even where the mean is "
           "not; draw more samples.");
    } else {
      std::snprintf(num1, sizeof num1, "%.0f", kEssPerChainThreshold);
      std::snprintf(num2, sizeof num2, "%.0f", d.min_ess_tail);
      line(std::string("Tail ESS is at least ") + num1 +
           " per chain for every parameter (worst " + num2 + ", " +
           d.min_ess_tail_param + ").");
    }
  }

  if (problems == 0 && unavailable > 0)
    line("Diagnostics are incomplete; unavailable checks have not passed.");
  else if (problems == 0)
    line("No problems detected.");
  else
    line(problems == 1
             ? "1 diagnostic check failed."
             : std::to_string(problems) + " diagnostic checks failed.");
  return {out, problems, unavailable};
}

std::string format_sampling_warnings(const std::vector<ChainProblems>& chains,
                                     int64_t transitions_per_chain,
                                     int max_depth) {
  constexpr const char* kSeeWarnings =
      "See https://mc-stan.org/misc/warnings for details.\n";
  const int64_t n_chains = (int64_t)chains.size();
  const int64_t total = n_chains * transitions_per_chain;
  int64_t n_divergent = 0, n_max_treedepth = 0;
  int64_t n_low = 0, n_undefined = 0;
  for (const auto& c : chains) {
    n_divergent += c.n_divergent;
    n_max_treedepth += c.n_max_treedepth;
    if (std::isnan(c.ebfmi)) {
      if (transitions_per_chain >= 3) ++n_undefined;
    } else if (c.ebfmi < kEbfmiThreshold) {
      ++n_low;
    }
  }
  std::string out;
  char buf[256];
  const auto percent = [&](int64_t k) {
    return total > 0 ? 100.0 * (double)k / (double)total : 0.0;
  };
  if (n_divergent > 0) {
    std::snprintf(buf, sizeof buf,
                  "Warning: %lld of %lld (%.1f%%) transitions ended with a "
                  "divergence.\n",
                  (long long)n_divergent, (long long)total,
                  percent(n_divergent));
    if (!out.empty()) out += "\n";
    out += buf;
    out += kSeeWarnings;
  }
  if (n_max_treedepth > 0) {
    std::snprintf(buf, sizeof buf,
                  "Warning: %lld of %lld (%.1f%%) transitions hit the maximum "
                  "treedepth limit of %d.\n",
                  (long long)n_max_treedepth, (long long)total,
                  percent(n_max_treedepth), max_depth);
    if (!out.empty()) out += "\n";
    out += buf;
    out += kSeeWarnings;
  }
  if (n_undefined > 0) {
    std::snprintf(buf, sizeof buf,
                  "Warning: %lld of %lld chains have a NaN E-BFMI.\n",
                  (long long)n_undefined, (long long)n_chains);
    if (!out.empty()) out += "\n";
    out += buf;
    out += kSeeWarnings;
  }
  if (n_low > 0) {
    std::snprintf(buf, sizeof buf,
                  "Warning: %lld of %lld chains had an E-BFMI less than "
                  "%.1f.\n",
                  (long long)n_low, (long long)n_chains, kEbfmiThreshold);
    if (!out.empty()) out += "\n";
    out += buf;
    out += kSeeWarnings;
  }
  return out;
}

}  // namespace stanli
