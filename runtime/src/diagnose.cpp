#include <stanli/eigen_instances.hpp>  // first: see the header
#include <stanli/block_math_special.hpp>
#include <stanli/diagnose.hpp>
#include <stanli/threading.hpp>

#include <boost/accumulators/accumulators.hpp>
#include <boost/accumulators/statistics/stats.hpp>
#include <boost/accumulators/statistics/variance.hpp>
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

// Precomputes inv_Phi((i + 1 - 0.375) / (N + 0.25)) for i = 0..N-1. Shared
// read-only across worker threads; uses the pure-double AS241 approximation
// instead of Boost Math's normal quantile.
std::vector<double> make_rank_normal_table(Eigen::Index size) {
  std::vector<double> table;
  if (size <= 0) return table;
  table.resize((size_t)size);
  const double denom = (double)size + 0.25;
  for (Eigen::Index i = 0; i < size; ++i) {
    const double p = ((double)(i + 1) - 0.375) / denom;
    table[(size_t)i] = block_math::inv_Phi_unchecked_scalar(p);
  }
  return table;
}

// Exact match to stan::analyze::rank_transform(chains), writing into `out`
// and leaving `val_idx` sorted by value for O(1) quantile lookup.
template <typename KeyFn>
void rank_transform_by_into(const Eigen::MatrixXd& chains,
                            const std::vector<double>& z_table, KeyFn&& key,
                            std::vector<std::pair<double, int>>& val_idx,
                            Eigen::MatrixXd& out) {
  const Eigen::Index rows = chains.rows(), cols = chains.cols();
  const Eigen::Index size = rows * cols;
  val_idx.resize((size_t)size);
  const double* src = chains.data();
  for (Eigen::Index i = 0; i < size; ++i)
    val_idx[(size_t)i] = {key(src[i]), (int)i};
  std::sort(val_idx.begin(), val_idx.end());
  out.resize(rows, cols);
  double* dst = out.data();
  const double denom = (double)size + 0.25;
  for (Eigen::Index i = 0; i < size; ++i) {
    Eigen::Index j = i + 1;
    if (j == size || val_idx[(size_t)j].first != val_idx[(size_t)i].first) {
      dst[val_idx[(size_t)i].second] = z_table[(size_t)i];
      continue;
    }
    double sum_ranks = (double)j;
    for (; j < size && val_idx[(size_t)j].first == val_idx[(size_t)i].first;
         ++j)
      sum_ranks += (double)(j + 1);
    const double q = block_math::inv_Phi_unchecked_scalar(
        (sum_ranks / (double)(j - i) - 0.375) / denom);
    for (Eigen::Index k = i; k < j; ++k) dst[val_idx[(size_t)k].second] = q;
    i = j - 1;
  }
}

void rank_transform_into(const Eigen::MatrixXd& chains,
                         const std::vector<double>& z_table,
                         std::vector<std::pair<double, int>>& val_idx,
                         Eigen::MatrixXd& out) {
  rank_transform_by_into(
      chains, z_table, [](double v) { return v; }, val_idx, out);
}

// Rank-transforms |split_draws - median| directly into `out` without allocating
// an intermediate folded matrix.
void rank_transform_folded_into(const Eigen::MatrixXd& split_draws,
                                double median,
                                const std::vector<double>& z_table,
                                std::vector<std::pair<double, int>>& val_idx,
                                Eigen::MatrixXd& out) {
  rank_transform_by_into(
      split_draws, z_table, [median](double v) { return std::abs(v - median); },
      val_idx, out);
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

  auto rho_at = [&](size_t row) {
    for (Eigen::Index i = 0; i < num_chains; ++i)
      ws.acov_t(i) = ws.acov.col(i)((Eigen::Index)row);
    return 1.0 - (w_chain_var - ws.acov_t.mean()) / var_plus;
  };
  ws.acov_t.resize(num_chains);
  double rho_hat_odd = rho_at(1);
  ws.rho_hat_t(1) = rho_hat_odd;

  size_t t = 1;
  while (t < (size_t)draws_per_chain - 4 && (rho_hat_even + rho_hat_odd > 0) &&
         !std::isnan(rho_hat_even + rho_hat_odd)) {
    rho_hat_even = rho_at(t + 1);
    rho_hat_odd = rho_at(t + 2);
    const auto ti = (Eigen::Index)t;
    if ((rho_hat_even + rho_hat_odd) >= 0) {
      ws.rho_hat_t(ti + 1) = rho_hat_even;
      ws.rho_hat_t(ti + 2) = rho_hat_odd;
    }
    const double prev_pair = ws.rho_hat_t(ti - 1) + ws.rho_hat_t(ti);
    if (ws.rho_hat_t(ti + 1) + ws.rho_hat_t(ti + 2) > prev_pair) {
      ws.rho_hat_t(ti + 1) = prev_pair / 2.0;
      ws.rho_hat_t(ti + 2) = ws.rho_hat_t(ti + 1);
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
    r.ess_tail = std::isnan(ess_tail_05)   ? ess_tail_95
                 : std::isnan(ess_tail_95) ? ess_tail_05
                                           : std::min(ess_tail_05, ess_tail_95);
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

  const int64_t q = n_cols / n_threads;
  const int64_t r = n_cols % n_threads;
  const auto slice_lo = [q, r](int64_t t) { return q * t + std::min(t, r); };
  const auto slice_hi = [q, r](int64_t t) {
    return q * (t + 1) + std::min(t + 1, r);
  };

  const auto run_local = [&](int64_t t) {
    const int64_t lo = slice_lo(t), hi = slice_hi(t);
    try {
      fn(t, lo, hi);
    } catch (...) {
      errors[(size_t)t] = std::current_exception();
    }
  };
  auto join_all = [&] {
    for (auto& th : threads)
      if (th.joinable()) th.join();
  };
  // Declare after closures so unwinding joins workers before destroying them.
  struct JoinGuard {
    decltype(join_all)& fn;
    ~JoinGuard() { fn(); }
  } join_guard{join_all};
  int64_t fallback_start = n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    try {
      threads.emplace_back([&, t]() { run_local(t); });
    } catch (const std::system_error&) {
      fallback_start = t;
      break;
    }
  }
  run_local(0);
  for (int64_t t = fallback_start; t < n_threads; ++t) run_local(t);
  join_all();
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
    bool any_div_missing = false;
    bool any_td_missing = false;
    for (int64_t c = 0; c < d.n_chains; ++c) {
      if (d.n_draws <= 0) continue;
      const double* base = stats + c * d.n_draws * N_SAMPLER_COLS;
      double acc = 0;
      bool has_div = true;
      bool has_td = true;
      int64_t div_c = 0;
      int64_t td_c = 0;
      for (int64_t i = 0; i < d.n_draws; ++i) {
        const double* row = base + i * N_SAMPLER_COLS;
        const double dv = row[COL_DIVERGENT];
        if (!std::isfinite(dv)) {
          has_div = false;
        } else if (dv != 0.0) {
          ++div_c;
        }
        const double td = row[COL_TREEDEPTH];
        if (!std::isfinite(td) || td < 0.0 ||
            td > (double)std::numeric_limits<int>::max()) {
          has_td = false;
        } else if ((int)td >= max_depth) {
          ++td_c;
        }
        acc += row[COL_ACCEPT_STAT];
      }
      if (has_div) {
        fd.divergent_by_chain[(size_t)c] = div_c;
        fd.n_divergent += div_c;
      } else {
        fd.divergent_by_chain[(size_t)c] = -1;
        any_div_missing = true;
      }
      if (has_td) {
        fd.max_treedepth_by_chain[(size_t)c] = td_c;
        fd.n_max_treedepth += td_c;
      } else {
        fd.max_treedepth_by_chain[(size_t)c] = -1;
        any_td_missing = true;
      }
      fd.accept_stat_by_chain[(size_t)c] = acc / (double)d.n_draws;
      // The adapted stepsize is constant post-warmup; the last row
      // reports it, and taking the last rather than the first says so.
      fd.stepsize_by_chain[(size_t)c] =
          base[(d.n_draws - 1) * N_SAMPLER_COLS + COL_STEPSIZE];
      fd.ebfmi_by_chain[(size_t)c] =
          ebfmi(base + COL_ENERGY, d.n_draws, N_SAMPLER_COLS);
    }
    if (any_div_missing) fd.n_divergent = -1;
    if (any_td_missing) fd.n_max_treedepth = -1;
  }
}

struct StatExtreme {
  double value = 0;
  int64_t col = -1;
  bool empty = true;

  void update(bool valid, double v, int64_t c, bool want_max) {
    if (valid && (empty || (want_max ? v > value : v < value))) {
      value = v;
      col = c;
      empty = false;
    }
  }
  template <typename NameLookup>
  void apply(double& dst_val, std::string& dst_name,
             NameLookup&& name_at) const {
    if (empty) {
      dst_val = kNaN;
    } else {
      dst_val = value;
      dst_name = name_at(col);
    }
  }
};

struct PartialDiag {
  StatExtreme max_rhat, min_ess_bulk, min_ess_tail;

  void consider(int64_t col, double rhat, double ess_bulk, double ess_tail) {
    max_rhat.update(!std::isnan(rhat), rhat, col, true);
    min_ess_bulk.update(!std::isnan(ess_bulk), ess_bulk, col, false);
    min_ess_tail.update(!std::isnan(ess_tail), ess_tail, col, false);
  }
  void merge(const PartialDiag& p) {
    max_rhat.update(!p.max_rhat.empty, p.max_rhat.value, p.max_rhat.col, true);
    min_ess_bulk.update(!p.min_ess_bulk.empty, p.min_ess_bulk.value,
                        p.min_ess_bulk.col, false);
    min_ess_tail.update(!p.min_ess_tail.empty, p.min_ess_tail.value,
                        p.min_ess_tail.col, false);
  }
  template <typename NameLookup>
  void apply_to(FitDiagnostics& fd, NameLookup&& name_at) const {
    max_rhat.apply(fd.max_rhat, fd.max_rhat_param, name_at);
    min_ess_bulk.apply(fd.min_ess_bulk, fd.min_ess_bulk_param, name_at);
    min_ess_tail.apply(fd.min_ess_tail, fd.min_ess_tail_param, name_at);
  }
};

// Copies rows [row_off, row_off + n_rows) for tile columns [tb, tb + tile_len)
// from chain c into destination column dst_col of each matrix in tile.
void copy_chain_slice(const DrawSet& d, int64_t c, int64_t row_off,
                      int64_t n_rows, int64_t tb, int64_t tile_len,
                      Eigen::Index dst_col,
                      std::vector<Eigen::MatrixXd>& tile) {
  for (int64_t i = 0; i < n_rows; ++i) {
    const double* row = d.at(c, row_off + i) + tb;
    for (int64_t b = 0; b < tile_len; ++b)
      tile[(size_t)b]((Eigen::Index)i, dst_col) = row[b];
  }
}

std::vector<Eigen::MatrixXd> make_tile_mats(int64_t tile_cols,
                                            Eigen::Index rows,
                                            Eigen::Index cols) {
  std::vector<Eigen::MatrixXd> mats((size_t)tile_cols);
  for (auto& m : mats) m.resize(rows, cols);
  return mats;
}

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
    fd.max_rhat = fd.min_ess_bulk = fd.min_ess_tail = kNaN;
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
        auto tile_split = make_tile_mats(tile_cols, split_rows, split_cols);
        std::vector<uint8_t> middle_nan((size_t)tile_cols, 0);
        PartialDiag& local = partials[(size_t)t];

        for (int64_t tb = col_begin; tb < col_end; tb += tile_cols) {
          const int64_t tile_len = std::min(tile_cols, col_end - tb);
          if (has_middle_draw)
            std::fill(middle_nan.begin(), middle_nan.begin() + tile_len, 0);
          for (int64_t c = 0; c < d.n_chains; ++c) {
            copy_chain_slice(d, c, 0, half, tb, tile_len, (Eigen::Index)(2 * c),
                             tile_split);
            if (has_middle_draw) {
              const double* mid = d.at(c, half) + tb;
              for (int64_t b = 0; b < tile_len; ++b)
                if (std::isnan(mid[b])) middle_nan[(size_t)b] = 1;
            }
            copy_chain_slice(d, c, tail_start, half, tb, tile_len,
                             (Eigen::Index)(2 * c + 1), tile_split);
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
  for (int64_t t = 0; t < n_threads; ++t) merged.merge(partials[(size_t)t]);
  merged.apply_to(fd, name_at);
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
        auto tile_m = make_tile_mats(tile_cols, (Eigen::Index)d.n_draws,
                                     (Eigen::Index)d.n_chains);
        for (int64_t tb = col_begin; tb < col_end; tb += tile_cols) {
          const int64_t tile_len = std::min(tile_cols, col_end - tb);
          for (int64_t c = 0; c < d.n_chains; ++c)
            copy_chain_slice(d, c, 0, d.n_draws, tb, tile_len, (Eigen::Index)c,
                             tile_m);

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
            s.mcse_mean =
                m_ok ? std::sqrt(sample_var / ess_with_workspace(m, ws)) : kNaN;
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
  PartialDiag worst;
  for (size_t i = 0; i < summary.size(); ++i)
    worst.consider((int64_t)i, summary[i].rhat, summary[i].ess_bulk,
                   summary[i].ess_tail);
  worst.apply_to(fd,
                 [&summary](int64_t col) { return summary[(size_t)col].name; });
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

std::string render_summary_table(
    const std::vector<std::string>& headers,
    const std::vector<std::vector<std::string>>& rows, bool auto_width) {
  size_t name_width = 8, width = 11;
  for (const auto& row : rows) {
    name_width = std::max(name_width, row[0].size());
    if (auto_width)
      for (size_t i = 1; i < row.size(); ++i)
        width = std::max(width, row[i].size() + 2);
  }
  const auto pad = [](const std::string& v, size_t n, bool left) {
    if (v.size() >= n) return v;
    const std::string sp(n - v.size(), ' ');
    return left ? v + sp : sp + v;
  };
  auto emit_row = [&](const std::string& label, const auto& cols,
                      size_t start) {
    std::string line = pad(label, name_width, true);
    for (size_t i = start; i < cols.size(); ++i)
      line += pad(cols[i], width, false);
    return line + "\n";
  };
  std::string out = emit_row("name", headers, 0);
  for (const auto& row : rows) out += emit_row(row[0], row, 1);
  return out;
}

std::string format_summary(const std::vector<ParamSummary>& s) {
  return format_summary_with(s, {});
}

std::string format_summary_with(const std::vector<ParamSummary>& s,
                                const SummaryFormat& format) {
  const bool auto_width = format.sig_figs > 0 || !format.percentiles.empty();
  auto number = [&format](double v, int fixed_prec) {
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
  rows.reserve(s.size());
  for (const auto& r : s) {
    std::vector<std::string> row = {r.name, number(r.mean, 4),
                                    number(r.mcse_mean, 4), number(r.sd, 4)};
    if (format.percentiles.empty())
      for (double q : {r.q5, r.q50, r.q95}) row.push_back(number(q, 4));
    else
      for (size_t i = 0; i < format.percentiles.size(); ++i)
        row.push_back(
            number(i < r.quantiles.size() ? r.quantiles[i] : kNaN, 4));
    row.insert(row.end(),
               {fmt(r.ess_bulk, 0), fmt(r.ess_tail, 0), number(r.rhat, 3)});
    rows.push_back(std::move(row));
  }
  return render_summary_table(headers, rows, auto_width);
}

std::string format_diagnostics(const FitDiagnostics& d) {
  return diagnostic_report(d).text;
}

DiagnosticReport diagnostic_report(const FitDiagnostics& d) {
  std::string out;
  int problems = 0, unavailable = 0;
  char buf[512];
  auto line = [&](const std::string& s) { out += s + "\n"; };
  auto fixed = [](double v, int prec) {
    char nb[64];
    std::snprintf(nb, sizeof nb, "%.*f", prec, v);
    return std::string(nb);
  };
  auto check_metric = [&](double val, bool is_bad, const char* unavail_msg,
                          const std::string& bad_msg,
                          const std::string& ok_msg) {
    if (std::isnan(val)) {
      ++unavailable;
      line(unavail_msg);
    } else if (is_bad) {
      ++problems;
      line(bad_msg);
    } else {
      line(ok_msg);
    }
  };

  auto linef = [&](const char* f, auto... args) {
    std::snprintf(buf, sizeof buf, f, args...);
    line(buf);
  };
  const int64_t n_total = d.n_chains * d.n_draws;
  if (!d.divergent_by_chain.empty()) {
    if (d.n_divergent < 0) {
      ++unavailable;
      line("Divergent transition counts are unavailable.");
    } else if (d.n_divergent > 0) {
      ++problems;
      linef(
          "%lld of %lld transitions (%.1f%%) diverged. The posterior is "
          "biased: raise adapt_delta above the current target or "
          "reparameterize.",
          (long long)d.n_divergent, (long long)n_total,
          100.0 * (double)d.n_divergent / (double)n_total);
    } else {
      line("No divergent transitions.");
    }
    if (d.n_max_treedepth < 0) {
      ++unavailable;
      line("Treedepth saturation counts are unavailable.");
    } else if (d.n_max_treedepth > 0) {
      ++problems;
      linef(
          "%lld of %lld transitions saturated the maximum treedepth of %d. "
          "This costs efficiency, not validity: raise max_depth.",
          (long long)d.n_max_treedepth, (long long)n_total, d.max_depth);
    } else {
      linef("No transitions saturated the maximum treedepth of %d.",
            d.max_depth);
    }

    int bad_e = 0, missing_e = 0;
    double worst_e = 0;
    for (double e : d.ebfmi_by_chain) {
      if (!std::isfinite(e)) {
        ++missing_e;
      } else if (e < kEbfmiThreshold) {
        if (bad_e++ == 0 || e < worst_e) worst_e = e;
      }
    }
    if (bad_e > 0) {
      ++problems;
      linef(
          "E-BFMI is below %.1f in %d of %lld chains (lowest %.2f). The "
          "momentum resampling is not moving the chain across the energy "
          "distribution, so the tails are explored badly; reparameterize.",
          kEbfmiThreshold, bad_e, (long long)d.n_chains, worst_e);
    } else if (missing_e == 0) {
      linef("E-BFMI is above %.1f in every chain.", kEbfmiThreshold);
    }
    if (missing_e > 0) {
      ++unavailable;
      line("E-BFMI is unavailable in " + std::to_string(missing_e) +
           (missing_e == 1 ? " chain" : " chains") +
           " (too few draws or non-varying energy).");
    }
  }

  const std::string rhat_thr = fixed(kRhatThreshold, 2);
  const std::string rhat_val = fixed(d.max_rhat, 3);
  check_metric(
      d.max_rhat, d.max_rhat > kRhatThreshold,
      "R-hat is unavailable (too few draws or non-varying parameters).",
      "R-hat reaches " + rhat_val + " (" + d.max_rhat_param + "), above " +
          rhat_thr +
          ". The chains have not mixed; run longer warmup or reparameterize.",
      "R-hat is below " + rhat_thr + " for every parameter (worst " + rhat_val +
          ", " + d.max_rhat_param + ").");

  // ESS is judged per chain, which is how the Vehtari et al. threshold is
  // stated: 100 per chain, not 100 overall.
  const double ess_floor = kEssPerChainThreshold * (double)d.n_chains;
  const std::string ess_thr = fixed(kEssPerChainThreshold, 0);
  const std::string ess_flr = fixed(ess_floor, 0);
  const std::string bulk_val = fixed(d.min_ess_bulk, 0);
  check_metric(
      d.min_ess_bulk, d.min_ess_bulk < ess_floor,
      "Bulk ESS is unavailable (too few draws or non-varying parameters).",
      "Bulk ESS falls to " + bulk_val + " (" + d.min_ess_bulk_param +
          "), below " + ess_flr + " (" + ess_thr +
          " per chain). The central estimates are noisy; draw more samples.",
      "Bulk ESS is at least " + ess_thr +
          " per chain for every parameter (worst " + bulk_val + ", " +
          d.min_ess_bulk_param + ").");
  const std::string tail_val = fixed(d.min_ess_tail, 0);
  check_metric(
      d.min_ess_tail, d.min_ess_tail < ess_floor,
      "Tail ESS is unavailable (too few draws or non-varying parameters).",
      "Tail ESS falls to " + tail_val + " (" + d.min_ess_tail_param +
          "), below " + ess_flr +
          ". The 5% and 95% quantiles are unreliable even where the mean is "
          "not; draw more samples.",
      "Tail ESS is at least " + ess_thr +
          " per chain for every parameter (worst " + tail_val + ", " +
          d.min_ess_tail_param + ").");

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
  int64_t n_divergent = 0, n_max_treedepth = 0, n_low = 0, n_undefined = 0;
  for (const auto& c : chains) {
    n_divergent += c.n_divergent;
    n_max_treedepth += c.n_max_treedepth;
    if (std::isnan(c.ebfmi))
      n_undefined += (transitions_per_chain >= 3);
    else if (c.ebfmi < kEbfmiThreshold)
      ++n_low;
  }
  std::string out;
  char buf[256];
  auto percent = [&](int64_t k) {
    return total > 0 ? 100.0 * (double)k / (double)total : 0.0;
  };
  auto warnf = [&](const char* f, auto... args) {
    std::snprintf(buf, sizeof buf, f, args...);
    if (!out.empty()) out += "\n";
    out += buf;
    out += kSeeWarnings;
  };
  if (n_divergent > 0)
    warnf(
        "Warning: %lld of %lld (%.1f%%) transitions ended with a divergence.\n",
        (long long)n_divergent, (long long)total, percent(n_divergent));
  if (n_max_treedepth > 0)
    warnf(
        "Warning: %lld of %lld (%.1f%%) transitions hit the maximum "
        "treedepth limit of %d.\n",
        (long long)n_max_treedepth, (long long)total, percent(n_max_treedepth),
        max_depth);
  if (n_undefined > 0)
    warnf("Warning: %lld of %lld chains have a NaN E-BFMI.\n",
          (long long)n_undefined, (long long)n_chains);
  if (n_low > 0)
    warnf("Warning: %lld of %lld chains had an E-BFMI less than %.1f.\n",
          (long long)n_low, (long long)n_chains, kEbfmiThreshold);
  return out;
}

}  // namespace stanli
