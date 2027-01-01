#ifndef STANLI_PATHFINDER_SINGLE_HPP
#define STANLI_PATHFINDER_SINGLE_HPP

// Pure-double single-path Pathfinder, matching Stan's
// stan/services/pathfinder/single.hpp without pulling in stan/math/rev or
// stan/optimization/bfgs.hpp.

#include <stanli/dense_blas.hpp>
#include <stanli/eigen_instances.hpp>

#include "initialize.hpp"
#include "pure_bfgs.hpp"

#include <stan/callbacks/logger.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/optimization/lbfgs_update.hpp>
#include <stan/services/error_codes.hpp>
#include <stan/services/util/create_rng.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>
#include <boost/circular_buffer.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace detail {

struct PathfinderHooks {
  std::function<double(const Eigen::VectorXd& q)> log_prob_elbo;
  std::function<double(const Eigen::VectorXd& q)> log_prob_value;
  std::function<void(const Eigen::VectorXd& q, double& lp,
                     Eigen::VectorXd& grad)>
      value_and_grad;
  std::function<void(stan::rng_t& rng, const Eigen::VectorXd& q, double* out)>
      write_row;
  size_t n_columns = 0;
  std::function<void()> check_interrupt;
  std::function<void(int iter, const Eigen::VectorXd& q)> on_iter;
  std::function<void(int record)> on_record;
  std::function<void(int best_iter, double best_elbo)> on_selection;
  std::function<void(double lp_approx, double lp, double path,
                     const double* row)>
      on_draw;
};

enum class ParetoFitStatus {
  Ok,              // Fitted k and sigma cleanly.
  TooFewSamples,   // n == 0, tail_len < 5, or tail_len >= n.
  NonFiniteInput,  // NaN in input or non-finite max_lr.
  NonFiniteTail,   // Non-finite cutoff or excess.
  ConstantTail,    // tail_max - tail_min <= 10 * DBL_MIN.
  DegenerateTail,  // Non-positive first quartile / sum, or degenerate fit.
};

struct ParetoFit {
  ParetoFitStatus status = ParetoFitStatus::TooFewSamples;
  double k = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double max_lr = std::numeric_limits<double>::quiet_NaN();
  double exp_cutoff = std::numeric_limits<double>::quiet_NaN();
  double eps_diff = std::numeric_limits<double>::quiet_NaN();
  bool cutoff_finite = true;
  std::vector<size_t> tail_idx;  // top (tail_len + 1) indices, ascending llr
};

inline bool validate_pareto_log_ratios(const std::vector<double>& log_ratios,
                                       ParetoFit& fit, size_t& tail_len_out) {
  tail_len_out = 0;
  const size_t n = log_ratios.size();
  if (n == 0) return false;
  double max_lr = -std::numeric_limits<double>::infinity();
  for (double v : log_ratios) {
    if (std::isnan(v)) {
      fit.status = ParetoFitStatus::NonFiniteInput;
      return false;
    }
    if (v > max_lr) max_lr = v;
  }
  if (!std::isfinite(max_lr)) {
    fit.status = ParetoFitStatus::NonFiniteInput;
    return false;
  }
  fit.max_lr = max_lr;
  const double S = static_cast<double>(n);
  size_t tail_len = static_cast<size_t>(std::min(0.2 * S, 3.0 * std::sqrt(S)));
  if (tail_len >= n) tail_len = 0;
  tail_len_out = tail_len;
  return true;
}

inline void fit_pareto_tail_values(ParetoFit& fit, double cutoff,
                                   const double* tail, size_t tail_len) {
  const double tail_min = tail[0];
  const double tail_max = tail[tail_len - 1];
  fit.eps_diff = tail_max - tail_min;
  fit.cutoff_finite = std::isfinite(cutoff);
  if (fit.eps_diff <= std::numeric_limits<double>::min() * 10.0) {
    fit.status = ParetoFitStatus::ConstantTail;
    return;
  }
  if (!fit.cutoff_finite) {
    fit.status = ParetoFitStatus::NonFiniteTail;
    return;
  }

  // Match stan::services::pathfinder::psis_weights / psis_smooth_tail:
  // fit generalized Pareto to weight excesses exp(l_i - m) - exp(cutoff - m).
  const double exp_cutoff = std::exp(cutoff);
  fit.exp_cutoff = exp_cutoff;
  std::vector<double> x(tail_len);
  double sum_x = 0.0;
  for (size_t i = 0; i < tail_len; ++i) {
    x[i] = std::exp(tail[i]) - exp_cutoff;
    if (!std::isfinite(x[i])) {
      fit.status = ParetoFitStatus::NonFiniteTail;
      return;
    }
    sum_x += x[i];
  }

  const double N = static_cast<double>(tail_len);
  const size_t q1_idx = static_cast<size_t>(std::floor(N / 4.0 + 0.5)) - 1;
  const double x_1st_qt = x[q1_idx];
  if (!(sum_x > 0.0) || !(x.back() > 0.0) || !(x_1st_qt > 0.0)) {
    fit.status = ParetoFitStatus::DegenerateTail;
    return;
  }

  const double mean_x = sum_x / N;
  const double flat_profile = N * (-std::log(mean_x) - 1.0);
  const size_t grid = 30 + static_cast<size_t>(std::floor(std::sqrt(N)));
  std::vector<double> theta(grid), l_theta(grid);
  for (size_t j = 0; j < grid; ++j) {
    const double tj =
        1.0 / x.back() + (1.0 - std::sqrt(static_cast<double>(grid) /
                                          (static_cast<double>(j) + 0.5))) /
                             (3.0 * x_1st_qt);
    theta[j] = tj;
    if (tj * x.back() >= 1.0) {
      l_theta[j] = -std::numeric_limits<double>::infinity();
      continue;
    }
    if (std::fabs(tj) * x.back() < 1e-12) {
      l_theta[j] = flat_profile;
      continue;
    }
    double sum_log = 0.0;
    for (double v : x) sum_log += std::log1p(-tj * v);
    const double kj = sum_log / N;
    l_theta[j] =
        !(kj != 0.0) ? flat_profile : N * (std::log(-tj / kj) - kj - 1.0);
  }
  const double top = *std::max_element(l_theta.begin(), l_theta.end());
  if (!std::isfinite(top)) {
    fit.status = ParetoFitStatus::DegenerateTail;
    return;
  }
  double norm = 0.0, theta_hat = 0.0;
  for (size_t j = 0; j < grid; ++j) norm += std::exp(l_theta[j] - top);
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    fit.status = ParetoFitStatus::DegenerateTail;
    return;
  }
  for (size_t j = 0; j < grid; ++j)
    theta_hat += theta[j] * std::exp(l_theta[j] - top) / norm;
  if (!std::isfinite(theta_hat) || theta_hat * x.back() >= 1.0 ||
      theta_hat == 0.0) {
    fit.status = ParetoFitStatus::DegenerateTail;
    return;
  }
  double sum_log = 0.0;
  for (double v : x) sum_log += std::log1p(-theta_hat * v);
  const double k_raw = sum_log / N;
  const double sigma = -k_raw / theta_hat;
  if (!std::isfinite(sigma)) {
    fit.status = ParetoFitStatus::DegenerateTail;
    return;
  }
  const double prior_weight = 10.0;
  fit.k =
      k_raw * N / (N + prior_weight) + prior_weight * 0.5 / (N + prior_weight);
  fit.sigma = sigma;
  fit.status = ParetoFitStatus::Ok;
}

// Shared Zhang-Stephens empirical-Bayes generalized Pareto tail fit for PSIS.
// Uses x_1st_qt > 0.0 (rather than x_1st_qt > x[0]) so small tails where
// q1_idx = floor(N/4 + 0.5) - 1 (0, 1, 1, 1, 1, 2 for N = 5..10) can still fit
// when positive, while rejecting constant or zero-quartile tails consistently.
// When llr_out is non-null, it is populated with log_ratios[i] - max_lr
// whenever the input passes NaN/finite validation; llr_out == &log_ratios is
// safe (shifting happens only after scanning completes).
inline ParetoFit fit_pareto_tail(const std::vector<double>& log_ratios,
                                 std::vector<double>* llr_out = nullptr) {
  ParetoFit fit;
  size_t tail_len = 0;
  if (!validate_pareto_log_ratios(log_ratios, fit, tail_len)) {
    if (llr_out) llr_out->clear();
    return fit;
  }
  const size_t n = log_ratios.size();
  const double max_lr = fit.max_lr;
  if (llr_out) {
    if (llr_out != &log_ratios) llr_out->resize(n);
    for (size_t i = 0; i < n; ++i) (*llr_out)[i] = log_ratios[i] - max_lr;
  }
  if (tail_len < 5) return fit;

  const auto llr_at = [&](size_t i) {
    return llr_out ? (*llr_out)[i] : (log_ratios[i] - max_lr);
  };
  const size_t top_size = tail_len + 1;
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + static_cast<ptrdiff_t>(top_size),
                    idx.end(), [&](size_t a, size_t b) {
                      const double la = llr_at(a);
                      const double lb = llr_at(b);
                      return la > lb || (la == lb && a < b);
                    });
  // Sort the top (tail_len + 1) indices ascending by llr to match psis.hpp.
  idx.resize(top_size);
  std::reverse(idx.begin(), idx.end());

  const double cutoff = llr_at(idx[0]);
  std::vector<double> tail(tail_len);
  for (size_t i = 0; i < tail_len; ++i) tail[i] = llr_at(idx[i + 1]);
  fit.tail_idx = std::move(idx);
  fit_pareto_tail_values(fit, cutoff, tail.data(), tail_len);
  return fit;
}

// Diagnostic-only entry point that sorts the owned log_ratios vector in place,
// avoiding the index buffer allocation when callers do not smooth weights.
inline ParetoFit fit_pareto_tail_inplace(std::vector<double>&& log_ratios) {
  ParetoFit fit;
  size_t tail_len = 0;
  if (!validate_pareto_log_ratios(log_ratios, fit, tail_len)) return fit;
  if (tail_len < 5) return fit;

  const size_t n = log_ratios.size();
  const size_t start = n - tail_len;
  const auto cut_it = log_ratios.begin() + static_cast<ptrdiff_t>(start - 1);
  std::nth_element(log_ratios.begin(), cut_it, log_ratios.end());
  std::sort(cut_it + 1, log_ratios.end());

  const double max_lr = fit.max_lr;
  const double cutoff = *cut_it - max_lr;
  for (size_t i = start; i < n; ++i) log_ratios[i] -= max_lr;
  fit_pareto_tail_values(fit, cutoff, log_ratios.data() + start, tail_len);
  return fit;
}

bool compute_psis_weights(const std::vector<double>& log_ratios,
                          stan::callbacks::logger& logger,
                          std::vector<double>& weights_out, double& khat_out);

namespace pathfinder_impl {

inline bool check_curve(const Eigen::VectorXd& Yk, const Eigen::VectorXd& Sk) {
  const double Dk = Yk.dot(Sk);
  const double thetak = std::abs(Yk.array().square().sum() / Dk);
  return Dk > 0 && thetak <= 1e12;
}

struct TaylorApprox {
  Eigen::VectorXd x_center;
  double logdetcholHk = 0.0;
  Eigen::MatrixXd L_approx;
  Eigen::MatrixXd Qk;
  Eigen::VectorXd alpha;
  bool use_full = false;
};

struct ElboEst {
  double elbo = -std::numeric_limits<double>::infinity();
  size_t fn_calls = 0;
  Eigen::MatrixXd repeat_draws;
  Eigen::Array<double, Eigen::Dynamic, 2> lp_mat;
  Eigen::Array<double, Eigen::Dynamic, 1> lp_ratio;
};

inline Eigen::MatrixXd approximate_samples(Eigen::MatrixXd&& u,
                                           const TaylorApprox& t) {
  const Eigen::Index cols = u.cols();
  if (t.use_full) {
    Eigen::MatrixXd out(t.L_approx.cols(), cols);
    stanli::eigen_dgemm_into(out.data(), out.rows(), cols, t.L_approx.rows(),
                             t.L_approx.data(), t.L_approx.rows(), true,
                             u.data(), u.rows(), false, 1.0, 0.0);
    out.colwise() += t.x_center;
    return out;
  }
  const Eigen::Index r = t.L_approx.rows();
  const Eigen::Index p = t.Qk.rows();
  Eigen::MatrixXd qtu(t.Qk.cols(), cols);
  stanli::eigen_dgemm_into(qtu.data(), qtu.rows(), cols, p, t.Qk.data(), p,
                           true, u.data(), p, false, 1.0, 0.0);
  Eigen::MatrixXd lm_i = t.L_approx;
  for (Eigen::Index i = 0; i < r && i < lm_i.cols(); ++i) lm_i(i, i) -= 1.0;
  Eigen::MatrixXd mid(r, cols);
  stanli::eigen_dgemm_into(mid.data(), r, cols, lm_i.cols(), lm_i.data(), r,
                           false, qtu.data(), qtu.rows(), false, 1.0, 0.0);
  Eigen::MatrixXd out = u;
  stanli::eigen_dgemm_into(out.data(), p, cols, r, t.Qk.data(), p, false,
                           mid.data(), r, false, 1.0, 1.0);
  const Eigen::VectorXd sqrt_alpha = t.alpha.array().sqrt().matrix();
  for (Eigen::Index c = 0; c < cols; ++c) {
    double* col = out.data() + c * p;
    for (Eigen::Index i = 0; i < p; ++i)
      col[i] = sqrt_alpha[i] * col[i] + t.x_center[i];
  }
  return out;
}

inline ElboEst est_approx_draws(const PathfinderHooks& hooks, stan::rng_t& rng,
                                const TaylorApprox& t, size_t num_samples,
                                bool calculate_lp, bool return_elbo) {
  boost::variate_generator<stan::rng_t&, boost::normal_distribution<>>
      rand_unit_gaus(rng, boost::normal_distribution<>());
  const auto num_params = t.x_center.size();
  size_t lp_fun_calls = 0;
  Eigen::MatrixXd unit_samps = Eigen::MatrixXd::NullaryExpr(
      num_params, (Eigen::Index)num_samples,
      [&rand_unit_gaus]() { return rand_unit_gaus(); });
  Eigen::Array<double, Eigen::Dynamic, 2> lp_mat((Eigen::Index)num_samples, 2);
  lp_mat.col(0) =
      (-t.logdetcholHk) +
      -0.5 * (unit_samps.array().square().colwise().sum() +
              static_cast<double>(num_params) * stan::math::LOG_TWO_PI);
  Eigen::MatrixXd approx_samples =
      approximate_samples(std::move(unit_samps), t);
  Eigen::VectorXd col;
  Eigen::Array<double, Eigen::Dynamic, 1> lp_ratio;
  if (calculate_lp) {
    for (Eigen::Index i = 0; i < (Eigen::Index)num_samples; ++i) {
      try {
        col = approx_samples.col(i);
        ++lp_fun_calls;
        lp_mat.coeffRef(i, 1) = hooks.log_prob_elbo(col);
      } catch (const std::domain_error&) {
        lp_mat.coeffRef(i, 1) = -std::numeric_limits<double>::infinity();
      }
    }
    lp_ratio = lp_mat.col(1) - lp_mat.col(0);
  } else {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    lp_ratio =
        Eigen::Array<double, Eigen::Dynamic, 1>::Constant(lp_mat.rows(), qnan);
    lp_mat.col(1) = Eigen::MatrixXd::Constant(lp_mat.rows(), 1, qnan);
  }
  const double elbo =
      return_elbo ? lp_ratio.mean() : -std::numeric_limits<double>::infinity();
  return ElboEst{elbo, lp_fun_calls, std::move(approx_samples),
                 std::move(lp_mat), std::move(lp_ratio)};
}

inline Eigen::MatrixXd scale_cols_mat(const Eigen::MatrixXd& m,
                                      const Eigen::VectorXd& d) {
  Eigen::MatrixXd out(m.rows(), m.cols());
  for (Eigen::Index c = 0; c < m.cols(); ++c) {
    const double dc = d[c];
    const double* src = m.data() + c * m.rows();
    double* dst = out.data() + c * m.rows();
    for (Eigen::Index r = 0; r < m.rows(); ++r) dst[r] = src[r] * dc;
  }
  return out;
}

inline void gemv_into(double* out, const Eigen::MatrixXd& a, bool trans_a,
                      const Eigen::VectorXd& x, double beta = 0.0) {
  stanli::eigen_dgemm_into(out, trans_a ? a.cols() : a.rows(), 1,
                           trans_a ? a.rows() : a.cols(), a.data(), a.rows(),
                           trans_a, x.data(), x.size(), false, 1.0, beta);
}

inline Eigen::MatrixXd self_tcrossprod(const Eigen::MatrixXd& a) {
  const Eigen::Index m = a.rows(), k = a.cols();
  Eigen::MatrixXd out(m, m);
  stanli::eigen_dgemm_into(out.data(), m, m, k, a.data(), m, false, a.data(), m,
                           true, 1.0, 0.0);
  return out;
}

inline TaylorApprox taylor_approximation_dense(
    const Eigen::MatrixXd& Ykt_mat, const Eigen::VectorXd& alpha,
    const Eigen::VectorXd& Dk, const Eigen::MatrixXd& ninvRST,
    const Eigen::VectorXd& point_est, const Eigen::VectorXd& grad_est) {
  const Eigen::Index h = Ykt_mat.cols();
  const Eigen::Index p = Ykt_mat.rows();
  const Eigen::VectorXd sqrt_alpha = alpha.array().sqrt().matrix();
  const Eigen::MatrixXd y_mul_sqrt_alpha =
      scale_cols_mat(Ykt_mat.transpose(), sqrt_alpha);
  Eigen::MatrixXd y_tcrossprod_alpha = self_tcrossprod(y_mul_sqrt_alpha);
  y_tcrossprod_alpha += Dk.asDiagonal();

  const Eigen::MatrixXd y_mul_alpha =
      scale_cols_mat(Ykt_mat.transpose(), alpha);
  Eigen::MatrixXd tmp = y_mul_alpha;
  stanli::eigen_dgemm_into(tmp.data(), h, p, h, y_tcrossprod_alpha.data(), h,
                           false, ninvRST.data(), h, false, 1.0, 1.0);
  Eigen::MatrixXd Hk(p, p);
  stanli::eigen_dgemm_into(Hk.data(), p, p, h, y_mul_alpha.data(), h, true,
                           ninvRST.data(), h, false, 1.0, 0.0);
  stanli::eigen_dgemm_into(Hk.data(), p, p, h, ninvRST.data(), h, true,
                           tmp.data(), h, false, 1.0, 1.0);
  Hk += alpha.asDiagonal();
  Eigen::MatrixXd L_hk = Hk.llt().matrixL().transpose();
  double logdetcholHk = L_hk.diagonal().array().abs().log().sum();
  Eigen::VectorXd hg(p);
  gemv_into(hg.data(), Hk, false, grad_est);
  Eigen::VectorXd x_center = point_est - hg;
  return {std::move(x_center),   logdetcholHk, std::move(L_hk),
          Eigen::MatrixXd(0, 0), alpha,        true};
}

inline TaylorApprox taylor_approximation_sparse(
    const Eigen::MatrixXd& Ykt_mat, const Eigen::VectorXd& alpha,
    const Eigen::VectorXd& Dk, const Eigen::MatrixXd& ninvRST,
    const Eigen::VectorXd& point_est, const Eigen::VectorXd& grad_est) {
  const Eigen::Index history_size = Ykt_mat.cols();
  const Eigen::Index h2 = history_size * 2;
  const Eigen::Index num_params = alpha.size();
  const Eigen::VectorXd sqrt_alpha = alpha.array().sqrt().matrix();
  const Eigen::VectorXd inv_sqrt_alpha =
      alpha.array().inverse().sqrt().matrix();
  const Eigen::MatrixXd y_mul_sqrt_alpha =
      scale_cols_mat(Ykt_mat.transpose(), sqrt_alpha);
  Eigen::MatrixXd Wkbart(h2, num_params);
  Wkbart.topRows(history_size) = y_mul_sqrt_alpha;
  Wkbart.bottomRows(history_size) = scale_cols_mat(ninvRST, inv_sqrt_alpha);
  Eigen::MatrixXd Mkbar(h2, h2);
  Mkbar.topLeftCorner(history_size, history_size).setZero();
  Mkbar.topRightCorner(history_size, history_size) =
      Eigen::MatrixXd::Identity(history_size, history_size);
  Mkbar.bottomLeftCorner(history_size, history_size) =
      Eigen::MatrixXd::Identity(history_size, history_size);
  Eigen::MatrixXd y_tcrossprod_alpha = self_tcrossprod(y_mul_sqrt_alpha);
  y_tcrossprod_alpha += Dk.asDiagonal();
  Mkbar.bottomRightCorner(history_size, history_size) = y_tcrossprod_alpha;
  Wkbart.transposeInPlace();
  const auto min_size = std::min(num_params, h2);
  Eigen::HouseholderQR<Eigen::Ref<Eigen::MatrixXd>> qr(Wkbart);
  Eigen::MatrixXd Rkbar = qr.matrixQR().topLeftCorner(min_size, h2);
  Rkbar.triangularView<Eigen::StrictlyLower>().setZero();
  Eigen::MatrixXd Qk =
      qr.householderQ() * Eigen::MatrixXd::Identity(num_params, min_size);
  Eigen::MatrixXd rm(min_size, h2);
  stanli::eigen_dgemm_into(rm.data(), min_size, h2, h2, Rkbar.data(), min_size,
                           false, Mkbar.data(), h2, false, 1.0, 0.0);
  Eigen::MatrixXd cov_core = Eigen::MatrixXd::Identity(min_size, min_size);
  stanli::eigen_dgemm_into(cov_core.data(), min_size, min_size, h2, rm.data(),
                           min_size, false, Rkbar.data(), min_size, true, 1.0,
                           1.0);
  Eigen::MatrixXd L_approx = cov_core.llt().matrixL().transpose();
  double logdetcholHk = L_approx.diagonal().array().abs().log().sum() +
                        0.5 * alpha.array().log().sum();
  Eigen::VectorXd ninvRSTg(history_size);
  gemv_into(ninvRSTg.data(), ninvRST, false, grad_est);
  Eigen::VectorXd alpha_mul_grad = (alpha.array() * grad_est.array()).matrix();
  Eigen::VectorXd yg(num_params);
  gemv_into(yg.data(), Ykt_mat, false, ninvRSTg);
  Eigen::VectorXd inner(history_size);
  gemv_into(inner.data(), Ykt_mat, true, alpha_mul_grad);
  gemv_into(inner.data(), y_tcrossprod_alpha, false, ninvRSTg, 1.0);
  Eigen::VectorXd nt_inner(num_params);
  gemv_into(nt_inner.data(), ninvRST, true, inner);
  Eigen::VectorXd x_center =
      point_est -
      (alpha_mul_grad + (alpha.array() * yg.array()).matrix() + nt_inner);
  return {std::move(x_center), logdetcholHk, std::move(L_approx),
          std::move(Qk),       alpha,        false};
}

inline TaylorApprox taylor_approximation(const Eigen::MatrixXd& Ykt_mat,
                                         const Eigen::VectorXd& alpha,
                                         const Eigen::VectorXd& Dk,
                                         const Eigen::MatrixXd& ninvRST,
                                         const Eigen::VectorXd& point_est,
                                         const Eigen::VectorXd& grad_est) {
  if (2 * Ykt_mat.cols() >= Ykt_mat.rows())
    return taylor_approximation_dense(Ykt_mat, alpha, Dk, ninvRST, point_est,
                                      grad_est);
  return taylor_approximation_sparse(Ykt_mat, alpha, Dk, ninvRST, point_est,
                                     grad_est);
}

inline std::pair<ElboEst, TaylorApprox> eval_approx(
    stan::rng_t& rng, const PathfinderHooks& hooks,
    const Eigen::VectorXd& alpha, const Eigen::VectorXd& current_params,
    const Eigen::VectorXd& current_grads, const Eigen::MatrixXd& Ykt_mat,
    Eigen::Ref<Eigen::MatrixXd> Skt_mat, size_t num_elbo_draws,
    const std::string& iter_msg, stan::callbacks::logger& logger) {
  const auto history_size = Ykt_mat.cols();
  const auto num_params = Ykt_mat.rows();
  Eigen::MatrixXd sty(history_size, history_size);
  stanli::eigen_dgemm_into(sty.data(), history_size, history_size, num_params,
                           Skt_mat.data(), Skt_mat.outerStride(), true,
                           Ykt_mat.data(), num_params, false, 1.0, 0.0);
  Eigen::MatrixXd Rk = Eigen::MatrixXd::Zero(history_size, history_size);
  Rk.triangularView<Eigen::Upper>() = sty;
  Eigen::VectorXd Dk = Rk.diagonal();
  stanli::dense_blas::portable::trsm(
      /*left=*/false, /*lower=*/false, /*trans=*/true, /*unit=*/false,
      Skt_mat.rows(), history_size, 1.0, Rk.data(), history_size,
      Skt_mat.data(), Skt_mat.outerStride());
  Skt_mat = -Skt_mat;
  TaylorApprox approx = taylor_approximation(
      Ykt_mat, alpha, Dk, Skt_mat.transpose(), current_params, current_grads);
  try {
    return {est_approx_draws(hooks, rng, approx, num_elbo_draws, true, true),
            std::move(approx)};
  } catch (const std::domain_error& e) {
    logger.warn(iter_msg + "ELBO estimation failed with error: " + e.what());
    return {ElboEst{}, TaylorApprox{}};
  }
}

}  // namespace pathfinder_impl

inline int run_pathfinder_single(
    Executor& ex, const PathfinderHooks& hooks, const double* init,
    unsigned int random_seed, unsigned int stride_id, double init_radius,
    int max_history_size, double init_alpha, double tol_obj, double tol_rel_obj,
    double tol_grad, double tol_rel_grad, double tol_param, int num_iterations,
    int num_elbo_draws, int num_draws, bool save_iterations,
    stan::callbacks::logger& logger, bool calculate_lp, int refresh = 0,
    pathfinder_impl::ElboEst* fresh_out = nullptr) {
  stan::rng_t rng = stan::services::util::create_rng(random_seed, stride_id);
  const std::string path_num("Path [" + std::to_string(stride_id) + "] :");
  std::vector<double> cont_vector((size_t)ex.n_params());
  try {
    initialize_point(ex, rng, init_radius, init, cont_vector.data(),
                     hooks.check_interrupt);
  } catch (const std::exception& e) {
    logger.error(path_num + e.what());
    return stan::services::error_codes::SOFTWARE;
  }

  const auto num_parameters = (Eigen::Index)cont_vector.size();
  std::stringstream lbfgs_ss;
  pure_opt::LbfgsOptions lbfgs_opts;
  lbfgs_opts.history_size = (size_t)max_history_size;
  lbfgs_opts.init_alpha = init_alpha;
  lbfgs_opts.tol_obj = tol_obj;
  lbfgs_opts.tol_rel_obj = tol_rel_obj;
  lbfgs_opts.tol_grad = tol_grad;
  lbfgs_opts.tol_rel_grad = tol_rel_grad;
  lbfgs_opts.tol_param = tol_param;
  lbfgs_opts.max_iters = (size_t)num_iterations;
  pure_opt::LbfgsObjective lbfgs_obj;
  lbfgs_obj.log_prob_fn = hooks.log_prob_value;
  lbfgs_obj.value_and_grad_fn = hooks.value_and_grad;
  using lbfgs_update_t =
      stan::optimization::LBFGSUpdate<double, Eigen::Dynamic>;
  using lbfgs_adaptor_t =
      pure_opt::ExecutorAdaptor<const pure_opt::LbfgsObjective>;
  pure_opt::BFGSMinimizer<lbfgs_adaptor_t, lbfgs_update_t> lbfgs(
      lbfgs_adaptor_t(lbfgs_obj, &lbfgs_ss));
  pure_opt::configure_lbfgs(lbfgs, lbfgs_opts);
  lbfgs.initialize(cont_vector);
  if (refresh > 0) {
    logger.info(path_num + "Initial log joint density = " +
                std::to_string(-lbfgs.curr_f()));
  }

  int ret = 0;
  boost::circular_buffer<Eigen::VectorXd> param_buff((size_t)max_history_size);
  boost::circular_buffer<Eigen::VectorXd> grad_buff((size_t)max_history_size);
  Eigen::VectorXd prev_params =
      Eigen::Map<Eigen::VectorXd>(cont_vector.data(), num_parameters);
  size_t history_size = 0;
  Eigen::VectorXd prev_grads(num_parameters);
  {
    double lp0 = 0.0;
    hooks.value_and_grad(prev_params, lp0, prev_grads);
  }
  const auto flush_lbfgs = [&]() {
    if (!lbfgs_ss.str().empty()) {
      logger.info(lbfgs_ss);
      lbfgs_ss.str("");
    }
  };
  const auto record_iter = [&](int iter) {
    if (!save_iterations) return;
    if (hooks.on_record) hooks.on_record(iter);
    if (hooks.on_iter) hooks.on_iter(iter, prev_params);
  };
  record_iter(0);

  Eigen::VectorXd alpha = Eigen::VectorXd::Ones(num_parameters);
  Eigen::Index best_iteration = -1;
  pathfinder_impl::ElboEst elbo_best;
  pathfinder_impl::TaylorApprox taylor_best;
  Eigen::MatrixXd Ykt_mat(num_parameters, max_history_size);
  Eigen::MatrixXd Skt_mat(num_parameters, max_history_size);
  const std::string log_header =
      path_num +
      " Iter      log prob        ||dx||      ||grad||     alpha      "
      "alpha0      # evals       ELBO    Best ELBO        Notes \n";

  while (ret == 0) {
    char msg_buf[512];
    int msg_len = 0;
    if (hooks.check_interrupt) hooks.check_interrupt();
    ret = lbfgs.step();
    const double lp = -lbfgs.curr_f();
    const size_t num_evals = lbfgs.func().fevals();
    const bool write_log_cond =
        refresh > 0 &&
        (ret != 0 || !lbfgs.note().empty() || lbfgs.iter_num() == 0 ||
         ((lbfgs.iter_num() + 1) % static_cast<size_t>(refresh) == 0));
    if (write_log_cond) {
      msg_len = std::snprintf(
          msg_buf, sizeof msg_buf, "%5s%15zu%16.3e%15.3e%12.3e%13.3e%11.3e",
          log_header.c_str(), lbfgs.iter_num(), lp, lbfgs.prev_step_size(),
          lbfgs.curr_g().norm(), lbfgs.alpha(), lbfgs.alpha0());
    }
    const auto print_log_remainder = [&](double elbo) {
      if (!write_log_cond) return;
      if (msg_len >= 0 && static_cast<size_t>(msg_len) < sizeof msg_buf) {
        std::snprintf(msg_buf + msg_len, sizeof msg_buf - (size_t)msg_len,
                      "%10zu%11.3e%11.3e%18s", num_evals, elbo, elbo_best.elbo,
                      lbfgs.note().c_str());
      }
      logger.info(msg_buf);
    };
    history_size =
        std::min(history_size + 1, static_cast<size_t>(max_history_size));
    record_iter((int)lbfgs.iter_num());
    if (ret == -1) {
      print_log_remainder(std::numeric_limits<double>::quiet_NaN());
      flush_lbfgs();
      break;
    }
    try {
      param_buff.push_back(lbfgs.curr_x() - prev_params);
      grad_buff.push_back(lbfgs.curr_g() - prev_grads);
      prev_params = lbfgs.curr_x();
      prev_grads = lbfgs.curr_g();
      const auto& Yk = grad_buff.back();
      const auto& Sk = param_buff.back();
      if (pathfinder_impl::check_curve(Yk, Sk)) {
        double y_alpha_y = Yk.dot(alpha.asDiagonal() * Yk);
        double y_s = Yk.dot(Sk);
        double s_inv_alpha_s =
            Sk.dot(alpha.array().inverse().matrix().asDiagonal() * Sk);
        alpha = y_s / (y_alpha_y / alpha.array() + Yk.array().square() -
                       (y_alpha_y / s_inv_alpha_s) *
                           (Sk.array() / alpha.array()).square());
      }
      auto fill_hist = [&](Eigen::MatrixXd& dst, const auto& buff) {
        Eigen::Map<Eigen::MatrixXd> view(dst.data(), num_parameters,
                                         (Eigen::Index)history_size);
        for (Eigen::Index i = 0; i < (Eigen::Index)history_size; ++i)
          view.col(i) = buff[(size_t)i];
        return view;
      };
      auto Ykt_map = fill_hist(Ykt_mat, grad_buff);
      auto Skt_map = fill_hist(Skt_mat, param_buff);

      std::string iter_msg =
          path_num + "Iter: [" + std::to_string(lbfgs.iter_num()) + "] ";
      auto res = pathfinder_impl::eval_approx(
          rng, hooks, alpha, lbfgs.curr_x(), lbfgs.curr_g(), Ykt_map, Skt_map,
          (size_t)num_elbo_draws, iter_msg, logger);
      flush_lbfgs();
      const double res_elbo = res.first.elbo;
      if (!std::isinf(res_elbo) && res_elbo > elbo_best.elbo) {
        elbo_best = std::move(res.first);
        taylor_best = std::move(res.second);
        best_iteration = (Eigen::Index)lbfgs.iter_num();
      }
      print_log_remainder(res_elbo);
    } catch (const std::exception& e) {
      flush_lbfgs();
      logger.error(e.what());
      return stan::services::error_codes::SOFTWARE;
    }
  }
  if (ret <= 0) {
    std::string prefix =
        "Optimization terminated with error: " + lbfgs.get_code_string(ret);
    if (lbfgs.iter_num() < 2) {
      logger.error(prefix +
                   " Optimization failed to start, pathfinder cannot be run.");
      return stan::services::error_codes::SOFTWARE;
    }
    logger.warn(prefix +
                " Stan will still attempt pathfinder but may fail or produce "
                "incorrect results.");
  }
  if (best_iteration == -1) {
    logger.error(path_num +
                 "Failure: None of the LBFGS iterations completed "
                 "successfully");
    return stan::services::error_codes::SOFTWARE;
  }
  if (save_iterations && hooks.on_iter && ret != -1)
    hooks.on_iter((int)lbfgs.iter_num() + 1, prev_params);
  if (hooks.on_selection)
    hooks.on_selection((int)best_iteration, elbo_best.elbo);
  if (refresh > 0) {
    logger.info(path_num + "Best Iter: [" + std::to_string(best_iteration) +
                "] ELBO (" + std::to_string(elbo_best.elbo) +
                ") evaluations: (" + std::to_string(lbfgs.func().fevals()) +
                ")");
  }

  // Multi-path mode (matching Stan 2.41 single.hpp ReturnLpSamples=true):
  // draw a fresh num_draws proposal batch without reusing the ELBO batch or
  // consuming constrained/GQ RNG on discarded candidates.
  if (fresh_out != nullptr) {
    try {
      *fresh_out = pathfinder_impl::est_approx_draws(
          hooks, rng, taylor_best, (size_t)num_draws, calculate_lp, false);
    } catch (const std::domain_error& e) {
      logger.error(path_num +
                   "Final sampling approximation failed: " + e.what());
      return stan::services::error_codes::SOFTWARE;
    }
    return stan::services::error_codes::OK;
  }

  std::vector<double> row(hooks.n_columns, 0.0);
  const auto emit = [&](double lp_approx, double lp, const Eigen::VectorXd& u) {
    hooks.write_row(rng, u, row.data());
    hooks.on_draw(lp_approx, lp, (double)stride_id, row.data());
  };
  const auto emit_all = [&](const pathfinder_impl::ElboEst& est,
                            Eigen::Index count) {
    for (Eigen::Index i = 0; i < count; ++i)
      emit(est.lp_mat(i, 0), est.lp_mat(i, 1), est.repeat_draws.col(i));
  };
  const int remaining = num_draws - (int)elbo_best.lp_ratio.rows();
  if (remaining > 0) {
    try {
      auto extra = pathfinder_impl::est_approx_draws(
          hooks, rng, taylor_best, (size_t)remaining, calculate_lp, false);
      emit_all(elbo_best, elbo_best.repeat_draws.cols());
      emit_all(extra, extra.repeat_draws.cols());
    } catch (const std::domain_error& e) {
      logger.warn(
          path_num +
          "Final sampling approximation failed with error: " + e.what());
      emit_all(elbo_best, elbo_best.repeat_draws.cols());
    }
  } else {
    emit_all(elbo_best, num_draws);
  }
  return stan::services::error_codes::OK;
}

}  // namespace detail
}  // namespace stanli

#endif
