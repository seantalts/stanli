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
#include <functional>
#include <iomanip>
#include <limits>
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

template <bool ReturnElbo>
inline ElboEst est_approx_draws(const PathfinderHooks& hooks, stan::rng_t& rng,
                                const TaylorApprox& t, size_t num_samples,
                                bool calculate_lp) {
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
      ReturnElbo ? lp_ratio.mean() : -std::numeric_limits<double>::infinity();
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
  stanli::eigen_dgemm_into(hg.data(), p, 1, p, Hk.data(), p, false,
                           grad_est.data(), p, false, 1.0, 0.0);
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
  stanli::eigen_dgemm_into(ninvRSTg.data(), history_size, 1, num_params,
                           ninvRST.data(), history_size, false, grad_est.data(),
                           num_params, false, 1.0, 0.0);
  Eigen::VectorXd alpha_mul_grad = (alpha.array() * grad_est.array()).matrix();
  Eigen::VectorXd yg(num_params);
  stanli::eigen_dgemm_into(yg.data(), num_params, 1, history_size,
                           Ykt_mat.data(), num_params, false, ninvRSTg.data(),
                           history_size, false, 1.0, 0.0);
  Eigen::VectorXd inner(history_size);
  stanli::eigen_dgemm_into(inner.data(), history_size, 1, num_params,
                           Ykt_mat.data(), num_params, true,
                           alpha_mul_grad.data(), num_params, false, 1.0, 0.0);
  stanli::eigen_dgemm_into(inner.data(), history_size, 1, history_size,
                           y_tcrossprod_alpha.data(), history_size, false,
                           ninvRSTg.data(), history_size, false, 1.0, 1.0);
  Eigen::VectorXd nt_inner(num_params);
  stanli::eigen_dgemm_into(nt_inner.data(), num_params, 1, history_size,
                           ninvRST.data(), history_size, true, inner.data(),
                           history_size, false, 1.0, 0.0);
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
    return {est_approx_draws<true>(hooks, rng, approx, num_elbo_draws, true),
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
    stan::callbacks::logger& logger, bool calculate_lp, int refresh = 0) {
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
  pure_opt::LSOptions<double> ls_opts;
  ls_opts.alpha0 = init_alpha;
  pure_opt::ConvergenceOptions<double> conv_opts;
  conv_opts.tolAbsF = tol_obj;
  conv_opts.tolRelF = tol_rel_obj;
  conv_opts.tolAbsGrad = tol_grad;
  conv_opts.tolRelGrad = tol_rel_grad;
  conv_opts.tolAbsX = tol_param;
  conv_opts.maxIts = (size_t)num_iterations;
  using lbfgs_update_t =
      stan::optimization::LBFGSUpdate<double, Eigen::Dynamic>;
  lbfgs_update_t lbfgs_update((size_t)max_history_size);
  pure_opt::BFGSMinimizer<pure_opt::ExecutorAdaptor<const PathfinderHooks>,
                          lbfgs_update_t>
      lbfgs(pure_opt::ExecutorAdaptor<const PathfinderHooks>(hooks, &lbfgs_ss),
            ls_opts, conv_opts, std::move(lbfgs_update));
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
  if (save_iterations) {
    if (hooks.on_record) hooks.on_record(0);
    if (hooks.on_iter) hooks.on_iter(0, prev_params);
  }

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
    std::stringstream msg;
    if (hooks.check_interrupt) hooks.check_interrupt();
    ret = lbfgs.step();
    const double lp = -lbfgs.curr_f();
    const size_t num_evals = lbfgs.func().fevals();
    const bool write_log_cond =
        refresh > 0 &&
        (ret != 0 || !lbfgs.note().empty() || lbfgs.iter_num() == 0 ||
         ((lbfgs.iter_num() + 1) % static_cast<size_t>(refresh) == 0));
    if (write_log_cond) {
      msg << std::setw(5) << log_header << std::setw(15) << lbfgs.iter_num()
          << std::setw(16) << std::scientific << std::setprecision(3) << lp
          << std::setw(15) << std::scientific << std::setprecision(3)
          << lbfgs.prev_step_size() << std::setw(12) << std::scientific
          << std::setprecision(3) << lbfgs.curr_g().norm() << std::setw(13)
          << std::scientific << std::setprecision(3) << lbfgs.alpha()
          << std::setw(11) << std::scientific << std::setprecision(3)
          << lbfgs.alpha0();
    }
    const auto print_log_remainder = [&](double elbo) {
      if (!write_log_cond) return;
      msg << std::setw(10) << num_evals << std::setw(11) << std::scientific
          << std::setprecision(3) << elbo << std::setw(11) << std::scientific
          << std::setprecision(3) << elbo_best.elbo << std::setw(18)
          << lbfgs.note();
      logger.info(msg.str());
    };
    history_size =
        std::min(history_size + 1, static_cast<size_t>(max_history_size));
    if (save_iterations) {
      if (hooks.on_record) hooks.on_record((int)lbfgs.iter_num());
      if (hooks.on_iter) hooks.on_iter((int)lbfgs.iter_num(), prev_params);
    }
    if (ret == -1) {
      print_log_remainder(std::numeric_limits<double>::quiet_NaN());
      if (!lbfgs_ss.str().empty()) {
        logger.info(lbfgs_ss);
        lbfgs_ss.str("");
      }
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
      Eigen::Map<Eigen::MatrixXd> Ykt_map(Ykt_mat.data(), num_parameters,
                                          (Eigen::Index)history_size);
      for (Eigen::Index i = 0; i < (Eigen::Index)history_size; ++i)
        Ykt_map.col(i) = grad_buff[(size_t)i];
      Eigen::Map<Eigen::MatrixXd> Skt_map(Skt_mat.data(), num_parameters,
                                          (Eigen::Index)history_size);
      for (Eigen::Index i = 0; i < (Eigen::Index)history_size; ++i)
        Skt_map.col(i) = param_buff[(size_t)i];

      std::string iter_msg =
          path_num + "Iter: [" + std::to_string(lbfgs.iter_num()) + "] ";
      auto res = pathfinder_impl::eval_approx(
          rng, hooks, alpha, lbfgs.curr_x(), lbfgs.curr_g(), Ykt_map, Skt_map,
          (size_t)num_elbo_draws, iter_msg, logger);
      if (!lbfgs_ss.str().empty()) {
        logger.info(lbfgs_ss);
        lbfgs_ss.str("");
      }
      const double res_elbo = res.first.elbo;
      if (!std::isinf(res_elbo) && res_elbo > elbo_best.elbo) {
        elbo_best = std::move(res.first);
        taylor_best = std::move(res.second);
        best_iteration = (Eigen::Index)lbfgs.iter_num();
      }
      print_log_remainder(res_elbo);
    } catch (const std::exception& e) {
      if (!lbfgs_ss.str().empty()) {
        logger.info(lbfgs_ss);
        lbfgs_ss.str("");
      }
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

  std::vector<double> row(hooks.n_columns, 0.0);
  const auto emit = [&](double lp_approx, double lp, const Eigen::VectorXd& u) {
    hooks.write_row(rng, u, row.data());
    hooks.on_draw(lp_approx, lp, (double)stride_id, row.data());
  };
  const auto& elbo_draws = elbo_best.repeat_draws;
  const auto& elbo_lp_mat = elbo_best.lp_mat;
  const int remaining = num_draws - (int)elbo_best.lp_ratio.rows();
  if (remaining > 0) {
    try {
      auto extra = pathfinder_impl::est_approx_draws<false>(
          hooks, rng, taylor_best, (size_t)remaining, calculate_lp);
      for (Eigen::Index i = 0; i < elbo_draws.cols(); ++i)
        emit(elbo_lp_mat(i, 0), elbo_lp_mat(i, 1), elbo_draws.col(i));
      for (Eigen::Index j = 0; j < extra.repeat_draws.cols(); ++j)
        emit(extra.lp_mat(j, 0), extra.lp_mat(j, 1), extra.repeat_draws.col(j));
    } catch (const std::domain_error& e) {
      logger.warn(
          path_num +
          "Final sampling approximation failed with error: " + e.what());
      for (Eigen::Index i = 0; i < elbo_draws.cols(); ++i)
        emit(elbo_lp_mat(i, 0), elbo_lp_mat(i, 1), elbo_draws.col(i));
    }
  } else {
    for (Eigen::Index i = 0; i < num_draws; ++i)
      emit(elbo_lp_mat(i, 0), elbo_lp_mat(i, 1), elbo_draws.col(i));
  }
  return stan::services::error_codes::OK;
}

}  // namespace detail
}  // namespace stanli

#endif
