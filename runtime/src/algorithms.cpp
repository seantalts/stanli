#include <stanli/algorithms.hpp>
#include <stanli/estimate.hpp>

#include "initialize.hpp"
#include "pure_advi.hpp"
#include "service_model.hpp"

#include <stan/services/error_codes.hpp>
#include <stan/services/util/create_rng.hpp>
#include <stan/services/util/experimental_message.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {

namespace {

bool refuse(AlgorithmResult& out, bool bad, const char* message) {
  if (!bad) return false;
  out.return_code = 1;
  out.message = message;
  return true;
}

double finite_diff_stepsize(double u) {
  static const double cbrt_epsilon =
      std::cbrt(std::numeric_limits<double>::epsilon());
  return cbrt_epsilon * std::fmax(1.0, std::fabs(u));
}

void finite_diff_hessian_from_grad(const detail::ServiceModel& model,
                                   const Eigen::VectorXd& x, double& fx,
                                   Eigen::VectorXd& grad_fx,
                                   Eigen::MatrixXd& hess_fx) {
  const int d = (int)x.size();
  hess_fx.resize(d, d);
  model.value_and_grad(x, fx, grad_fx);

  std::vector<Eigen::VectorXd> g_plus((size_t)d);
  std::vector<Eigen::VectorXd> g_minus((size_t)d);
  std::vector<double> epsilons((size_t)d);
  double tmp = 0.0;

  for (int i = 0; i < d; ++i) {
    Eigen::VectorXd x_temp(x);
    epsilons[(size_t)i] = finite_diff_stepsize(x(i));
    x_temp(i) += epsilons[(size_t)i];
    model.value_and_grad(x_temp, tmp, g_plus[(size_t)i]);
  }
  for (int i = 0; i < d; ++i) {
    Eigen::VectorXd x_temp(x);
    x_temp(i) -= epsilons[(size_t)i];
    model.value_and_grad(x_temp, tmp, g_minus[(size_t)i]);
  }
  for (int i = 0; i < d; ++i) {
    for (int j = i; j < d; ++j) {
      hess_fx(j, i) = (g_plus[(size_t)j](i) - g_minus[(size_t)j](i)) /
                          (4 * epsilons[(size_t)j]) +
                      (g_plus[(size_t)i](j) - g_minus[(size_t)i](j)) /
                          (4 * epsilons[(size_t)i]);
      hess_fx(i, j) = hess_fx(j, i);
    }
  }
}

int init_for_service(Executor& ex, stan::rng_t& rng, double init_radius,
                     const double* init, std::vector<double>& cont,
                     stan::callbacks::logger& logger,
                     const detail::ServiceModel& model) {
  cont.resize((size_t)ex.n_params());
  try {
    initialize_point(ex, rng, init_radius, init, cont.data(),
                     [&] { model.check_interrupt(); });
  } catch (const std::exception& e) {
    logger.error(e.what());
    return stan::services::error_codes::CONFIG;
  }
  return stan::services::error_codes::OK;
}

}  // namespace

AlgorithmResult run_fixed_param(Executor& ex, const AlgorithmHost& host,
                                const FixedParamConfig& cfg) {
  AlgorithmResult out;
  const detail::ServiceHooks hooks{&host.names, host.row, host.poll};
  detail::ServiceModel model(ex, hooks);
  detail::SinkLogger logger(host.log);
  detail::RowCollector rows(2);  // lp__, accept_stat__

  detail::run_service(out, logger, "fixed_param", [&]() -> int {
    stan::rng_t rng =
        stan::services::util::create_rng(cfg.seed, (unsigned int)cfg.chain_id);
    std::vector<double> cont;
    if (int rc = init_for_service(ex, rng, cfg.init_radius, cfg.init, cont,
                                  logger, model))
      return rc;

    const size_t ncols = model.n_columns();
    rows.set_columns(ncols);
    std::vector<double> vals(ncols, 0.0);
    const double lead[2] = {0.0, 0.0};
    const int thin = cfg.thin > 0 ? cfg.thin : 1;
    const int refresh = cfg.refresh;
    const int finish = cfg.samples;
    try {
      for (int m = 0; m < cfg.samples; ++m) {
        model.check_interrupt();
        if (refresh > 0 &&
            (m + 1 == finish || m == 0 || (m + 1) % refresh == 0)) {
          const int it_print_width = static_cast<int>(
              std::ceil(std::log10(static_cast<double>(finish))));
          std::stringstream message;
          message << "Iteration: ";
          message << std::setw(it_print_width) << m + 1 << " / " << finish;
          message << " [" << std::setw(3)
                  << static_cast<int>((100.0 * (m + 1)) / finish) << "%] ";
          message << " (Sampling)";
          logger.info(message);
        }
        if (m % thin == 0) {
          try {
            model.write_row(rng, cont.data(), vals.data(), true);
          } catch (const detail::Interrupted&) {
            throw;
          } catch (const std::exception& e) {
            logger.info(e.what());
            vals.assign(ncols, std::numeric_limits<double>::quiet_NaN());
          }
          rows.push(lead, vals.data(), ncols);
        }
      }
    } catch (const detail::Interrupted&) {
      throw;
    } catch (const std::exception& e) {
      logger.error(e.what());
      return stan::services::error_codes::SOFTWARE;
    }
    return stan::services::error_codes::OK;
  });
  if (out.return_code != 0 || out.interrupted) return out;
  out.n_columns = (int64_t)model.n_columns();
  out.n_rows = (int64_t)rows.rows();
  out.values = std::move(rows.values());
  return out;
}

AlgorithmResult run_laplace(Executor& ex, const AlgorithmHost& host,
                            const double* mode, const LaplaceConfig& cfg) {
  AlgorithmResult out;
  if (refuse(out, !ex.model().has_jacobian_setting(cfg.jacobian),
             jacobian_mismatch("laplace", cfg.jacobian).c_str()) ||
      refuse(out, mode == nullptr, "laplace needs a mode"))
    return out;

  const detail::ServiceHooks hooks{&host.names, host.row, host.poll};
  detail::ServiceModel model(ex, hooks);
  detail::SinkLogger logger(host.log);
  detail::RowCollector rows(2);  // log_p__, log_q__
  const Eigen::VectorXd theta_hat =
      Eigen::Map<const Eigen::VectorXd>(mode, (Eigen::Index)ex.n_params());

  detail::run_service(out, logger, "laplace", [&] {
    try {
      if (cfg.draws <= 0) {
        throw std::domain_error("Number of draws must be > 0; found draws = " +
                                std::to_string(cfg.draws));
      }
      const int num_unc = (int)ex.n_params();
      if (theta_hat.size() != num_unc) {
        throw std::domain_error(
            "Specified mode is wrong size; expected " +
            std::to_string(num_unc) +
            " unconstrained parameters, but specified mode has size = " +
            std::to_string(theta_hat.size()));
      }
      const size_t draw_size = model.n_columns();
      rows.set_columns(draw_size);

      double log_p_mode = 0.0;
      Eigen::VectorXd grad;
      Eigen::MatrixXd hessian;
      if (cfg.refresh > 0) logger.info("Calculating Hessian");
      model.check_interrupt();
      finite_diff_hessian_from_grad(model, theta_hat, log_p_mode, grad,
                                    hessian);
      model.check_interrupt();
      if (cfg.refresh > 0)
        logger.info("Calculating inverse of Cholesky factor");
      // Deliberate departure from CmdStan's laplace_sample.hpp, which uses
      // llt().matrixL() without checking info() (matching laplace.cpp).
      if (!hessian.allFinite()) {
        throw std::domain_error(
            "laplace_sample: Hessian is not finite at the specified mode");
      }
      Eigen::LLT<Eigen::MatrixXd> llt_neg_hessian(-hessian);
      if (llt_neg_hessian.info() != Eigen::Success) {
        throw std::domain_error(
            "laplace_sample: negative Hessian is not positive definite at the "
            "specified mode (Cholesky factorization failed)");
      }
      Eigen::MatrixXd L_neg_hessian = llt_neg_hessian.matrixL();
      model.check_interrupt();
      Eigen::MatrixXd inv_sqrt_neg_hessian =
          L_neg_hessian.inverse().transpose();
      model.check_interrupt();
      Eigen::MatrixXd half_hessian = 0.5 * hessian;

      if (cfg.refresh > 0) logger.info("Generating draws");
      std::stringstream refresh_msg;
      stan::rng_t rng = stan::services::util::create_rng(cfg.seed, 0);
      Eigen::VectorXd z(num_unc);
      Eigen::VectorXd unc_draw(num_unc);
      Eigen::VectorXd draw_vec;
      for (int m = 0; m < cfg.draws; ++m) {
        model.check_interrupt();
        if (cfg.refresh > 0 && m % cfg.refresh == 0) {
          refresh_msg << "iteration: " << std::to_string(m);
          logger.info(refresh_msg);
          refresh_msg.str(std::string());
        }
        for (int n = 0; n < num_unc; ++n) {
          boost::variate_generator<stan::rng_t&, boost::normal_distribution<>>
              norm_rng(rng, boost::normal_distribution<>(0.0, 1.0));
          z(n) = norm_rng();
        }
        unc_draw = theta_hat + inv_sqrt_neg_hessian * z;
        model.write_array(rng, unc_draw, draw_vec, true);
        const double log_p = cfg.calculate_lp
                                 ? model.log_prob_value(unc_draw)
                                 : std::numeric_limits<double>::quiet_NaN();
        const Eigen::VectorXd diff = unc_draw - theta_hat;
        const double log_q = diff.transpose() * half_hessian * diff;
        const double lead[2] = {log_p, log_q};
        rows.push(lead, draw_vec.data(), draw_size);
      }
      return stan::services::error_codes::OK;
    } catch (const detail::Interrupted&) {
      throw;
    } catch (const std::exception& e) {
      logger.error(e.what());
      return stan::services::error_codes::CONFIG;
    }
  });
  if (out.return_code != 0 || out.interrupted) return out;
  out.n_columns = (int64_t)model.n_columns();
  out.n_rows = (int64_t)rows.rows();
  out.lp.resize(rows.rows());
  out.lp_approx.resize(rows.rows());
  for (size_t i = 0; i < rows.rows(); ++i) {
    out.lp[i] = rows.lead(i, 0);
    out.lp_approx[i] = rows.lead(i, 1);
  }
  out.values = std::move(rows.values());
  return out;
}

AlgorithmResult run_variational(Executor& ex, const AlgorithmHost& host,
                                const VariationalConfig& cfg) {
  AlgorithmResult out;
  const detail::ServiceHooks hooks{&host.names, host.row, host.poll};
  detail::ServiceModel model(ex, hooks);
  detail::SinkLogger logger(host.log);
  detail::RowCollector rows(3);  // lp__ (always 0), log_p__, log_g__

  detail::run_service(out, logger, "variational", [&]() -> int {
    stan::services::util::experimental_message(logger);
    stan::rng_t rng =
        stan::services::util::create_rng(cfg.seed, (unsigned int)cfg.chain_id);
    std::vector<double> cont_vector;
    if (int rc = init_for_service(ex, rng, cfg.init_radius, cfg.init,
                                  cont_vector, logger, model))
      return rc;
    Eigen::VectorXd cont_params =
        Eigen::Map<Eigen::VectorXd>(cont_vector.data(), cont_vector.size());
    try {
      if (cfg.fullrank) {
        pure_advi::Advi<pure_advi::NormalFullrank> advi(
            model, cont_params, rng, cfg.grad_samples, cfg.elbo_samples,
            cfg.eval_elbo, cfg.output_samples);
        return advi.run(cfg.eta, cfg.adapt_engaged, cfg.adapt_iter,
                        cfg.tol_rel_obj, cfg.iter, logger, rows);
      }
      pure_advi::Advi<pure_advi::NormalMeanfield> advi(
          model, cont_params, rng, cfg.grad_samples, cfg.elbo_samples,
          cfg.eval_elbo, cfg.output_samples);
      return advi.run(cfg.eta, cfg.adapt_engaged, cfg.adapt_iter,
                      cfg.tol_rel_obj, cfg.iter, logger, rows);
    } catch (const detail::Interrupted&) {
      throw;
    } catch (const std::exception& e) {
      logger.error(e.what());
      return stan::services::error_codes::SOFTWARE;
    }
  });
  if (out.return_code != 0 || out.interrupted) return out;
  if (rows.rows() < 1) {
    out.return_code = 1;
    out.message = "variational wrote no output";
    return out;
  }
  out.n_columns = (int64_t)model.n_columns();
  const size_t width = model.n_columns();
  const size_t draws = rows.rows() - 1;
  out.n_rows = (int64_t)draws;
  std::vector<double>& all = rows.values();
  out.mean.assign(all.begin(), all.begin() + (std::ptrdiff_t)width);
  out.values.assign(all.begin() + (std::ptrdiff_t)width, all.end());
  out.lp.resize(draws);
  out.lp_approx.resize(draws);
  for (size_t i = 0; i < draws; ++i) {
    out.lp[i] = rows.lead(i + 1, 1);
    out.lp_approx[i] = rows.lead(i + 1, 2);
  }
  return out;
}

}  // namespace stanli
