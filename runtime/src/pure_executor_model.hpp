// Pure-double model wrapper over an Executor for NUTS/HMC and L-BFGS.
//
// propto and jacobian are fixed at compile time in the executor's program:
// whether it has the Jacobian terms is a compile option
// (CompileOptions::include_jacobian, checked with has_jacobian_setting()),
// and each density's propto choice is baked into its variant bits.
#ifndef STANLI_PURE_EXECUTOR_MODEL_HPP
#define STANLI_PURE_EXECUTOR_MODEL_HPP

#include <stanli/rejection.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/callbacks/logger.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace stanli {

class PureExecutorModel {
 public:
  explicit PureExecutorModel(Executor& ex) : ex_(&ex) {}

  size_t num_params_r() const { return static_cast<size_t>(ex_->n_params()); }
  Executor& executor() const { return *ex_; }

  double log_prob_value(const Eigen::VectorXd& q) const {
    const int64_t n = ex_->n_params();
    for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = q(i);
    try {
      return ex_->forward();
    } catch (const std::exception& e) {
      if (!rejects_point(e)) throw;
      return -std::numeric_limits<double>::infinity();
    }
  }

  void value_and_grad(const Eigen::VectorXd& x, double& f,
                      Eigen::VectorXd& grad_f) const {
    const int64_t n = ex_->n_params();
    Eigen::Map<Eigen::VectorXd>(ex_->params_data(), n) = x;
    if (grad_f.size() != n) grad_f.resize(n);
    try {
      f = ex_->gradient(grad_f.data());
    } catch (const std::exception& e) {
      if (!rejects_point(e)) throw;
      f = -std::numeric_limits<double>::infinity();
      grad_f.setZero();
    }
  }

  void log_prob_grad(const Eigen::VectorXd& x, double& f,
                     Eigen::VectorXd& grad_f,
                     stan::callbacks::logger& logger) const {
    const Executor::FastGrad& fg = ex_->fast_grad();
    if (fg) [[likely]] {
      const int64_t n = ex_->n_params();
      if (grad_f.size() != n) grad_f.resize(n);
      double* params = ex_->params_data();
      if (n > 0 && params != x.data()) {
        std::memcpy(params, x.data(), static_cast<size_t>(n) * sizeof(double));
      }
      const int32_t rc = fg.fn(fg.ctx, x.data(), &f, grad_f.data());
      if (rc == 0) [[likely]] {
        ex_->record_fast_grad();
        return;
      }
      log_prob_grad_cold_(rc, x, f, grad_f, logger);
      return;
    }
    log_prob_grad_slow_(x, f, grad_f, logger);
  }

  // Evaluates -log_prob and -grad_log_prob in one shot for HMC/NUTS without
  // a separate negation pass.
  void neg_log_prob_grad(const Eigen::VectorXd& x, double& neg_f,
                         Eigen::VectorXd& neg_grad_f,
                         stan::callbacks::logger& logger) const {
    const Executor::FastGrad& fg = ex_->fast_grad();
    if (fg) [[likely]] {
      const int64_t n = ex_->n_params();
      if (neg_grad_f.size() != n) neg_grad_f.resize(n);
      double* params = ex_->params_data();
      if (n > 0 && params != x.data()) {
        std::memcpy(params, x.data(), static_cast<size_t>(n) * sizeof(double));
      }
      const int32_t rc = fg.fn_neg(fg.ctx, x.data(), &neg_f, neg_grad_f.data());
      if (rc == 0) [[likely]] {
        ex_->record_fast_grad();
        return;
      }
      log_prob_grad_cold_(rc, x, neg_f, neg_grad_f, logger);
      neg_f = -neg_f;
      neg_grad_f = -neg_grad_f;
      return;
    }
    log_prob_grad_slow_(x, neg_f, neg_grad_f, logger);
    neg_f = -neg_f;
    neg_grad_f = -neg_grad_f;
  }

  void unconstrained_param_names(std::vector<std::string>& names,
                                 bool /*include_tp*/ = true,
                                 bool /*include_gq*/ = true) const {
    for (int64_t i = 0; i < ex_->n_params(); ++i)
      names.push_back("q." + std::to_string(i + 1));
  }

 private:
  static void report_rejection_(const std::exception& e,
                                stan::callbacks::logger& logger) {
    logger.error(
        "Informational Message: The current Metropolis proposal "
        "is about to be rejected because of the following issue:");
    logger.error(e.what());
    logger.error(
        "If this warning occurs sporadically, such as for highly "
        "constrained variable types like covariance matrices, "
        "then the sampler is fine,");
    logger.error(
        "but if this warning occurs often then your model may be "
        "either severely ill-conditioned or misspecified.");
    logger.error("");
  }

  [[gnu::noinline]] void log_prob_grad_cold_(
      int32_t rc, const Eigen::VectorXd& x, double& f, Eigen::VectorXd& grad_f,
      stan::callbacks::logger& logger) const {
    try {
      f = ex_->handle_fast_grad_error(rc, x.data(), grad_f.data());
    } catch (const std::exception& e) {
      if (!rejects_point(e)) throw;
      report_rejection_(e, logger);
      f = -std::numeric_limits<double>::infinity();
      grad_f.setZero();
    }
  }

  void log_prob_grad_slow_(const Eigen::VectorXd& x, double& f,
                           Eigen::VectorXd& grad_f,
                           stan::callbacks::logger& logger) const {
    const int64_t n = ex_->n_params();
    Eigen::Map<Eigen::VectorXd>(ex_->params_data(), n) = x;
    if (grad_f.size() != n) grad_f.resize(n);
    try {
      f = ex_->gradient(grad_f.data());
    } catch (const std::exception& e) {
      if (!rejects_point(e)) throw;
      report_rejection_(e, logger);
      f = -std::numeric_limits<double>::infinity();
      grad_f.setZero();
    }
  }

  Executor* ex_;
};

}  // namespace stanli

#endif
