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
      if (ends_run(e)) throw;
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
      if (ends_run(e)) throw;
      f = -std::numeric_limits<double>::infinity();
      grad_f.setZero();
    }
  }

  void log_prob_grad(const Eigen::VectorXd& x, double& f,
                     Eigen::VectorXd& grad_f,
                     stan::callbacks::logger& logger) const {
    const int64_t n = ex_->n_params();
    Eigen::Map<Eigen::VectorXd>(ex_->params_data(), n) = x;
    if (grad_f.size() != n) grad_f.resize(n);
    try {
      f = ex_->gradient(grad_f.data());
    } catch (const std::exception& e) {
      if (ends_run(e)) throw;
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
      f = -std::numeric_limits<double>::infinity();
      grad_f.setZero();
    }
  }

  void unconstrained_param_names(std::vector<std::string>& names,
                                 bool /*include_tp*/ = true,
                                 bool /*include_gq*/ = true) const {
    for (int64_t i = 0; i < ex_->n_params(); ++i)
      names.push_back("q." + std::to_string(i + 1));
  }

 private:
  Executor* ex_;
};

}  // namespace stanli

#endif
