#ifndef STANLI_PATHFINDER_SINGLE_HPP
#define STANLI_PATHFINDER_SINGLE_HPP

// One instantiation of Stan's single-path Pathfinder for both of its callers.
//
// stan::services::pathfinder::pathfinder_lbfgs_single is a very large
// function template: under GCC -g -O2 one instantiation of it takes about
// 20 s and 3 GB to compile. run_pathfinder (pathfinder.cpp) and
// run_pathfinder_paths (pathfinder_service.cpp) each used to instantiate it
// with their own model and writer types. Now pathfinder.cpp instantiates it
// once, over PathfinderModelRef, stan::callbacks::writer and PathDiagnostics,
// and both callers go through pathfinder_single.
//
// Each caller keeps its own model class. PathfinderTargetFor<M> wraps it, and
// its virtual functions call the same member templates of M that the service
// called before, so a caller's model behaves exactly as it did. The cost is
// one virtual call per log density, next to a whole model evaluation.

#include <stan/callbacks/interrupt.hpp>
#include <stan/callbacks/logger.hpp>
#include <stan/callbacks/structured_writer.hpp>
#include <stan/callbacks/writer.hpp>
#include <stan/io/var_context.hpp>
#include <stan/math/rev/core/var.hpp>
#include <stan/services/util/create_rng.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

namespace stanli {
namespace detail {

// The diagnostic writer that Pathfinder gets. The service writes
// std::size_t values, and structured_writer's integer overloads are
// fixed-width: where std::size_t is `unsigned long` and uint64_t is
// `unsigned long long` (macOS, wasm) no overload matches exactly and the
// call is ambiguous. This template sends every integer to a fixed-width
// overload. Override the virtual functions to record what the service
// writes; this class itself records nothing.
class PathDiagnostics : public stan::callbacks::structured_writer {
 public:
  using stan::callbacks::structured_writer::write;
  template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
  void write(const std::string& key, T value) {
    if constexpr (std::is_signed_v<T>)
      stan::callbacks::structured_writer::write(key,
                                                static_cast<long long>(value));
    else
      stan::callbacks::structured_writer::write(key,
                                                static_cast<uint64_t>(value));
  }
};

// What Pathfinder asks of a model, as virtual functions. The log densities
// take propto and jacobian as arguments in place of template parameters.
class PathfinderTarget {
 public:
  using var = stan::math::var;
  using VectorV = Eigen::Matrix<var, -1, 1>;

  virtual ~PathfinderTarget() = default;

  virtual size_t num_params_r() const = 0;
  virtual void get_param_names(std::vector<std::string>& names, bool tp,
                               bool gq) const = 0;
  virtual void constrained_param_names(std::vector<std::string>& names, bool tp,
                                       bool gq) const = 0;
  virtual void unconstrained_param_names(std::vector<std::string>& names,
                                         bool tp, bool gq) const = 0;
  virtual void transform_inits(const stan::io::var_context& context,
                               std::vector<int>& params_i,
                               std::vector<double>& params_r,
                               std::ostream* msgs) const = 0;
  virtual void get_dims(std::vector<std::vector<size_t>>& dims, bool tp,
                        bool gq) const = 0;
  virtual void write_array(stan::rng_t& rng, Eigen::VectorXd& params_r,
                           Eigen::VectorXd& values, bool tp, bool gq,
                           std::ostream* msgs) const = 0;
  virtual void write_array(stan::rng_t& rng, std::vector<double>& params_r,
                           std::vector<int>& params_i,
                           std::vector<double>& values, bool tp, bool gq,
                           std::ostream* msgs) const = 0;

  virtual double log_prob(bool propto, bool jacobian, Eigen::VectorXd& q,
                          std::ostream* msgs) const = 0;
  virtual var log_prob(bool propto, bool jacobian, VectorV& q,
                       std::ostream* msgs) const = 0;
  virtual double log_prob(bool propto, bool jacobian,
                          std::vector<double>& params_r,
                          std::vector<int>& params_i,
                          std::ostream* msgs) const = 0;
  virtual var log_prob(bool propto, bool jacobian, std::vector<var>& params_r,
                       std::vector<int>& params_i,
                       std::ostream* msgs) const = 0;
};

template <class M>
class PathfinderTargetFor final : public PathfinderTarget {
 public:
  explicit PathfinderTargetFor(const M& model) : model_(&model) {}

  size_t num_params_r() const override { return model_->num_params_r(); }
  void get_param_names(std::vector<std::string>& names, bool tp,
                       bool gq) const override {
    model_->get_param_names(names, tp, gq);
  }
  void constrained_param_names(std::vector<std::string>& names, bool tp,
                               bool gq) const override {
    model_->constrained_param_names(names, tp, gq);
  }
  void unconstrained_param_names(std::vector<std::string>& names, bool tp,
                                 bool gq) const override {
    model_->unconstrained_param_names(names, tp, gq);
  }
  void transform_inits(const stan::io::var_context& context,
                       std::vector<int>& params_i,
                       std::vector<double>& params_r,
                       std::ostream* msgs) const override {
    model_->transform_inits(context, params_i, params_r, msgs);
  }
  void get_dims(std::vector<std::vector<size_t>>& dims, bool tp,
                bool gq) const override {
    model_->get_dims(dims, tp, gq);
  }
  void write_array(stan::rng_t& rng, Eigen::VectorXd& params_r,
                   Eigen::VectorXd& values, bool tp, bool gq,
                   std::ostream* msgs) const override {
    model_->write_array(rng, params_r, values, tp, gq, msgs);
  }
  void write_array(stan::rng_t& rng, std::vector<double>& params_r,
                   std::vector<int>& params_i, std::vector<double>& values,
                   bool tp, bool gq, std::ostream* msgs) const override {
    model_->write_array(rng, params_r, params_i, values, tp, gq, msgs);
  }

  double log_prob(bool propto, bool jacobian, Eigen::VectorXd& q,
                  std::ostream* msgs) const override {
    return dispatch(propto, jacobian, q, msgs);
  }
  var log_prob(bool propto, bool jacobian, VectorV& q,
               std::ostream* msgs) const override {
    return dispatch(propto, jacobian, q, msgs);
  }
  double log_prob(bool propto, bool jacobian, std::vector<double>& params_r,
                  std::vector<int>& params_i,
                  std::ostream* msgs) const override {
    return dispatch(propto, jacobian, params_r, params_i, msgs);
  }
  var log_prob(bool propto, bool jacobian, std::vector<var>& params_r,
               std::vector<int>& params_i, std::ostream* msgs) const override {
    return dispatch(propto, jacobian, params_r, params_i, msgs);
  }

 private:
  template <typename... Args>
  auto dispatch(bool propto, bool jacobian, Args&... args) const {
    if (propto)
      return jacobian ? model_->template log_prob<true, true>(args...)
                      : model_->template log_prob<true, false>(args...);
    return jacobian ? model_->template log_prob<false, true>(args...)
                    : model_->template log_prob<false, false>(args...);
  }

  const M* model_;
};

// The model type that pathfinder_lbfgs_single is instantiated with: the
// member templates that Stan calls, each forwarded to a PathfinderTarget.
class PathfinderModelRef {
 public:
  explicit PathfinderModelRef(const PathfinderTarget& target)
      : target_(&target) {}

  size_t num_params_r() const { return target_->num_params_r(); }
  void get_param_names(std::vector<std::string>& names, bool tp = true,
                       bool gq = true) const {
    target_->get_param_names(names, tp, gq);
  }
  void constrained_param_names(std::vector<std::string>& names, bool tp = true,
                               bool gq = true) const {
    target_->constrained_param_names(names, tp, gq);
  }
  void unconstrained_param_names(std::vector<std::string>& names,
                                 bool tp = true, bool gq = true) const {
    target_->unconstrained_param_names(names, tp, gq);
  }
  void transform_inits(const stan::io::var_context& context,
                       std::vector<int>& params_i,
                       std::vector<double>& params_r,
                       std::ostream* msgs = nullptr) const {
    target_->transform_inits(context, params_i, params_r, msgs);
  }
  void get_dims(std::vector<std::vector<size_t>>& dims, bool tp = true,
                bool gq = true) const {
    target_->get_dims(dims, tp, gq);
  }
  void write_array(stan::rng_t& rng, Eigen::VectorXd& params_r,
                   Eigen::VectorXd& values, bool tp = true, bool gq = true,
                   std::ostream* msgs = nullptr) const {
    target_->write_array(rng, params_r, values, tp, gq, msgs);
  }
  void write_array(stan::rng_t& rng, std::vector<double>& params_r,
                   std::vector<int>& params_i, std::vector<double>& values,
                   bool tp = true, bool gq = true,
                   std::ostream* msgs = nullptr) const {
    target_->write_array(rng, params_r, params_i, values, tp, gq, msgs);
  }

  template <bool propto, bool jacobian, typename T>
  T log_prob(Eigen::Matrix<T, -1, 1>& q, std::ostream* msgs) const {
    return target_->log_prob(propto, jacobian, q, msgs);
  }
  template <bool propto, bool jacobian, typename T>
  T log_prob(std::vector<T>& params_r, std::vector<int>& params_i,
             std::ostream* msgs) const {
    return target_->log_prob(propto, jacobian, params_r, params_i, msgs);
  }

 private:
  const PathfinderTarget* target_;
};

// stan::services::pathfinder::pathfinder_lbfgs_single over the types above,
// with its arguments in the same order. Defined in pathfinder.cpp.
int pathfinder_single(
    const PathfinderTarget& target, const stan::io::var_context& init,
    unsigned int random_seed, unsigned int stride_id, double init_radius,
    int max_history_size, double init_alpha, double tol_obj, double tol_rel_obj,
    double tol_grad, double tol_rel_grad, double tol_param, int num_iterations,
    int num_elbo_draws, int num_draws, bool save_iterations, int refresh,
    stan::callbacks::interrupt& interrupt, stan::callbacks::logger& logger,
    stan::callbacks::writer& init_writer,
    stan::callbacks::writer& parameter_writer,
    PathDiagnostics& diagnostic_writer, bool calculate_lp);

}  // namespace detail
}  // namespace stanli

#endif
