// Pure-double NUTS/HMC Hamiltonians and sampler aliases.
//
// Stan's stan/mcmc/hmc/hamiltonians/base_hamiltonian.hpp includes
// stan/model/gradient.hpp -> stan/math/rev.hpp even though NUTS evaluates only
// double log_prob and gradient. These thin subclasses replicate the exact
// arithmetic and RNG draw order of Stan's unit_e, diag_e, and dense_e metrics
// while reusing Stan's base_nuts, base_hmc, expl_leapfrog, point types, and
// adaptation classes directly.
#ifndef STANLI_PURE_NUTS_HPP
#define STANLI_PURE_NUTS_HPP

#include <stan/callbacks/logger.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/welford_covar_estimator.hpp>
#include <stan/math/prim/fun/welford_var_estimator.hpp>
#include <stan/mcmc/hmc/hamiltonians/dense_e_point.hpp>
#include <stan/mcmc/hmc/hamiltonians/diag_e_point.hpp>
#include <stan/mcmc/hmc/hamiltonians/unit_e_point.hpp>
#include <stan/mcmc/hmc/integrators/expl_leapfrog.hpp>
#include <stan/mcmc/stepsize_adapter.hpp>
// base_nuts.hpp, var_adaptation.hpp, and covar_adaptation.hpp include the
// <stan/math/prim.hpp> umbrella even though they only use Eigen, log_sum_exp,
// and the Welford estimators included above. Guard it out as data.cpp does for
// rapidjson_parser.hpp so NUTS avoids parsing ~2,600 unused headers.
#ifdef STAN_MATH_PRIM_HPP
#include <stan/mcmc/hmc/nuts/base_nuts.hpp>
#include <stan/mcmc/stepsize_covar_adapter.hpp>
#include <stan/mcmc/stepsize_var_adapter.hpp>
#else
#define STAN_MATH_PRIM_HPP
#include <stan/mcmc/hmc/nuts/base_nuts.hpp>
#include <stan/mcmc/stepsize_covar_adapter.hpp>
#include <stan/mcmc/stepsize_var_adapter.hpp>
#undef STAN_MATH_PRIM_HPP
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace stanli {
namespace pure_mcmc {

template <class Model, class = void>
struct has_neg_log_prob_grad : std::false_type {};

template <class Model>
struct has_neg_log_prob_grad<
    Model, std::void_t<decltype(std::declval<const Model&>().neg_log_prob_grad(
               std::declval<const Eigen::VectorXd&>(), std::declval<double&>(),
               std::declval<Eigen::VectorXd&>(),
               std::declval<stan::callbacks::logger&>()))>> : std::true_type {};

template <class Model, class Point, class BaseRNG>
class base_hamiltonian {
 public:
  explicit base_hamiltonian(const Model& model) : model_(model) {}
  ~base_hamiltonian() = default;

  using PointType = Point;

  virtual double T(Point& z) = 0;
  double V(Point& z) { return z.V; }
  virtual double tau(Point& z) = 0;
  virtual double phi(Point& z) = 0;
  double H(Point& z) { return T(z) + V(z); }

  virtual double dG_dt(Point& z, stan::callbacks::logger& logger) = 0;
  virtual Eigen::VectorXd dtau_dq(Point& z,
                                  stan::callbacks::logger& logger) = 0;
  virtual Eigen::VectorXd dtau_dp(Point& z) = 0;
  virtual Eigen::VectorXd dphi_dq(Point& z,
                                  stan::callbacks::logger& logger) = 0;
  virtual void sample_p(Point& z, BaseRNG& rng) = 0;

  void init(Point& z, stan::callbacks::logger& logger) {
    this->update_potential_gradient(z, logger);
  }

  void update_potential(Point& z, stan::callbacks::logger& logger) {
    try {
      z.V = -model_.log_prob_value(z.q);
    } catch (const std::domain_error& e) {
      this->write_error_msg_(e, logger);
      z.V = std::numeric_limits<double>::infinity();
    }
  }

  void update_potential_gradient(Point& z, stan::callbacks::logger& logger) {
    if constexpr (has_neg_log_prob_grad<Model>::value) {
      model_.neg_log_prob_grad(z.q, z.V, z.g, logger);
    } else {
      try {
        model_.log_prob_grad(z.q, z.V, z.g, logger);
        z.V = -z.V;
      } catch (const std::domain_error& e) {
        this->write_error_msg_(e, logger);
        z.V = std::numeric_limits<double>::infinity();
      }
      z.g = -z.g;
    }
  }

  void update_metric(Point&, stan::callbacks::logger&) {}
  void update_metric_gradient(Point&, stan::callbacks::logger&) {}

  void update_gradients(Point& z, stan::callbacks::logger& logger) {
    update_potential_gradient(z, logger);
  }

 protected:
  const Model& model_;

  void write_error_msg_(const std::exception& e,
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
};

template <class Model, class BaseRNG>
class unit_e_metric
    : public base_hamiltonian<Model, stan::mcmc::unit_e_point, BaseRNG> {
 public:
  explicit unit_e_metric(const Model& model)
      : base_hamiltonian<Model, stan::mcmc::unit_e_point, BaseRNG>(model) {}

  double T(stan::mcmc::unit_e_point& z) override {
    return 0.5 * z.p.squaredNorm();
  }
  double tau(stan::mcmc::unit_e_point& z) override { return T(z); }
  double phi(stan::mcmc::unit_e_point& z) override { return this->V(z); }
  double dG_dt(stan::mcmc::unit_e_point& z, stan::callbacks::logger&) override {
    return 2 * T(z) - z.q.dot(z.g);
  }
  Eigen::VectorXd dtau_dq(stan::mcmc::unit_e_point&,
                          stan::callbacks::logger&) override {
    return Eigen::VectorXd::Zero(this->model_.num_params_r());
  }
  Eigen::VectorXd dtau_dp(stan::mcmc::unit_e_point& z) override { return z.p; }
  void advance_q(stan::mcmc::unit_e_point& z, double epsilon) {
    z.q.noalias() += epsilon * z.p;
  }
  Eigen::VectorXd dphi_dq(stan::mcmc::unit_e_point& z,
                          stan::callbacks::logger&) override {
    return z.g;
  }
  void sample_p(stan::mcmc::unit_e_point& z, BaseRNG& rng) override {
    boost::variate_generator<BaseRNG&, boost::normal_distribution<>>
        rand_unit_gaus(rng, boost::normal_distribution<>());
    for (int i = 0; i < z.p.size(); ++i) z.p(i) = rand_unit_gaus();
  }
};

template <class Model, class BaseRNG>
class diag_e_metric
    : public base_hamiltonian<Model, stan::mcmc::diag_e_point, BaseRNG> {
 public:
  explicit diag_e_metric(const Model& model)
      : base_hamiltonian<Model, stan::mcmc::diag_e_point, BaseRNG>(model) {}

  double T(stan::mcmc::diag_e_point& z) override {
    return 0.5 * z.p.dot(z.inv_e_metric_.cwiseProduct(z.p));
  }
  double tau(stan::mcmc::diag_e_point& z) override { return T(z); }
  double phi(stan::mcmc::diag_e_point& z) override { return this->V(z); }
  double dG_dt(stan::mcmc::diag_e_point& z, stan::callbacks::logger&) override {
    return 2 * T(z) - z.q.dot(z.g);
  }
  Eigen::VectorXd dtau_dq(stan::mcmc::diag_e_point&,
                          stan::callbacks::logger&) override {
    return Eigen::VectorXd::Zero(this->model_.num_params_r());
  }
  Eigen::VectorXd dtau_dp(stan::mcmc::diag_e_point& z) override {
    return z.inv_e_metric_.cwiseProduct(z.p);
  }
  void advance_q(stan::mcmc::diag_e_point& z, double epsilon) {
    z.q.noalias() += epsilon * z.inv_e_metric_.cwiseProduct(z.p);
  }
  Eigen::VectorXd dphi_dq(stan::mcmc::diag_e_point& z,
                          stan::callbacks::logger&) override {
    return z.g;
  }
  void sample_p(stan::mcmc::diag_e_point& z, BaseRNG& rng) override {
    boost::variate_generator<BaseRNG&, boost::normal_distribution<>>
        rand_diag_gaus(rng, boost::normal_distribution<>());
    for (int i = 0; i < z.p.size(); ++i)
      z.p(i) = rand_diag_gaus() / std::sqrt(z.inv_e_metric_(i));
  }
};

template <class Model, class BaseRNG>
class dense_e_metric
    : public base_hamiltonian<Model, stan::mcmc::dense_e_point, BaseRNG> {
 public:
  explicit dense_e_metric(const Model& model)
      : base_hamiltonian<Model, stan::mcmc::dense_e_point, BaseRNG>(model) {}

  double T(stan::mcmc::dense_e_point& z) override {
    return 0.5 * z.p.transpose() * z.inv_e_metric_ * z.p;
  }
  double tau(stan::mcmc::dense_e_point& z) override { return T(z); }
  double phi(stan::mcmc::dense_e_point& z) override { return this->V(z); }
  double dG_dt(stan::mcmc::dense_e_point& z,
               stan::callbacks::logger&) override {
    return 2 * T(z) - z.q.dot(z.g);
  }
  Eigen::VectorXd dtau_dq(stan::mcmc::dense_e_point&,
                          stan::callbacks::logger&) override {
    return Eigen::VectorXd::Zero(this->model_.num_params_r());
  }
  Eigen::VectorXd dtau_dp(stan::mcmc::dense_e_point& z) override {
    return z.inv_e_metric_ * z.p;
  }
  void advance_q(stan::mcmc::dense_e_point& z, double epsilon) {
    tmp_.noalias() = z.inv_e_metric_ * z.p;
    z.q.noalias() += epsilon * tmp_;
  }
  Eigen::VectorXd dphi_dq(stan::mcmc::dense_e_point& z,
                          stan::callbacks::logger&) override {
    return z.g;
  }
  void sample_p(stan::mcmc::dense_e_point& z, BaseRNG& rng) override {
    boost::variate_generator<BaseRNG&, boost::normal_distribution<>>
        rand_dense_gaus(rng, boost::normal_distribution<>());
    Eigen::VectorXd u(z.p.size());
    for (Eigen::Index i = 0; i < u.size(); ++i) u(i) = rand_dense_gaus();
    z.p = z.inv_e_metric_.llt().matrixU().solve(u);
  }

 private:
  Eigen::VectorXd tmp_;
};

// Allocation-free explicit leapfrog matching stan::mcmc::expl_leapfrog
// arithmetic without virtual dphi_dq/dtau_dp calls that return VectorXd by
// value.
template <class Hamiltonian>
class pure_expl_leapfrog : public stan::mcmc::base_leapfrog<Hamiltonian> {
 public:
  void begin_update_p(typename Hamiltonian::PointType& z, Hamiltonian&,
                      double epsilon, stan::callbacks::logger&) {
    z.p.noalias() -= epsilon * z.g;
  }

  void update_q(typename Hamiltonian::PointType& z, Hamiltonian& hamiltonian,
                double epsilon, stan::callbacks::logger& logger) {
    hamiltonian.advance_q(z, epsilon);
    hamiltonian.update_potential_gradient(z, logger);
  }

  void end_update_p(typename Hamiltonian::PointType& z, Hamiltonian&,
                    double epsilon, stan::callbacks::logger&) {
    z.p.noalias() -= epsilon * z.g;
  }
};

template <class Model, class BaseRNG>
class unit_e_nuts : public stan::mcmc::base_nuts<Model, unit_e_metric,
                                                 pure_expl_leapfrog, BaseRNG> {
 public:
  unit_e_nuts(const Model& model, BaseRNG& rng)
      : stan::mcmc::base_nuts<Model, unit_e_metric, pure_expl_leapfrog,
                              BaseRNG>(model, rng) {}
};

template <class Model, class BaseRNG>
class diag_e_nuts : public stan::mcmc::base_nuts<Model, diag_e_metric,
                                                 pure_expl_leapfrog, BaseRNG> {
 public:
  diag_e_nuts(const Model& model, BaseRNG& rng)
      : stan::mcmc::base_nuts<Model, diag_e_metric, pure_expl_leapfrog,
                              BaseRNG>(model, rng) {}
};

template <class Model, class BaseRNG>
class dense_e_nuts : public stan::mcmc::base_nuts<Model, dense_e_metric,
                                                  pure_expl_leapfrog, BaseRNG> {
 public:
  dense_e_nuts(const Model& model, BaseRNG& rng)
      : stan::mcmc::base_nuts<Model, dense_e_metric, pure_expl_leapfrog,
                              BaseRNG>(model, rng) {}
};

template <class Model, class BaseRNG>
class adapt_unit_e_nuts : public unit_e_nuts<Model, BaseRNG>,
                          public stan::mcmc::stepsize_adapter {
 public:
  adapt_unit_e_nuts(const Model& model, BaseRNG& rng)
      : unit_e_nuts<Model, BaseRNG>(model, rng) {}

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s =
        unit_e_nuts<Model, BaseRNG>::transition(init_sample, logger);
    if (this->adapt_flag_)
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());
    return s;
  }

  void disengage_adaptation() noexcept {
    stan::mcmc::base_adapter::disengage_adaptation();
    this->stepsize_adaptation_.complete_adaptation(this->nom_epsilon_);
  }
};

template <class Model, class BaseRNG>
class adapt_diag_e_nuts : public diag_e_nuts<Model, BaseRNG>,
                          public stan::mcmc::stepsize_var_adapter {
 public:
  adapt_diag_e_nuts(const Model& model, BaseRNG& rng)
      : diag_e_nuts<Model, BaseRNG>(model, rng),
        stan::mcmc::stepsize_var_adapter(model.num_params_r()) {}

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s =
        diag_e_nuts<Model, BaseRNG>::transition(init_sample, logger);
    if (this->adapt_flag_) {
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());
      bool update = this->var_adaptation_.learn_variance(this->z_.inv_e_metric_,
                                                         this->z_.q);
      if (update) {
        this->init_stepsize(logger);
        this->stepsize_adaptation_.set_mu(std::log(10 * this->nom_epsilon_));
        this->stepsize_adaptation_.restart();
      }
    }
    return s;
  }

  void disengage_adaptation() noexcept {
    stan::mcmc::base_adapter::disengage_adaptation();
    this->stepsize_adaptation_.complete_adaptation(this->nom_epsilon_);
  }
};

template <class Model, class BaseRNG>
class adapt_dense_e_nuts : public dense_e_nuts<Model, BaseRNG>,
                           public stan::mcmc::stepsize_covar_adapter {
 public:
  adapt_dense_e_nuts(const Model& model, BaseRNG& rng)
      : dense_e_nuts<Model, BaseRNG>(model, rng),
        stan::mcmc::stepsize_covar_adapter(model.num_params_r()) {}

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s =
        dense_e_nuts<Model, BaseRNG>::transition(init_sample, logger);
    if (this->adapt_flag_) {
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());
      bool update = this->covar_adaptation_.learn_covariance(
          this->z_.inv_e_metric_, this->z_.q);
      if (update) {
        this->init_stepsize(logger);
        this->stepsize_adaptation_.set_mu(std::log(10 * this->nom_epsilon_));
        this->stepsize_adaptation_.restart();
      }
    }
    return s;
  }

  void disengage_adaptation() noexcept {
    stan::mcmc::base_adapter::disengage_adaptation();
    this->stepsize_adaptation_.complete_adaptation(this->nom_epsilon_);
  }
};

}  // namespace pure_mcmc
}  // namespace stanli

#endif
