// Pure-double ADVI (meanfield and fullrank), matching Stan's
// stan/variational/advi.hpp and normal_{meanfield,fullrank}.hpp without
// pulling in stan/math.hpp or stan/model/gradient.hpp.
#ifndef STANLI_PURE_ADVI_HPP
#define STANLI_PURE_ADVI_HPP

#include "service_model.hpp"

#include <stanli/rejection.hpp>

#include <stan/callbacks/logger.hpp>
#include <stan/services/error_codes.hpp>
#include <stan/services/util/create_rng.hpp>
#include <stan/variational/print_progress.hpp>

#include <Eigen/Core>
#include <boost/circular_buffer.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {
namespace pure_advi {

constexpr double kLogTwoPi =
    1.8378770664093454835606594728112352797227949472756;

template <class RNG>
inline double std_normal_draw(RNG& rng) {
  boost::variate_generator<RNG&, boost::normal_distribution<>> norm_rng(
      rng, boost::normal_distribution<>(0.0, 1.0));
  return norm_rng();
}

inline void check_positive(const char* fn, const char* name, double v) {
  if (!(v > 0))
    throw std::domain_error(std::string(fn) + ": " + name + " is " +
                            std::to_string(v) +
                            ", but must be greater than 0!");
}

inline void check_size_match(const char* fn, Eigen::Index a, Eigen::Index b) {
  if (a != b)
    throw std::domain_error(std::string(fn) + ": size mismatch (" +
                            std::to_string(a) + " vs " + std::to_string(b) +
                            ")");
}

template <typename Derived>
inline void check_not_nan(const char* fn, const char* name,
                          const Eigen::MatrixBase<Derived>& m) {
  if (m.array().isNaN().any())
    throw std::domain_error(std::string(fn) + ": " + name + " contains NaN");
}

template <typename Derived>
inline void check_finite(const char* fn, const char* name,
                         const Eigen::MatrixBase<Derived>& m) {
  if (!m.array().isFinite().all())
    throw std::domain_error(std::string(fn) + ": " + name + " is not finite");
}

inline void check_finite_scalar(const char* fn, const char* name, double v) {
  if (!std::isfinite(v))
    throw std::domain_error(std::string(fn) + ": " + name + " is not finite");
}

inline void throw_max_drops(const char* fn, int n_drops) {
  throw std::domain_error(
      std::string(fn) +
      ": The number of dropped evaluations has reached its maximum amount (" +
      std::to_string(n_drops) +
      "). Your model may be either severely ill-conditioned or misspecified.");
}

struct QBufs {
  double* a;
  double* b;
  Eigen::Index na;
  Eigen::Index nb;
};

struct QConstBufs {
  const double* a;
  const double* b;
  Eigen::Index na;
  Eigen::Index nb;
};

class NormalMeanfield {
 public:
  explicit NormalMeanfield(size_t dim)
      : mu_(Eigen::VectorXd::Zero((Eigen::Index)dim)),
        omega_(Eigen::VectorXd::Zero((Eigen::Index)dim)),
        dim_((int)dim) {}

  explicit NormalMeanfield(const Eigen::VectorXd& cont)
      : mu_(cont),
        omega_(Eigen::VectorXd::Zero(cont.size())),
        dim_((int)cont.size()) {}

  NormalMeanfield(const Eigen::VectorXd& mu, const Eigen::VectorXd& omega)
      : mu_(mu), omega_(omega), dim_((int)mu.size()) {
    check_size_match("normal_meanfield", mu_.size(), omega_.size());
    check_not_nan("normal_meanfield", "Mean vector", mu_);
    check_not_nan("normal_meanfield", "Log std vector", omega_);
  }

  int dimension() const { return dim_; }
  const Eigen::VectorXd& mu() const { return mu_; }
  const Eigen::VectorXd& omega() const { return omega_; }
  const Eigen::VectorXd& mean() const { return mu_; }

  void set_mu(const Eigen::VectorXd& mu) {
    check_size_match("normal_meanfield::set_mu", mu.size(), dim_);
    check_not_nan("normal_meanfield::set_mu", "Input vector", mu);
    mu_ = mu;
  }
  void set_omega(const Eigen::VectorXd& omega) {
    check_size_match("normal_meanfield::set_omega", omega.size(), dim_);
    check_not_nan("normal_meanfield::set_omega", "Input vector", omega);
    omega_ = omega;
  }
  void set_to_zero() {
    mu_.setZero(dim_);
    omega_.setZero(dim_);
  }

  NormalMeanfield square() const {
    return NormalMeanfield(Eigen::VectorXd(mu_.array().square()),
                           Eigen::VectorXd(omega_.array().square()));
  }
  NormalMeanfield sqrt() const {
    return NormalMeanfield(Eigen::VectorXd(mu_.array().sqrt()),
                           Eigen::VectorXd(omega_.array().sqrt()));
  }

  NormalMeanfield(const NormalMeanfield&) = default;
  NormalMeanfield& operator=(const NormalMeanfield& rhs) {
    check_size_match("normal_meanfield::operator=", dim_, rhs.dim_);
    mu_ = rhs.mu_;
    omega_ = rhs.omega_;
    return *this;
  }
  NormalMeanfield& operator+=(const NormalMeanfield& rhs) {
    check_size_match("normal_meanfield::operator+=", dim_, rhs.dim_);
    mu_ += rhs.mu_;
    omega_ += rhs.omega_;
    return *this;
  }
  NormalMeanfield& operator/=(const NormalMeanfield& rhs) {
    check_size_match("normal_meanfield::operator/=", dim_, rhs.dim_);
    mu_.array() /= rhs.mu_.array();
    omega_.array() /= rhs.omega_.array();
    return *this;
  }
  NormalMeanfield& operator+=(double s) {
    mu_.array() += s;
    omega_.array() += s;
    return *this;
  }
  NormalMeanfield& operator*=(double s) {
    mu_ *= s;
    omega_ *= s;
    return *this;
  }

  double entropy() const {
    return 0.5 * static_cast<double>(dim_) * (1.0 + kLogTwoPi) + omega_.sum();
  }

  Eigen::VectorXd transform(const Eigen::VectorXd& eta) const {
    check_size_match("normal_meanfield::transform", dim_, eta.size());
    check_not_nan("normal_meanfield::transform", "Input vector", eta);
    return eta.array().cwiseProduct(omega_.array().exp()) + mu_.array();
  }

  double calc_log_g(const Eigen::VectorXd& eta) const {
    double log_g = 0.0;
    for (int d = 0; d < dim_; ++d) log_g += -0.5 * eta(d) * eta(d);
    return log_g;
  }

  void sample(stan::rng_t& rng, Eigen::VectorXd& eta) const {
    for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
    eta = transform(eta);
  }

  void sample_log_g(stan::rng_t& rng, Eigen::VectorXd& eta,
                    double& log_g) const {
    for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
    log_g = calc_log_g(eta);
    eta = transform(eta);
  }

  void calc_grad(NormalMeanfield& elbo_grad, detail::ServiceModel& m,
                 const Eigen::VectorXd& cont_params, int n_mc, stan::rng_t& rng,
                 stan::callbacks::logger&) const {
    static const char* fn = "normal_meanfield::calc_grad";
    check_size_match(fn, elbo_grad.dim_, dim_);
    check_size_match(fn, dim_, cont_params.size());

    Eigen::VectorXd mu_grad = Eigen::VectorXd::Zero(dim_);
    Eigen::VectorXd omega_grad = Eigen::VectorXd::Zero(dim_);
    double tmp_lp = 0.0;
    Eigen::VectorXd tmp_mu_grad = Eigen::VectorXd::Zero(dim_);
    Eigen::VectorXd eta = Eigen::VectorXd::Zero(dim_);
    Eigen::VectorXd zeta = Eigen::VectorXd::Zero(dim_);

    static const int n_retries = 10;
    for (int i = 0, n_drop = 0; i < n_mc;) {
      for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
      zeta = transform(eta);
      try {
        m.value_and_grad(zeta, tmp_lp, tmp_mu_grad);
        check_finite(fn, "Gradient of mu", tmp_mu_grad);
        mu_grad += tmp_mu_grad;
        omega_grad.array() += tmp_mu_grad.array().cwiseProduct(eta.array());
        ++i;
      } catch (const detail::Interrupted&) {
        throw;
      } catch (const std::exception& e) {
        if (ends_run(e)) throw;
        ++n_drop;
        if (n_drop >= n_retries * n_mc) throw_max_drops(fn, n_retries * n_mc);
      }
    }
    mu_grad /= static_cast<double>(n_mc);
    omega_grad /= static_cast<double>(n_mc);
    omega_grad.array() = omega_grad.array().cwiseProduct(omega_.array().exp());
    omega_grad.array() += 1.0;
    elbo_grad.set_mu(mu_grad);
    elbo_grad.set_omega(omega_grad);
  }

  QBufs mutable_buffers() {
    return {mu_.data(), omega_.data(), mu_.size(), omega_.size()};
  }
  QConstBufs const_buffers() const {
    return {mu_.data(), omega_.data(), mu_.size(), omega_.size()};
  }

 private:
  Eigen::VectorXd mu_;
  Eigen::VectorXd omega_;
  const int dim_;
};

inline NormalMeanfield operator+(NormalMeanfield lhs,
                                 const NormalMeanfield& rhs) {
  return lhs += rhs;
}
inline NormalMeanfield operator/(NormalMeanfield lhs,
                                 const NormalMeanfield& rhs) {
  return lhs /= rhs;
}
inline NormalMeanfield operator+(double s, NormalMeanfield rhs) {
  return rhs += s;
}
inline NormalMeanfield operator*(double s, NormalMeanfield rhs) {
  return rhs *= s;
}

class NormalFullrank {
 public:
  explicit NormalFullrank(size_t dim)
      : mu_(Eigen::VectorXd::Zero((Eigen::Index)dim)),
        L_chol_(Eigen::MatrixXd::Zero((Eigen::Index)dim, (Eigen::Index)dim)),
        dim_((int)dim) {}

  explicit NormalFullrank(const Eigen::VectorXd& cont)
      : mu_(cont),
        L_chol_(Eigen::MatrixXd::Identity(cont.size(), cont.size())),
        dim_((int)cont.size()) {}

  NormalFullrank(const Eigen::VectorXd& mu, const Eigen::MatrixXd& L)
      : mu_(mu), L_chol_(L), dim_((int)mu.size()) {
    validate_mean("normal_fullrank", mu_);
    validate_L("normal_fullrank", L_chol_);
  }

  int dimension() const { return dim_; }
  const Eigen::VectorXd& mu() const { return mu_; }
  const Eigen::MatrixXd& L_chol() const { return L_chol_; }
  const Eigen::VectorXd& mean() const { return mu_; }

  void set_mu(const Eigen::VectorXd& mu) {
    validate_mean("normal_fullrank::set_mu", mu);
    mu_ = mu;
  }
  void set_L_chol(const Eigen::MatrixXd& L) {
    validate_L("normal_fullrank::set_L_chol", L);
    L_chol_ = L;
  }
  void set_to_zero() {
    mu_.setZero(dim_);
    L_chol_.setZero(dim_, dim_);
  }

  NormalFullrank square() const {
    return NormalFullrank(Eigen::VectorXd(mu_.array().square()),
                          Eigen::MatrixXd(L_chol_.array().square()));
  }
  NormalFullrank sqrt() const {
    return NormalFullrank(Eigen::VectorXd(mu_.array().sqrt()),
                          Eigen::MatrixXd(L_chol_.array().sqrt()));
  }

  NormalFullrank(const NormalFullrank&) = default;
  NormalFullrank& operator=(const NormalFullrank& rhs) {
    check_size_match("normal_fullrank::operator=", dim_, rhs.dim_);
    mu_ = rhs.mu_;
    L_chol_ = rhs.L_chol_;
    return *this;
  }
  NormalFullrank& operator+=(const NormalFullrank& rhs) {
    check_size_match("normal_fullrank::operator+=", dim_, rhs.dim_);
    mu_ += rhs.mu_;
    L_chol_ += rhs.L_chol_;
    return *this;
  }
  NormalFullrank& operator/=(const NormalFullrank& rhs) {
    check_size_match("normal_fullrank::operator/=", dim_, rhs.dim_);
    mu_.array() /= rhs.mu_.array();
    L_chol_.array() /= rhs.L_chol_.array();
    return *this;
  }
  NormalFullrank& operator+=(double s) {
    mu_.array() += s;
    L_chol_.array() += s;
    return *this;
  }
  NormalFullrank& operator*=(double s) {
    mu_ *= s;
    L_chol_ *= s;
    return *this;
  }

  double entropy() const {
    static const double mult = 0.5 * (1.0 + kLogTwoPi);
    double result = mult * dim_;
    for (int d = 0; d < dim_; ++d) {
      double tmp = std::fabs(L_chol_(d, d));
      if (tmp != 0.0) result += std::log(tmp);
    }
    return result;
  }

  Eigen::VectorXd transform(const Eigen::VectorXd& eta) const {
    check_size_match("normal_fullrank::transform", eta.size(), dim_);
    check_not_nan("normal_fullrank::transform", "Input vector", eta);
    return (L_chol_ * eta) + mu_;
  }

  double calc_log_g(const Eigen::VectorXd& eta) const {
    double log_g = 0.0;
    for (int d = 0; d < dim_; ++d) log_g += -0.5 * eta(d) * eta(d);
    return log_g;
  }

  void sample(stan::rng_t& rng, Eigen::VectorXd& eta) const {
    for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
    eta = transform(eta);
  }

  void sample_log_g(stan::rng_t& rng, Eigen::VectorXd& eta,
                    double& log_g) const {
    for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
    log_g = calc_log_g(eta);
    eta = transform(eta);
  }

  void calc_grad(NormalFullrank& elbo_grad, detail::ServiceModel& m,
                 const Eigen::VectorXd& cont_params, int n_mc, stan::rng_t& rng,
                 stan::callbacks::logger&) const {
    static const char* fn = "normal_fullrank::calc_grad";
    check_size_match(fn, elbo_grad.dim_, dim_);
    check_size_match(fn, dim_, cont_params.size());

    Eigen::VectorXd mu_grad = Eigen::VectorXd::Zero(dim_);
    Eigen::MatrixXd L_grad = Eigen::MatrixXd::Zero(dim_, dim_);
    double tmp_lp = 0.0;
    Eigen::VectorXd tmp_mu_grad = Eigen::VectorXd::Zero(dim_);
    Eigen::VectorXd eta = Eigen::VectorXd::Zero(dim_);
    Eigen::VectorXd zeta = Eigen::VectorXd::Zero(dim_);

    static const int n_retries = 10;
    for (int i = 0, n_drop = 0; i < n_mc;) {
      for (int d = 0; d < dim_; ++d) eta(d) = std_normal_draw(rng);
      zeta = transform(eta);
      try {
        m.value_and_grad(zeta, tmp_lp, tmp_mu_grad);
        check_finite(fn, "Gradient of mu", tmp_mu_grad);
        mu_grad += tmp_mu_grad;
        for (int ii = 0; ii < dim_; ++ii)
          for (int jj = 0; jj <= ii; ++jj)
            L_grad(ii, jj) += tmp_mu_grad(ii) * eta(jj);
        ++i;
      } catch (const detail::Interrupted&) {
        throw;
      } catch (const std::exception& e) {
        if (ends_run(e)) throw;
        ++n_drop;
        if (n_drop >= n_retries * n_mc) throw_max_drops(fn, n_retries * n_mc);
      }
    }
    mu_grad /= static_cast<double>(n_mc);
    L_grad /= static_cast<double>(n_mc);
    L_grad.diagonal().array() += L_chol_.diagonal().array().inverse();
    elbo_grad.set_mu(mu_grad);
    elbo_grad.set_L_chol(L_grad);
  }

  QBufs mutable_buffers() {
    return {mu_.data(), L_chol_.data(), mu_.size(), L_chol_.size()};
  }
  QConstBufs const_buffers() const {
    return {mu_.data(), L_chol_.data(), mu_.size(), L_chol_.size()};
  }

 private:
  void validate_mean(const char* fn, const Eigen::VectorXd& mu) {
    check_not_nan(fn, "Mean vector", mu);
    check_size_match(fn, mu.size(), dim_);
  }
  void validate_L(const char* fn, const Eigen::MatrixXd& L) {
    check_size_match(fn, L.rows(), L.cols());
    check_size_match(fn, dim_, L.rows());
    check_not_nan(fn, "Cholesky factor", L);
  }

  Eigen::VectorXd mu_;
  Eigen::MatrixXd L_chol_;
  const int dim_;
};

inline NormalFullrank operator+(NormalFullrank lhs, const NormalFullrank& rhs) {
  return lhs += rhs;
}
inline NormalFullrank operator/(NormalFullrank lhs, const NormalFullrank& rhs) {
  return lhs /= rhs;
}
inline NormalFullrank operator+(double s, NormalFullrank rhs) {
  return rhs += s;
}
inline NormalFullrank operator*(double s, NormalFullrank rhs) {
  return rhs *= s;
}

// Non-templated ADVI driver operating through plain function pointers so
// NormalMeanfield and NormalFullrank share one compiled copy of calc_ELBO,
// adapt_eta, stochastic_gradient_ascent, and run.
struct QOps {
  int (*dimension)(const void* q);
  double (*entropy)(const void* q);
  const Eigen::VectorXd& (*mean)(const void* q);
  void (*sample)(const void* q, stan::rng_t& rng, Eigen::VectorXd& eta);
  void (*sample_log_g)(const void* q, stan::rng_t& rng, Eigen::VectorXd& eta,
                       double& log_g);
  void (*calc_grad)(const void* q, void* elbo_grad, detail::ServiceModel& m,
                    const Eigen::VectorXd& cont_params, int n_mc,
                    stan::rng_t& rng, stan::callbacks::logger& logger);
  void* (*make_zero)(size_t dim);
  void* (*make_from_cont)(const Eigen::VectorXd& cont);
  void (*destroy)(void* q);
  void (*reset_from_cont)(void* q, const Eigen::VectorXd& cont);
  void (*set_to_zero)(void* q);
  QBufs (*mutable_buffers)(void* q);
  QConstBufs (*const_buffers)(const void* q);
};

template <class Q>
struct QOpsFor {
  static int dimension(const void* q) {
    return static_cast<const Q*>(q)->dimension();
  }
  static double entropy(const void* q) {
    return static_cast<const Q*>(q)->entropy();
  }
  static const Eigen::VectorXd& mean(const void* q) {
    return static_cast<const Q*>(q)->mean();
  }
  static void sample(const void* q, stan::rng_t& rng, Eigen::VectorXd& eta) {
    static_cast<const Q*>(q)->sample(rng, eta);
  }
  static void sample_log_g(const void* q, stan::rng_t& rng,
                           Eigen::VectorXd& eta, double& log_g) {
    static_cast<const Q*>(q)->sample_log_g(rng, eta, log_g);
  }
  static void calc_grad(const void* q, void* elbo_grad, detail::ServiceModel& m,
                        const Eigen::VectorXd& cont_params, int n_mc,
                        stan::rng_t& rng, stan::callbacks::logger& logger) {
    static_cast<const Q*>(q)->calc_grad(*static_cast<Q*>(elbo_grad), m,
                                        cont_params, n_mc, rng, logger);
  }
  static void* make_zero(size_t dim) { return new Q(dim); }
  static void* make_from_cont(const Eigen::VectorXd& cont) {
    return new Q(cont);
  }
  static void destroy(void* q) { delete static_cast<Q*>(q); }
  static void reset_from_cont(void* q, const Eigen::VectorXd& cont) {
    *static_cast<Q*>(q) = Q(cont);
  }
  static void set_to_zero(void* q) { static_cast<Q*>(q)->set_to_zero(); }
  static QBufs mutable_buffers(void* q) {
    return static_cast<Q*>(q)->mutable_buffers();
  }
  static QConstBufs const_buffers(const void* q) {
    return static_cast<const Q*>(q)->const_buffers();
  }
  static constexpr QOps table = {
      &dimension,     &entropy,         &mean,        &sample,
      &sample_log_g,  &calc_grad,       &make_zero,   &make_from_cont,
      &destroy,       &reset_from_cont, &set_to_zero, &mutable_buffers,
      &const_buffers,
  };
};

class AdviRunner {
 public:
  AdviRunner(detail::ServiceModel& m, Eigen::VectorXd& cont_params,
             stan::rng_t& rng, int n_mc_grad, int n_mc_elbo, int eval_elbo,
             int n_output, const QOps& ops)
      : model_(m),
        cont_params_(cont_params),
        rng_(rng),
        n_mc_grad_(n_mc_grad),
        n_mc_elbo_(n_mc_elbo),
        eval_elbo_(eval_elbo),
        n_output_(n_output),
        ops_(ops) {
    check_positive("advi", "Number of Monte Carlo samples for gradients",
                   n_mc_grad_);
    check_positive("advi", "Number of Monte Carlo samples for ELBO",
                   n_mc_elbo_);
    check_positive("advi", "Evaluate ELBO at every eval_elbo iteration",
                   eval_elbo_);
    check_positive("advi", "Number of posterior samples for output", n_output_);
  }

  double calc_ELBO(const void* q, stan::callbacks::logger&) const {
    static const char* fn = "advi::calc_ELBO";
    double elbo = 0.0;
    Eigen::VectorXd zeta(ops_.dimension(q));
    int n_dropped = 0;
    for (int i = 0; i < n_mc_elbo_;) {
      ops_.sample(q, rng_, zeta);
      try {
        const double lp = model_.log_prob_value(zeta);
        check_finite_scalar(fn, "log_prob", lp);
        elbo += lp;
        ++i;
      } catch (const std::domain_error&) {
        ++n_dropped;
        if (n_dropped >= n_mc_elbo_) throw_max_drops(fn, n_mc_elbo_);
      }
    }
    elbo /= n_mc_elbo_;
    elbo += ops_.entropy(q);
    return elbo;
  }

  double adapt_eta(void* q, int adapt_iters,
                   stan::callbacks::logger& logger) const {
    static const char* fn = "advi::adapt_eta";
    check_positive(fn, "Number of adaptation iterations", adapt_iters);
    logger.info("Begin eta adaptation.");

    const int n_seq = 5;
    const double eta_seq[n_seq] = {100, 10, 1, 0.1, 0.01};

    double elbo = -std::numeric_limits<double>::max();
    double elbo_best = -std::numeric_limits<double>::max();
    double elbo_init;
    try {
      elbo_init = calc_ELBO(q, logger);
    } catch (const std::domain_error&) {
      throw std::domain_error(
          "advi::adapt_eta: Cannot compute ELBO using the initial variational "
          "distribution. Your model may be either severely ill-conditioned or "
          "misspecified.");
    }

    ScopedQ elbo_grad(ops_, ops_.make_zero(model_.num_params_r()));
    ScopedQ history_grad_sq(ops_, ops_.make_zero(model_.num_params_r()));
    const double tau = 1.0, pre = 0.9, post = 0.1;
    double eta_best = 0.0;
    bool keep_tuning = true;
    int idx = 0;
    while (keep_tuning) {
      const double eta = eta_seq[idx];
      for (int it = 1; it <= adapt_iters; ++it) {
        stan::variational::print_progress(idx * adapt_iters + it, 0,
                                          adapt_iters * n_seq, adapt_iters,
                                          true, "", "", logger);
        try {
          ops_.calc_grad(q, elbo_grad.p, model_, cont_params_, n_mc_grad_, rng_,
                         logger);
        } catch (const std::domain_error&) {
          ops_.set_to_zero(elbo_grad.p);
        }
        adagrad_step(q, elbo_grad.p, history_grad_sq.p, it, eta, tau, pre,
                     post);
      }
      try {
        elbo = calc_ELBO(q, logger);
      } catch (const std::domain_error&) {
        elbo = -std::numeric_limits<double>::max();
      }
      if (elbo < elbo_best && elbo_best > elbo_init) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "Success! Found best value [eta = %g]%s",
                      eta_best,
                      idx < n_seq - 1 ? " earlier than expected." : ".");
        logger.info(buf);
        logger.info("");
        keep_tuning = false;
      } else {
        if (idx < n_seq - 1) {
          elbo_best = elbo;
          eta_best = eta;
        } else if (elbo > elbo_init) {
          char buf[128];
          std::snprintf(buf, sizeof buf,
                        "Success! Found best value [eta = %g].", eta_best);
          logger.info(buf);
          logger.info("");
          eta_best = eta;
          keep_tuning = false;
        } else {
          throw std::domain_error(
              "advi::adapt_eta: All proposed step-sizes failed. Your model "
              "may be either severely ill-conditioned or misspecified.");
        }
        ops_.set_to_zero(history_grad_sq.p);
      }
      ++idx;
      ops_.reset_from_cont(q, cont_params_);
    }
    return eta_best;
  }

  void stochastic_gradient_ascent(void* q, double eta, double tol_rel_obj,
                                  int max_iters,
                                  stan::callbacks::logger& logger) const {
    static const char* fn = "advi::stochastic_gradient_ascent";
    check_positive(fn, "Eta stepsize", eta);
    check_positive(fn, "Relative objective function tolerance", tol_rel_obj);
    check_positive(fn, "Maximum iterations", max_iters);

    ScopedQ elbo_grad(ops_, ops_.make_zero(model_.num_params_r()));
    ScopedQ history_grad_sq(ops_, ops_.make_zero(model_.num_params_r()));
    const double tau = 1.0, pre = 0.9, post = 0.1;

    double elbo = 0.0;
    double elbo_best = -std::numeric_limits<double>::max();
    double elbo_prev = -std::numeric_limits<double>::max();
    const int cb_size =
        static_cast<int>(std::max(0.1 * max_iters / eval_elbo_, 2.0));
    boost::circular_buffer<double> elbo_diff(cb_size);

    logger.info("Begin stochastic gradient ascent.");
    logger.info(
        "  iter             ELBO   delta_ELBO_mean   delta_ELBO_med   notes ");

    bool keep_going = true;
    for (int it = 1; keep_going; ++it) {
      ops_.calc_grad(q, elbo_grad.p, model_, cont_params_, n_mc_grad_, rng_,
                     logger);
      adagrad_step(q, elbo_grad.p, history_grad_sq.p, it, eta, tau, pre, post);

      if (it % eval_elbo_ == 0) {
        elbo_prev = elbo;
        elbo = calc_ELBO(q, logger);
        if (elbo > elbo_best) elbo_best = elbo;
        const double delta = rel_difference(elbo, elbo_prev);
        elbo_diff.push_back(delta);
        const double delta_ave =
            std::accumulate(elbo_diff.begin(), elbo_diff.end(), 0.0) /
            static_cast<double>(elbo_diff.size());
        const double delta_med = circ_buff_median(elbo_diff);
        char buf[256];
        int pos =
            std::snprintf(buf, sizeof buf, "  %4d  %15.3f  %16.3f  %15.3f", it,
                          elbo, delta_ave, delta_med);
        if (pos < 0) pos = 0;
        auto append = [&](const char* s) {
          if (static_cast<size_t>(pos) < sizeof buf) {
            const int n = std::snprintf(
                buf + pos, sizeof buf - static_cast<size_t>(pos), "%s", s);
            if (n > 0) pos += n;
          }
        };
        if (delta_ave < tol_rel_obj) {
          append("   MEAN ELBO CONVERGED");
          keep_going = false;
        }
        if (delta_med < tol_rel_obj) {
          append("   MEDIAN ELBO CONVERGED");
          keep_going = false;
        }
        if (it > 10 * eval_elbo_ && (delta_med > 0.5 || delta_ave > 0.5))
          append("   MAY BE DIVERGING... INSPECT ELBO");
        logger.info(buf);
        if (!keep_going && rel_difference(elbo, elbo_best) > 0.05) {
          logger.info(
              "Informational Message: The ELBO at a previous "
              "iteration is larger than the ELBO upon "
              "convergence!");
          logger.info(
              "This variational approximation may not "
              "have converged to a good optimum.");
        }
      }
      if (it == max_iters) {
        logger.info(
            "Informational Message: The maximum number of "
            "iterations is reached! The algorithm may not have "
            "converged.");
        logger.info(
            "This variational approximation is not "
            "guaranteed to be meaningful.");
        keep_going = false;
      }
    }
  }

  int run(double eta, bool adapt_engaged, int adapt_iters, double tol_rel_obj,
          int max_iters, stan::callbacks::logger& logger,
          detail::RowCollector& rows) const {
    ScopedQ q(ops_, ops_.make_from_cont(cont_params_));
    if (adapt_engaged) eta = adapt_eta(q.p, adapt_iters, logger);
    stochastic_gradient_ascent(q.p, eta, tol_rel_obj, max_iters, logger);

    const size_t ncols = model_.n_columns();
    rows.set_columns(ncols);
    std::vector<double> values(ncols, 0.0);

    cont_params_ = ops_.mean(q.p);
    model_.write_row(rng_, cont_params_.data(), values.data(), true);
    const double zero_lead[3] = {0.0, 0.0, 0.0};
    rows.push(zero_lead, values.data(), ncols);

    logger.info("");
    char buf[128];
    std::snprintf(buf, sizeof buf,
                  "Drawing a sample of size %d from the approximate "
                  "posterior... ",
                  n_output_);
    logger.info(buf);
    for (int n = 0; n < n_output_; ++n) {
      double log_g = 0.0;
      ops_.sample_log_g(q.p, rng_, cont_params_, log_g);
      model_.write_row(rng_, cont_params_.data(), values.data(), true);
      const double log_p = model_.log_prob_value(cont_params_);
      const double lead[3] = {0.0, log_p, log_g};
      rows.push(lead, values.data(), ncols);
    }
    logger.info("COMPLETED.");
    return stan::services::error_codes::OK;
  }

 private:
  struct ScopedQ {
    const QOps& ops;
    void* p;
    ScopedQ(const QOps& o, void* ptr) : ops(o), p(ptr) {}
    ~ScopedQ() { ops.destroy(p); }
    ScopedQ(const ScopedQ&) = delete;
    ScopedQ& operator=(const ScopedQ&) = delete;
  };
  void adagrad_step(void* q, const void* elbo_grad, void* history_grad_sq,
                    int it, double eta, double tau, double pre,
                    double post) const {
    const QBufs qb = ops_.mutable_buffers(q);
    const QConstBufs gb = ops_.const_buffers(elbo_grad);
    const QBufs hb = ops_.mutable_buffers(history_grad_sq);
    check_size_match("advi::adagrad_step", qb.na, gb.na);
    check_size_match("advi::adagrad_step", qb.na, hb.na);
    check_size_match("advi::adagrad_step", qb.nb, gb.nb);
    check_size_match("advi::adagrad_step", qb.nb, hb.nb);
    const double eta_scaled = eta / std::sqrt(static_cast<double>(it));
    adagrad_update_buf(qb.a, gb.a, hb.a, qb.na, it, eta_scaled, tau, pre, post);
    adagrad_update_buf(qb.b, gb.b, hb.b, qb.nb, it, eta_scaled, tau, pre, post);
  }
  static void adagrad_update_buf(double* q, const double* g, double* h,
                                 Eigen::Index n, int it, double eta_scaled,
                                 double tau, double pre, double post) {
    if (it == 1) {
      for (Eigen::Index i = 0; i < n; ++i) {
        const double gi = g[i];
        const double hi = h[i] + gi * gi;
        h[i] = hi;
        q[i] += (eta_scaled * gi) / (tau + std::sqrt(hi));
      }
    } else {
      for (Eigen::Index i = 0; i < n; ++i) {
        const double gi = g[i];
        const double hi = pre * h[i] + post * (gi * gi);
        h[i] = hi;
        q[i] += (eta_scaled * gi) / (tau + std::sqrt(hi));
      }
    }
  }
  static double circ_buff_median(const boost::circular_buffer<double>& cb) {
    std::vector<double> v(cb.begin(), cb.end());
    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)n, v.end());
    return v[n];
  }
  static double rel_difference(double prev, double curr) {
    return std::fabs((curr - prev) / prev);
  }

  detail::ServiceModel& model_;
  Eigen::VectorXd& cont_params_;
  stan::rng_t& rng_;
  int n_mc_grad_;
  int n_mc_elbo_;
  int eval_elbo_;
  int n_output_;
  const QOps& ops_;
};

template <class Q>
class Advi {
 public:
  Advi(detail::ServiceModel& m, Eigen::VectorXd& cont_params, stan::rng_t& rng,
       int n_mc_grad, int n_mc_elbo, int eval_elbo, int n_output)
      : runner_(m, cont_params, rng, n_mc_grad, n_mc_elbo, eval_elbo, n_output,
                QOpsFor<Q>::table) {}

  double calc_ELBO(const Q& q, stan::callbacks::logger& logger) const {
    return runner_.calc_ELBO(&q, logger);
  }
  double adapt_eta(Q& q, int adapt_iters,
                   stan::callbacks::logger& logger) const {
    return runner_.adapt_eta(&q, adapt_iters, logger);
  }
  void stochastic_gradient_ascent(Q& q, double eta, double tol_rel_obj,
                                  int max_iters,
                                  stan::callbacks::logger& logger) const {
    runner_.stochastic_gradient_ascent(&q, eta, tol_rel_obj, max_iters, logger);
  }
  int run(double eta, bool adapt_engaged, int adapt_iters, double tol_rel_obj,
          int max_iters, stan::callbacks::logger& logger,
          detail::RowCollector& rows) const {
    return runner_.run(eta, adapt_engaged, adapt_iters, tol_rel_obj, max_iters,
                       logger, rows);
  }

 private:
  AdviRunner runner_;
};

}  // namespace pure_advi
}  // namespace stanli

#endif
