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

#include <stanli/eigen_instances.hpp>  // first: see the header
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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

template <typename Model, typename Point, typename BaseRNG>
class base_hamiltonian {
 public:
  explicit base_hamiltonian(const Model& model) : model_(model) {}
  ~base_hamiltonian() = default;

  using PointType = Point;

  virtual double T(Point& z) = 0;
  double V(Point& z) { return z.V; }
  virtual double tau(Point& z) { return T(z); }
  virtual double phi(Point& z) { return V(z); }
  double H(Point& z) { return T(z) + V(z); }

  virtual double dG_dt(Point& z, stan::callbacks::logger&) {
    return 2 * T(z) - z.q.dot(z.g);
  }
  virtual Eigen::VectorXd dtau_dq(Point&, stan::callbacks::logger&) {
    return Eigen::VectorXd::Zero(model_.num_params_r());
  }
  virtual Eigen::VectorXd dtau_dp(Point& z) = 0;
  virtual Eigen::VectorXd dphi_dq(Point& z, stan::callbacks::logger&) {
    return z.g;
  }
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

template <class BaseRNG, class Fn>
inline void fill_std_normal(BaseRNG& rng, Eigen::Index n, Fn&& assign) {
  boost::variate_generator<BaseRNG&, boost::normal_distribution<>> draw(
      rng, boost::normal_distribution<>());
  for (Eigen::Index i = 0; i < n; ++i) assign(i, draw());
}

template <class Model, class BaseRNG>
class unit_e_metric
    : public base_hamiltonian<Model, stan::mcmc::unit_e_point, BaseRNG> {
 public:
  explicit unit_e_metric(const Model& model)
      : base_hamiltonian<Model, stan::mcmc::unit_e_point, BaseRNG>(model) {}

  double T(stan::mcmc::unit_e_point& z) override {
    return 0.5 * z.p.squaredNorm();
  }
  Eigen::VectorXd dtau_dp(stan::mcmc::unit_e_point& z) override { return z.p; }
  void dtau_dp_into(stan::mcmc::unit_e_point& z, Eigen::VectorXd& out) const {
    out.noalias() = z.p;
  }
  void advance_q(stan::mcmc::unit_e_point& z, double epsilon) {
    z.q.noalias() += epsilon * z.p;
  }
  void sample_p(stan::mcmc::unit_e_point& z, BaseRNG& rng) override {
    fill_std_normal(rng, z.p.size(),
                    [&](Eigen::Index i, double v) { z.p(i) = v; });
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
  Eigen::VectorXd dtau_dp(stan::mcmc::diag_e_point& z) override {
    return z.inv_e_metric_.cwiseProduct(z.p);
  }
  void dtau_dp_into(stan::mcmc::diag_e_point& z, Eigen::VectorXd& out) const {
    out.noalias() = z.inv_e_metric_.cwiseProduct(z.p);
  }
  void advance_q(stan::mcmc::diag_e_point& z, double epsilon) {
    z.q.noalias() += epsilon * z.inv_e_metric_.cwiseProduct(z.p);
  }
  void sample_p(stan::mcmc::diag_e_point& z, BaseRNG& rng) override {
    fill_std_normal(rng, z.p.size(), [&](Eigen::Index i, double v) {
      z.p(i) = v / std::sqrt(z.inv_e_metric_(i));
    });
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
  Eigen::VectorXd dtau_dp(stan::mcmc::dense_e_point& z) override {
    Eigen::VectorXd out;
    dtau_dp_into(z, out);
    return out;
  }
  void dtau_dp_into(stan::mcmc::dense_e_point& z, Eigen::VectorXd& out) const {
    const Eigen::Index m = z.inv_e_metric_.rows();
    out.resize(m);
    stanli::eigen_dgemm_into(out.data(), m, 1, z.inv_e_metric_.cols(),
                             z.inv_e_metric_.data(), m, false, z.p.data(),
                             z.p.size(), false, 1.0, 0.0);
  }
  void advance_q(stan::mcmc::dense_e_point& z, double epsilon) {
    dtau_dp_into(z, tmp_);
    z.q.noalias() += epsilon * tmp_;
  }
  void sample_p(stan::mcmc::dense_e_point& z, BaseRNG& rng) override {
    if (u_.size() != z.p.size()) u_.resize(z.p.size());
    fill_std_normal(rng, u_.size(),
                    [&](Eigen::Index i, double v) { u_(i) = v; });
    z.p = z.inv_e_metric_.llt().matrixU().solve(u_);
  }

 private:
  Eigen::VectorXd tmp_;
  Eigen::VectorXd u_;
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

// Non-template NUTS tree arena shared by unit_e_nuts, diag_e_nuts, and
// dense_e_nuts so ensure_scratch_, build_tree_arena_, and transition are
// compiled once rather than per metric type.
struct NutsArenaOps {
  void (*sample_stepsize)(void*);
  void (*sample_p)(void*);
  void (*init)(void*, stan::callbacks::logger&);
  double (*H)(void*);
  void (*evolve)(void*, double, stan::callbacks::logger&);
  void (*dtau_dp_into)(void*, Eigen::VectorXd&);
  double (*rand_uniform)(void*);
  bool (*compute_criterion)(void*, Eigen::VectorXd&, Eigen::VectorXd&,
                            Eigen::VectorXd&);
};

struct NutsArenaCore {
  struct LevelScratch {
    stan::mcmc::ps_point z_propose_final;
    Eigen::VectorXd p_init_end;
    Eigen::VectorXd p_sharp_init_end;
    Eigen::VectorXd rho_init;
    Eigen::VectorXd p_final_beg;
    Eigen::VectorXd p_sharp_final_beg;
    Eigen::VectorXd rho_final;
    Eigen::VectorXd rho_subtree;

    explicit LevelScratch(Eigen::Index n)
        : z_propose_final(n),
          p_init_end(n),
          p_sharp_init_end(n),
          rho_init(n),
          p_final_beg(n),
          p_sharp_final_beg(n),
          rho_final(n),
          rho_subtree(n) {}
  };

  static void copy_ps_point_(stan::mcmc::ps_point& dst,
                             const stan::mcmc::ps_point& src) {
    if (dst.q.size() != src.q.size()) dst.q.resize(src.q.size());
    if (dst.p.size() != src.p.size()) dst.p.resize(src.p.size());
    if (dst.g.size() != src.g.size()) dst.g.resize(src.g.size());
    dst.q.noalias() = src.q;
    dst.p.noalias() = src.p;
    dst.g.noalias() = src.g;
    dst.V = src.V;
  }

  static void resize_ps_point_(stan::mcmc::ps_point& pt, Eigen::Index n) {
    pt.q.resize(n);
    pt.p.resize(n);
    pt.g.resize(n);
    pt.V = 0;
  }

  static void maybe_replace_(void* self, const NutsArenaOps& ops,
                             stan::mcmc::ps_point& dst,
                             const stan::mcmc::ps_point& src, double lsw_cand,
                             double lsw_ref) {
    if (lsw_cand > lsw_ref ||
        ops.rand_uniform(self) < std::exp(lsw_cand - lsw_ref))
      copy_ps_point_(dst, src);
  }

  void ensure_scratch_(Eigen::Index n, int max_depth) {
    const int need_levels = std::max(max_depth, 0);
    if (n != scratch_n_) {
      for (auto* pt : {&z_fwd_, &z_bck_, &z_sample_, &z_propose_})
        resize_ps_point_(*pt, n);
      for (auto* v :
           {&p_fwd_fwd_, &p_sharp_fwd_fwd_, &p_fwd_bck_, &p_sharp_fwd_bck_,
            &p_bck_fwd_, &p_sharp_bck_fwd_, &p_bck_bck_, &p_sharp_bck_bck_,
            &rho_, &rho_fwd_, &rho_bck_, &rho_extended_})
        v->resize(n);
      levels_.clear();
      scratch_n_ = n;
      scratch_max_depth_ = 0;
    }
    if (need_levels > scratch_max_depth_) {
      levels_.reserve(static_cast<size_t>(need_levels));
      while (static_cast<int>(levels_.size()) < need_levels)
        levels_.emplace_back(n);
      scratch_max_depth_ = need_levels;
    }
  }

  bool build_tree_arena_(void* self, const NutsArenaOps& ops,
                         stan::mcmc::ps_point& z, double epsilon,
                         double max_deltaH, bool& divergent, int depth,
                         stan::mcmc::ps_point& z_propose,
                         Eigen::VectorXd& p_sharp_beg,
                         Eigen::VectorXd& p_sharp_end, Eigen::VectorXd& rho,
                         Eigen::VectorXd& p_beg, Eigen::VectorXd& p_end,
                         double H0, double sign, int& n_leapfrog,
                         double& log_sum_weight, double& sum_metro_prob,
                         stan::callbacks::logger& logger) {
    if (depth == 0) {
      ops.evolve(self, sign * epsilon, logger);
      ++n_leapfrog;

      double h = ops.H(self);
      if (std::isnan(h)) h = std::numeric_limits<double>::infinity();

      if ((h - H0) > max_deltaH) divergent = true;

      log_sum_weight = stan::math::log_sum_exp(log_sum_weight, H0 - h);

      if (H0 - h > 0)
        sum_metro_prob += 1;
      else
        sum_metro_prob += std::exp(H0 - h);

      copy_ps_point_(z_propose, z);

      ops.dtau_dp_into(self, p_sharp_beg);
      p_sharp_end.noalias() = p_sharp_beg;

      rho.noalias() += z.p;
      p_beg.noalias() = z.p;
      p_end.noalias() = p_beg;

      return !divergent;
    }

    LevelScratch& ls = levels_[static_cast<size_t>(depth - 1)];

    double log_sum_weight_init = -std::numeric_limits<double>::infinity();
    ls.rho_init.setZero();

    bool valid_init = build_tree_arena_(
        self, ops, z, epsilon, max_deltaH, divergent, depth - 1, z_propose,
        p_sharp_beg, ls.p_sharp_init_end, ls.rho_init, p_beg, ls.p_init_end, H0,
        sign, n_leapfrog, log_sum_weight_init, sum_metro_prob, logger);

    if (!valid_init) return false;

    double log_sum_weight_final = -std::numeric_limits<double>::infinity();
    ls.rho_final.setZero();

    bool valid_final = build_tree_arena_(
        self, ops, z, epsilon, max_deltaH, divergent, depth - 1,
        ls.z_propose_final, ls.p_sharp_final_beg, p_sharp_end, ls.rho_final,
        ls.p_final_beg, p_end, H0, sign, n_leapfrog, log_sum_weight_final,
        sum_metro_prob, logger);

    if (!valid_final) return false;

    double log_sum_weight_subtree =
        stan::math::log_sum_exp(log_sum_weight_init, log_sum_weight_final);
    log_sum_weight =
        stan::math::log_sum_exp(log_sum_weight, log_sum_weight_subtree);

    maybe_replace_(self, ops, z_propose, ls.z_propose_final,
                   log_sum_weight_final, log_sum_weight_subtree);

    ls.rho_subtree.noalias() = ls.rho_init + ls.rho_final;
    rho.noalias() += ls.rho_subtree;

    bool persist_criterion =
        ops.compute_criterion(self, p_sharp_beg, p_sharp_end, ls.rho_subtree);

    ls.rho_subtree.noalias() = ls.rho_init + ls.p_final_beg;
    persist_criterion &= ops.compute_criterion(
        self, p_sharp_beg, ls.p_sharp_final_beg, ls.rho_subtree);

    ls.rho_subtree.noalias() = ls.rho_final + ls.p_init_end;
    persist_criterion &= ops.compute_criterion(self, ls.p_sharp_init_end,
                                               p_sharp_end, ls.rho_subtree);

    return persist_criterion;
  }

  stan::mcmc::sample transition(void* self, const NutsArenaOps& ops,
                                stan::mcmc::ps_point& z, double& epsilon,
                                int& depth, int max_depth, double max_deltaH,
                                bool& divergent, int& n_leapfrog_out,
                                double& energy_out,
                                stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    const Eigen::VectorXd& init_q = init_sample.cont_params();
    const Eigen::Index n = init_q.size();
    ensure_scratch_(n, max_depth);

    ops.sample_stepsize(self);

    const bool can_reuse_vg =
        cached_vg_valid_ && std::isfinite(z.V) && z.q.size() == n &&
        z.g.size() == n &&
        (n == 0 || std::memcmp(z.q.data(), init_q.data(),
                               static_cast<size_t>(n) * sizeof(double)) == 0);
    if (!can_reuse_vg) z.q = init_q;

    ops.sample_p(self);
    if (!can_reuse_vg) ops.init(self, logger);

    for (auto* pt : {&z_fwd_, &z_bck_, &z_sample_, &z_propose_})
      copy_ps_point_(*pt, z);
    ops.dtau_dp_into(self, p_sharp_fwd_fwd_);
    for (auto* p : {&p_fwd_fwd_, &p_fwd_bck_, &p_bck_fwd_, &p_bck_bck_, &rho_})
      p->noalias() = z.p;
    for (auto* p : {&p_sharp_fwd_bck_, &p_sharp_bck_fwd_, &p_sharp_bck_bck_})
      p->noalias() = p_sharp_fwd_fwd_;

    double log_sum_weight = 0;
    double H0 = ops.H(self);
    int n_leapfrog = 0;
    double sum_metro_prob = 0;

    depth = 0;
    divergent = false;

    while (depth < max_depth) {
      rho_fwd_.setZero();
      rho_bck_.setZero();

      bool valid_subtree = false;
      double log_sum_weight_subtree = -std::numeric_limits<double>::infinity();

      if (ops.rand_uniform(self) > 0.5) {
        copy_ps_point_(z, z_fwd_);
        rho_bck_.noalias() = rho_;
        p_bck_fwd_.noalias() = p_fwd_fwd_;
        p_sharp_bck_fwd_.noalias() = p_sharp_fwd_fwd_;

        valid_subtree = build_tree_arena_(
            self, ops, z, epsilon, max_deltaH, divergent, depth, z_propose_,
            p_sharp_fwd_bck_, p_sharp_fwd_fwd_, rho_fwd_, p_fwd_bck_,
            p_fwd_fwd_, H0, 1, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob, logger);
        copy_ps_point_(z_fwd_, z);
      } else {
        copy_ps_point_(z, z_bck_);
        rho_fwd_.noalias() = rho_;
        p_fwd_bck_.noalias() = p_bck_bck_;
        p_sharp_fwd_bck_.noalias() = p_sharp_bck_bck_;

        valid_subtree = build_tree_arena_(
            self, ops, z, epsilon, max_deltaH, divergent, depth, z_propose_,
            p_sharp_bck_fwd_, p_sharp_bck_bck_, rho_bck_, p_bck_fwd_,
            p_bck_bck_, H0, -1, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob, logger);
        copy_ps_point_(z_bck_, z);
      }

      if (!valid_subtree) break;

      ++depth;

      maybe_replace_(self, ops, z_sample_, z_propose_, log_sum_weight_subtree,
                     log_sum_weight);

      log_sum_weight =
          stan::math::log_sum_exp(log_sum_weight, log_sum_weight_subtree);

      rho_.noalias() = rho_bck_ + rho_fwd_;

      bool persist_criterion =
          ops.compute_criterion(self, p_sharp_bck_bck_, p_sharp_fwd_fwd_, rho_);

      rho_extended_.noalias() = rho_bck_ + p_fwd_bck_;
      persist_criterion &= ops.compute_criterion(
          self, p_sharp_bck_bck_, p_sharp_fwd_bck_, rho_extended_);

      rho_extended_.noalias() = rho_fwd_ + p_bck_fwd_;
      persist_criterion &= ops.compute_criterion(
          self, p_sharp_bck_fwd_, p_sharp_fwd_fwd_, rho_extended_);

      if (!persist_criterion) break;
    }

    n_leapfrog_out = n_leapfrog;

    double accept_prob = sum_metro_prob / static_cast<double>(n_leapfrog);

    copy_ps_point_(z, z_sample_);
    cached_vg_valid_ = std::isfinite(z.V);
    energy_out = ops.H(self);
    return stan::mcmc::sample(z.q, -z.V, accept_prob);
  }

  Eigen::Index scratch_n_ = -1;
  int scratch_max_depth_ = -1;
  stan::mcmc::ps_point z_fwd_{0};
  stan::mcmc::ps_point z_bck_{0};
  stan::mcmc::ps_point z_sample_{0};
  stan::mcmc::ps_point z_propose_{0};
  Eigen::VectorXd p_fwd_fwd_;
  Eigen::VectorXd p_sharp_fwd_fwd_;
  Eigen::VectorXd p_fwd_bck_;
  Eigen::VectorXd p_sharp_fwd_bck_;
  Eigen::VectorXd p_bck_fwd_;
  Eigen::VectorXd p_sharp_bck_fwd_;
  Eigen::VectorXd p_bck_bck_;
  Eigen::VectorXd p_sharp_bck_bck_;
  Eigen::VectorXd rho_;
  Eigen::VectorXd rho_fwd_;
  Eigen::VectorXd rho_bck_;
  Eigen::VectorXd rho_extended_;
  std::vector<LevelScratch> levels_;
  bool cached_vg_valid_ = false;
};

// Allocation-free NUTS matching stan::mcmc::base_nuts arithmetic and RNG draw
// order verbatim while:
//  1) reusing the accepted state's (V, g) across consecutive transitions to
//     skip the redundant hamiltonian_.init() gradient evaluation, and
//  2) keeping a per-sampler tree scratch arena and calling non-virtual
//     dtau_dp_into() to eliminate per-node and per-leapfrog heap allocations.
template <class Model, template <class, class> class Hamiltonian,
          template <class> class Integrator, class BaseRNG>
class pure_nuts_base
    : public stan::mcmc::base_nuts<Model, Hamiltonian, Integrator, BaseRNG> {
  using base_nuts_t =
      stan::mcmc::base_nuts<Model, Hamiltonian, Integrator, BaseRNG>;

  static const NutsArenaOps& arena_ops_() {
    static const NutsArenaOps kOps{
        [](void* p) { static_cast<pure_nuts_base*>(p)->sample_stepsize(); },
        [](void* p) {
          auto* s = static_cast<pure_nuts_base*>(p);
          s->hamiltonian_.sample_p(s->z_, s->rand_int_);
        },
        [](void* p, stan::callbacks::logger& l) {
          auto* s = static_cast<pure_nuts_base*>(p);
          s->hamiltonian_.init(s->z_, l);
        },
        [](void* p) {
          auto* s = static_cast<pure_nuts_base*>(p);
          return s->hamiltonian_.H(s->z_);
        },
        [](void* p, double eps, stan::callbacks::logger& l) {
          auto* s = static_cast<pure_nuts_base*>(p);
          s->integrator_.evolve(s->z_, s->hamiltonian_, eps, l);
        },
        [](void* p, Eigen::VectorXd& out) {
          auto* s = static_cast<pure_nuts_base*>(p);
          s->hamiltonian_.dtau_dp_into(s->z_, out);
        },
        [](void* p) {
          return static_cast<pure_nuts_base*>(p)->rand_uniform_();
        },
        [](void* p, Eigen::VectorXd& a, Eigen::VectorXd& b,
           Eigen::VectorXd& c) {
          return static_cast<pure_nuts_base*>(p)->compute_criterion(a, b, c);
        },
    };
    return kOps;
  }

 public:
  pure_nuts_base(const Model& model, BaseRNG& rng) : base_nuts_t(model, rng) {}

  void seed(const Eigen::VectorXd& q) {
    arena_.cached_vg_valid_ = false;
    this->z_.q = q;
  }

  void init_hamiltonian(stan::callbacks::logger& logger) {
    this->hamiltonian_.init(this->z_, logger);
    arena_.cached_vg_valid_ = std::isfinite(this->z_.V);
  }

  void init_stepsize(stan::callbacks::logger& logger) {
    arena_.cached_vg_valid_ = false;
    base_nuts_t::init_stepsize(logger);
    arena_.cached_vg_valid_ = false;
  }

  void set_max_depth(int d) {
    base_nuts_t::set_max_depth(d);
    arena_.ensure_scratch_(this->z_.q.size(), this->max_depth_);
  }

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    return arena_.transition(this, arena_ops_(), this->z_, this->epsilon_,
                             this->depth_, this->max_depth_, this->max_deltaH_,
                             this->divergent_, this->n_leapfrog_, this->energy_,
                             init_sample, logger);
  }

 private:
  NutsArenaCore arena_;
};

template <class Model, class BaseRNG>
class unit_e_nuts
    : public pure_nuts_base<Model, unit_e_metric, pure_expl_leapfrog, BaseRNG> {
 public:
  using pure_nuts_base<Model, unit_e_metric, pure_expl_leapfrog,
                       BaseRNG>::pure_nuts_base;
};

template <class Model, class BaseRNG>
class diag_e_nuts
    : public pure_nuts_base<Model, diag_e_metric, pure_expl_leapfrog, BaseRNG> {
 public:
  using pure_nuts_base<Model, diag_e_metric, pure_expl_leapfrog,
                       BaseRNG>::pure_nuts_base;
};

template <class Model, class BaseRNG>
class dense_e_nuts : public pure_nuts_base<Model, dense_e_metric,
                                           pure_expl_leapfrog, BaseRNG> {
 public:
  using pure_nuts_base<Model, dense_e_metric, pure_expl_leapfrog,
                       BaseRNG>::pure_nuts_base;
};

template <class BaseNuts, class Adapter, class Derived>
class adapt_nuts_base : public BaseNuts, public Adapter {
 public:
  template <class Model, class BaseRNG, class... AdapterArgs>
  adapt_nuts_base(const Model& model, BaseRNG& rng, AdapterArgs&&... args)
      : BaseNuts(model, rng), Adapter(std::forward<AdapterArgs>(args)...) {}

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s = BaseNuts::transition(init_sample, logger);
    if (this->adapt_flag_) {
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());
      if (static_cast<Derived*>(this)->learn_metric_()) {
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

 protected:
  bool learn_metric_() { return false; }
};

template <class Model, class BaseRNG>
class adapt_unit_e_nuts
    : public adapt_nuts_base<unit_e_nuts<Model, BaseRNG>,
                             stan::mcmc::stepsize_adapter,
                             adapt_unit_e_nuts<Model, BaseRNG>> {
  using Base =
      adapt_nuts_base<unit_e_nuts<Model, BaseRNG>, stan::mcmc::stepsize_adapter,
                      adapt_unit_e_nuts<Model, BaseRNG>>;

 public:
  adapt_unit_e_nuts(const Model& model, BaseRNG& rng) : Base(model, rng) {}
};

template <class Model, class BaseRNG>
class adapt_diag_e_nuts
    : public adapt_nuts_base<diag_e_nuts<Model, BaseRNG>,
                             stan::mcmc::stepsize_var_adapter,
                             adapt_diag_e_nuts<Model, BaseRNG>> {
  using Base = adapt_nuts_base<diag_e_nuts<Model, BaseRNG>,
                               stan::mcmc::stepsize_var_adapter,
                               adapt_diag_e_nuts<Model, BaseRNG>>;
  friend Base;

 public:
  adapt_diag_e_nuts(const Model& model, BaseRNG& rng)
      : Base(model, rng, model.num_params_r()) {}

 private:
  bool learn_metric_() {
    return this->var_adaptation_.learn_variance(this->z_.inv_e_metric_,
                                                this->z_.q);
  }
};

template <class Model, class BaseRNG>
class adapt_dense_e_nuts
    : public adapt_nuts_base<dense_e_nuts<Model, BaseRNG>,
                             stan::mcmc::stepsize_covar_adapter,
                             adapt_dense_e_nuts<Model, BaseRNG>> {
  using Base = adapt_nuts_base<dense_e_nuts<Model, BaseRNG>,
                               stan::mcmc::stepsize_covar_adapter,
                               adapt_dense_e_nuts<Model, BaseRNG>>;
  friend Base;

 public:
  adapt_dense_e_nuts(const Model& model, BaseRNG& rng)
      : Base(model, rng, model.num_params_r()) {}

 private:
  bool learn_metric_() {
    return this->covar_adaptation_.learn_covariance(this->z_.inv_e_metric_,
                                                    this->z_.q);
  }
};

}  // namespace pure_mcmc
}  // namespace stanli

#endif
