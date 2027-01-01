// Pure-double/Eigen Laplace marginal approximation core and built-in
// likelihoods (bernoulli_logit, poisson_log, neg_binomial_2_log).
//
// Zero stan/math/rev or stan/math/mix dependencies (tools/check_no_rev.sh).
#ifndef STANLI_LAPLACE_MARGINAL_HPP
#define STANLI_LAPLACE_MARGINAL_HPP

#include <stanli/callback.hpp>
#include <stanli/mir.hpp>
#include <stanli/optable.hpp>

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SparseCore>

#include <cstdint>
#include <vector>

namespace stanli {
namespace laplace_marginal {

// Validated solver options matching Stan Math's defaults and 6-tuple layout:
// (theta_0, tolerance, max_num_steps, solver, max_steps_line_search,
//  allow_fallthrough).
struct Options {
  Eigen::VectorXd theta_0;         // empty iff !has_init_theta
  bool has_init_theta = false;     // explicit empty theta_0 is rejected
  int hessian_block_size = 1;      // separate argument (not in 6-tuple)
  int solver = 1;                  // 1: Hess-root LLT, 2: Cov-root LLT, 3: LU
  double tolerance = 1.49012e-08;  // stopping tol on |obj_curr - obj_prev|
  int max_num_steps = 500;
  int max_steps_line_search = 1000;  // 0 disables line search (valid!)
  bool allow_fallthrough = true;     // converted from int via (val > 0)
};

// Primal likelihood provider (used by Newton mode finder and write_array).
struct LikelihoodPrimal {
  virtual double value_and_grad(const Eigen::VectorXd& theta,
                                Eigen::VectorXd& g_theta) = 0;
  virtual void neg_hessian_diag(const Eigen::VectorXd& theta,
                                Eigen::VectorXd& W_diag) = 0;
  virtual void neg_hessian_blocks(const Eigen::VectorXd& theta, int block_size,
                                  Eigen::SparseMatrix<double>& W_block) = 0;
  virtual ~LikelihoodPrimal() = default;
};

// Exact reverse contraction provider (no cubic tensors; A/directions held
// constant). s2 is returned unscaled; out_adj is applied once to exposed
// argument adjoints.
struct LikelihoodContractions {
  // Unscaled s2[i] = -0.5 * tr(A * dW/dtheta_i)
  // arg_adj += out_adj * (-0.5 * tr(A * dW/deta))
  virtual void contract_s2_and_arg_hess(const Eigen::VectorXd& theta,
                                        const Eigen::MatrixXd& A,
                                        int block_size, double out_adj,
                                        Eigen::VectorXd& s2,
                                        double* arg_adj_out) = 0;
  // Direct arg gradient + implicit mode-shift contraction (v = A * s2):
  // arg_adj += out_adj * (d(ll)/deta + (d(nabla_theta ll)/deta)^T * v)
  virtual void contract_arg_direct_and_implicit(const Eigen::VectorXd& theta,
                                                const Eigen::VectorXd& v,
                                                double out_adj,
                                                double* arg_adj_out) = 0;
  virtual ~LikelihoodContractions() = default;
};

// Covariance provider wrapping K_fun via CallbackRunner (ordinary 1st-order
// VJP).
struct CovarianceProvider {
  virtual void eval(Eigen::MatrixXd& K) = 0;
  virtual void vjp(const Eigen::MatrixXd& K_adj) = 0;  // already scaled
  virtual ~CovarianceProvider() = default;
};

struct ModeEstimate {
  double lmd = 0.0;                         // Psi(a_hat) - 0.5 * log_det_B
  Eigen::VectorXd theta;                    // mode theta_hat = K * a_hat
  Eigen::VectorXd a;                        // mode a_hat
  Eigen::VectorXd theta_grad;               // nabla_theta ll(theta_hat)
  Eigen::SparseMatrix<double> W_r;          // solver 1: sqrt(W); solver 2/3: W
  Eigen::MatrixXd L;                        // solver 1/2: lower Cholesky of B
  Eigen::MatrixXd K_root;                   // solver 2: lower Cholesky of K
  Eigen::PartialPivLU<Eigen::MatrixXd> LU;  // solver 3: LU of B = I + K * W
  int solver_used = 1;
  bool converged = false;
};

// Core solver entry points (exposed for unit tests).
ModeEstimate find_mode(const Eigen::MatrixXd& K, LikelihoodPrimal& lik,
                       const Options& opts);

double laplace_marginal_value_and_grad(CovarianceProvider& cov,
                                       LikelihoodPrimal& lik,
                                       LikelihoodContractions* contr,
                                       const Options& opts, double out_adj,
                                       double* arg_adj_out,
                                       ModeEstimate* est_out = nullptr);

Eigen::MatrixXd posterior_covariance(const Eigen::MatrixXd& K,
                                     const ModeEstimate& est);

}  // namespace laplace_marginal

// Compiled High->tangent->reverse StanLIR programs for a general user-defined
// likelihood ll_fun(theta, flat_ll_args...) -> real.
struct LaplaceGeneralPrograms {
  std::shared_ptr<const ir::StanLirProgram> primal;
  std::shared_ptr<const ir::StanLirProgram> jvp;
  std::shared_ptr<const ir::StanLirProgram> h2;
  int64_t n_theta = 0;
  int64_t n_eta = 0;
  int64_t n_xr = 0;
  std::vector<double> x_r;
  // Flat input offset (in doubles) inside each program's parameter buffer.
  int64_t theta_off = 0;
  int64_t eta_off = -1;
  int64_t xr_off = -1;
  int64_t jvp_v1_off = -1;
  int64_t h2_v1_off = -1;
  int64_t h2_v2_off = -1;
  int64_t primal_in_len = 0;
  int64_t jvp_in_len = 0;
  int64_t h2_in_len = 0;
};

// Retained metadata carried in KernelCtx::udata for OP_LAPLACE_MARGINAL,
// OP_LAPLACE_LATENT_RNG, and OP_LAPLACE_LATENT_SOLVE. Inherits RetainedCallback
// for the covariance function K_fun.
struct LaplaceMarginalSpec : RetainedCallback {
  mir::LaplaceLikelihood likelihood = mir::LaplaceLikelihood::General;
  bool with_tol = false;
  bool is_rng = false;
  bool is_solve = false;
  // General user-defined likelihood programs (non-null iff likelihood ==
  // General).
  std::shared_ptr<LaplaceGeneralPrograms> ll_progs;
  int64_t ll_eta_len = 0;
  int64_t n_y = 0;
  int64_t n_theta = 0;
  int64_t cov_theta_len = 0;
  bool has_phi = false;
  // Kernel variant bits:
  //   bit 0: mean active (built-in only)
  //   bit 1: phi active (built-in) or eta active (general)
  //   bit 2: cov_theta active
  static constexpr uint8_t kMeanActive = 1u << 0;
  static constexpr uint8_t kPhiActive = 1u << 1;
  static constexpr uint8_t kEtaActive = 1u << 1;
  static constexpr uint8_t kCovActive = 1u << 2;
};

void register_laplace_marginal_kernels();

}  // namespace stanli

#endif
