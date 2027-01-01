// Pure-double/Eigen Laplace marginal approximation kernel and built-in
// likelihoods (bernoulli_logit, poisson_log, neg_binomial_2_log).
//
// Zero stan/math/rev or stan/math/mix dependencies (tools/check_no_rev.sh).
#include <stanli/callback_runner.hpp>
#include <stanli/eigen_instances.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/laplace_marginal.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math/prim/fun/digamma.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace laplace_marginal {

namespace {

inline double inv_logit_safe(double u) {
  if (u >= 0.0) {
    const double e = std::exp(-u);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(u);
  return e / (1.0 + e);
}

inline double log1p_exp_safe(double u) {
  if (u > 0.0) return u + std::log1p(std::exp(-u));
  return std::log1p(std::exp(u));
}

void validate_options(const Eigen::MatrixXd& K, const Options& opts) {
  if (K.rows() != K.cols())
    throw std::domain_error("laplace_marginal: covariance K must be square");
  const Eigen::Index n = K.rows();
  if (n <= 0)
    throw std::domain_error("laplace_marginal: covariance K must be non-empty");
  if (!K.allFinite())
    throw std::domain_error("laplace_marginal: covariance K must be finite");
  if (opts.has_init_theta) {
    if (opts.theta_0.size() == 0)
      throw std::domain_error(
          "laplace_marginal: explicit initial theta_0 must be non-empty");
    if (!opts.theta_0.allFinite())
      throw std::domain_error("laplace_marginal: theta_0 must be finite");
    if (opts.theta_0.size() != n)
      throw std::domain_error(
          "laplace_marginal: theta_0 size must match covariance dimension");
  }
  if (!(opts.tolerance >= 0.0) || !std::isfinite(opts.tolerance))
    throw std::domain_error("laplace_marginal: tolerance must be >= 0");
  if (opts.max_num_steps <= 0)
    throw std::domain_error("laplace_marginal: max_num_steps must be > 0");
  if (opts.hessian_block_size <= 0)
    throw std::domain_error("laplace_marginal: hessian_block_size must be > 0");
  if (n < opts.hessian_block_size || n % opts.hessian_block_size != 0)
    throw std::domain_error(
        "laplace_marginal: dimension must be a multiple of hessian_block_size");
  if (opts.solver < 1 || opts.solver > 3)
    throw std::domain_error("laplace_marginal: solver must be 1, 2, or 3");
  if (opts.max_steps_line_search < 0)
    throw std::domain_error(
        "laplace_marginal: max_steps_line_search must be >= 0");
}

// Attempt unperturbed Cholesky first, then non-accumulating diagonal jitter
// 1e-10, 1e-9, 1e-8, 1e-7, 1e-6 (< 1e-5).
Eigen::LLT<Eigen::MatrixXd> llt_with_jitter(const Eigen::MatrixXd& B,
                                            const char* what) {
  Eigen::LLT<Eigen::MatrixXd> llt;
  llt.compute(B);
  if (llt.info() == Eigen::Success &&
      (llt.matrixL().toDenseMatrix().diagonal().array() > 0.0).all() &&
      llt.matrixL().toDenseMatrix().allFinite()) {
    return llt;
  }
  constexpr double kMaxJitter = 1e-5;
  Eigen::MatrixXd B_work = B;
  for (double jitter = 1e-10; jitter < kMaxJitter; jitter *= 10.0) {
    B_work = B;
    B_work.diagonal().array() += jitter;
    llt.compute(B_work);
    if (llt.info() == Eigen::Success &&
        (llt.matrixL().toDenseMatrix().diagonal().array() > 0.0).all() &&
        llt.matrixL().toDenseMatrix().allFinite()) {
      return llt;
    }
  }
  throw std::domain_error(std::string("laplace_marginal: ") + what +
                          " is not positive definite");
}

Eigen::SparseMatrix<double> compute_w_sqrt(const Eigen::SparseMatrix<double>& W,
                                           int block_size) {
  const Eigen::Index n = W.rows();
  if (block_size == 1) {
    Eigen::SparseMatrix<double> Wr(n, n);
    Wr.reserve(n);
    for (Eigen::Index i = 0; i < n; ++i) {
      const double w = W.coeff(i, i);
      if (!std::isfinite(w) || w < 0.0)
        throw std::domain_error(
            "laplace_marginal: solver 1 requires non-negative Hessian diag");
      if (w > 0.0) Wr.insert(i, i) = std::sqrt(w);
    }
    Wr.makeCompressed();
    return Wr;
  }
  std::vector<Eigen::Triplet<double>> triplets;
  const int n_blocks = static_cast<int>(n / block_size);
  for (int blk = 0; blk < n_blocks; ++blk) {
    const Eigen::Index base = static_cast<Eigen::Index>(blk) * block_size;
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(block_size, block_size);
    for (Eigen::Index c = 0; c < block_size; ++c)
      for (Eigen::Index r = 0; r < block_size; ++r)
        B(r, c) = W.coeff(base + r, base + c);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 *
                                                      (B + B.transpose()));
    if (es.info() != Eigen::Success)
      throw std::domain_error(
          "laplace_marginal: Hessian block eigendecomposition failed");
    const Eigen::VectorXd ev = es.eigenvalues();
    if (ev.minCoeff() < -1e-12)
      throw std::domain_error(
          "laplace_marginal: solver 1 requires PSD Hessian blocks");
    const Eigen::VectorXd sq = ev.cwiseMax(0.0).cwiseSqrt();
    const Eigen::MatrixXd R =
        es.eigenvectors() * sq.asDiagonal() * es.eigenvectors().transpose();
    for (Eigen::Index c = 0; c < block_size; ++c)
      for (Eigen::Index r = 0; r < block_size; ++r)
        if (R(r, c) != 0.0) triplets.emplace_back(base + r, base + c, R(r, c));
  }
  Eigen::SparseMatrix<double> Wr(n, n);
  Wr.setFromTriplets(triplets.begin(), triplets.end());
  Wr.makeCompressed();
  return Wr;
}

Eigen::SparseMatrix<double> eval_neg_hessian(LikelihoodPrimal& lik,
                                             const Eigen::VectorXd& theta,
                                             int block_size) {
  const Eigen::Index n = theta.size();
  if (block_size == 1) {
    Eigen::VectorXd w_diag(n);
    lik.neg_hessian_diag(theta, w_diag);
    Eigen::SparseMatrix<double> W(n, n);
    W.reserve(n);
    for (Eigen::Index i = 0; i < n; ++i)
      if (w_diag[i] != 0.0) W.insert(i, i) = w_diag[i];
    W.makeCompressed();
    return W;
  }
  Eigen::SparseMatrix<double> W(n, n);
  lik.neg_hessian_blocks(theta, block_size, W);
  W.makeCompressed();
  return W;
}

bool extract_diag_if_diagonal(const Eigen::SparseMatrix<double>& W,
                              Eigen::VectorXd& diag) {
  const Eigen::Index n = W.rows();
  diag.setZero(n);
  for (Eigen::Index k = 0; k < W.outerSize(); ++k) {
    for (Eigen::SparseMatrix<double>::InnerIterator it(W, k); it; ++it) {
      if (it.row() != it.col()) {
        if (it.value() != 0.0) return false;
        continue;
      }
      diag[it.row()] = it.value();
    }
  }
  return true;
}

bool extract_diag_blocks_if_block_diag(const Eigen::SparseMatrix<double>& W,
                                       int block_size,
                                       std::vector<double>& blocks) {
  const Eigen::Index n = W.rows();
  const Eigen::Index b = block_size;
  const Eigen::Index n_blocks = n / b;
  blocks.assign(static_cast<size_t>(n_blocks * b * b), 0.0);
  const Eigen::Index bb = b * b;
  for (Eigen::Index k = 0; k < W.outerSize(); ++k) {
    for (Eigen::SparseMatrix<double>::InnerIterator it(W, k); it; ++it) {
      const Eigen::Index r = it.row();
      const Eigen::Index c = it.col();
      const Eigen::Index br = r / b;
      const Eigen::Index bc = c / b;
      if (br != bc) {
        if (it.value() != 0.0) return false;
        continue;
      }
      const Eigen::Index lr = r - br * b;
      const Eigen::Index lc = c - bc * b;
      blocks[static_cast<size_t>(br * bb + lc * b + lr)] = it.value();
    }
  }
  return true;
}

struct Factor {
  int solver_used = 1;
  double log_det_B = 0.0;
  Eigen::SparseMatrix<double> W;            // full negative Hessian
  Eigen::SparseMatrix<double> W_r;          // solver 1: sqrt(W); solver 2/3: W
  Eigen::MatrixXd L;                        // solver 1/2: lower Cholesky of B
  Eigen::MatrixXd K_root;                   // solver 2: lower Cholesky of K
  Eigen::PartialPivLU<Eigen::MatrixXd> LU;  // solver 3: LU of I + K * W
};

Factor factorize_one(const Eigen::MatrixXd& K,
                     const Eigen::SparseMatrix<double>& W, int solver,
                     int block_size, Eigen::MatrixXd* cached_K_root = nullptr) {
  const Eigen::Index n = K.rows();
  Factor f;
  f.solver_used = solver;
  f.W = W;
  const bool small_blocks =
      block_size > 1 && block_size <= 16 && (n % block_size == 0);
  if (solver == 1) {
    Eigen::VectorXd d;
    if (block_size == 1 && extract_diag_if_diagonal(W, d)) {
      f.W_r.resize(n, n);
      f.W_r.reserve(n);
      for (Eigen::Index i = 0; i < n; ++i) {
        const double w = d[i];
        if (!std::isfinite(w) || w < 0.0)
          throw std::domain_error(
              "laplace_marginal: solver 1 requires non-negative Hessian diag");
        if (w > 0.0) {
          const double s = std::sqrt(w);
          d[i] = s;
          f.W_r.insert(i, i) = s;
        } else {
          d[i] = 0.0;
        }
      }
      f.W_r.makeCompressed();
      Eigen::MatrixXd B(n, n);
      for (Eigen::Index j = 0; j < n; ++j) {
        const double dj = d[j];
        const double* kc = K.data() + j * n;
        double* bc = B.data() + j * n;
        for (Eigen::Index i = 0; i < n; ++i) bc[i] = (kc[i] * d[i]) * dj;
        bc[j] += 1.0;
      }
      const auto llt = llt_with_jitter(B, "B = I + W^(1/2) K W^(1/2)");
      f.L = llt.matrixL();
      f.log_det_B = 2.0 * f.L.diagonal().array().log().sum();
      return f;
    }
    f.W_r = compute_w_sqrt(W, block_size);
    Eigen::MatrixXd B;
    std::vector<double> wr_blocks;
    if (small_blocks &&
        extract_diag_blocks_if_block_diag(f.W_r, block_size, wr_blocks)) {
      const Eigen::Index b = block_size;
      const Eigen::Index n_blocks = n / b;
      const Eigen::Index bb = b * b;
      Eigen::MatrixXd T(n, n);
      for (Eigen::Index cb = 0; cb < n_blocks; ++cb) {
        const Eigen::Map<const Eigen::MatrixXd> Wr_blk(
            wr_blocks.data() + static_cast<size_t>(cb * bb), b, b);
        T.middleCols(cb * b, b).noalias() = K.middleCols(cb * b, b) * Wr_blk;
      }
      B.resize(n, n);
      for (Eigen::Index rb = 0; rb < n_blocks; ++rb) {
        const Eigen::Map<const Eigen::MatrixXd> Wr_blk(
            wr_blocks.data() + static_cast<size_t>(rb * bb), b, b);
        B.middleRows(rb * b, b).noalias() = Wr_blk * T.middleRows(rb * b, b);
      }
      B.diagonal().array() += 1.0;
    } else {
      B = Eigen::MatrixXd::Identity(n, n);
      const Eigen::MatrixXd WrDense = f.W_r.toDense();
      B.noalias() += WrDense * K * WrDense;
    }
    const auto llt = llt_with_jitter(B, "B = I + W^(1/2) K W^(1/2)");
    f.L = llt.matrixL();
    f.log_det_B = 2.0 * f.L.diagonal().array().log().sum();
    return f;
  }
  if (solver == 2) {
    f.W_r = W;
    if (cached_K_root != nullptr && cached_K_root->rows() == n &&
        cached_K_root->cols() == n) {
      f.K_root = *cached_K_root;
    } else {
      const auto k_llt = llt_with_jitter(K, "covariance K");
      f.K_root = k_llt.matrixL();
      if (cached_K_root != nullptr) *cached_K_root = f.K_root;
    }
    Eigen::MatrixXd B;
    Eigen::VectorXd w_diag;
    std::vector<double> w_blocks;
    if (block_size == 1 && extract_diag_if_diagonal(W, w_diag)) {
      if ((w_diag.array() >= 0.0).all() && w_diag.allFinite()) {
        const Eigen::VectorXd sq = w_diag.cwiseSqrt();
        Eigen::MatrixXd S(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
          const double* kc = f.K_root.data() + j * n;
          double* sc = S.data() + j * n;
          for (Eigen::Index i = 0; i < n; ++i) sc[i] = kc[i] * sq[i];
        }
        B = Eigen::MatrixXd::Identity(n, n);
        B.selfadjointView<Eigen::Lower>().rankUpdate(S.transpose());
      } else {
        Eigen::MatrixXd M(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
          const double* kc = f.K_root.data() + j * n;
          double* mc = M.data() + j * n;
          for (Eigen::Index i = 0; i < n; ++i) mc[i] = kc[i] * w_diag[i];
        }
        B = Eigen::MatrixXd::Identity(n, n);
        B.noalias() += f.K_root.transpose().triangularView<Eigen::Upper>() * M;
      }
    } else if (small_blocks &&
               extract_diag_blocks_if_block_diag(W, block_size, w_blocks)) {
      const Eigen::Index b = block_size;
      const Eigen::Index n_blocks = n / b;
      const Eigen::Index bb = b * b;
      Eigen::MatrixXd T(n, n);
      for (Eigen::Index rb = 0; rb < n_blocks; ++rb) {
        const Eigen::Map<const Eigen::MatrixXd> W_blk(
            w_blocks.data() + static_cast<size_t>(rb * bb), b, b);
        T.middleRows(rb * b, b).noalias() =
            W_blk * f.K_root.middleRows(rb * b, b);
      }
      B = Eigen::MatrixXd::Identity(n, n);
      B.noalias() += f.K_root.transpose().triangularView<Eigen::Upper>() * T;
    } else {
      B = Eigen::MatrixXd::Identity(n, n);
      const Eigen::MatrixXd WDense = W.toDense();
      B.noalias() += f.K_root.transpose() * WDense * f.K_root;
    }
    const auto llt = llt_with_jitter(B, "B = I + K_root^T W K_root");
    f.L = llt.matrixL();
    f.log_det_B = 2.0 * f.L.diagonal().array().log().sum();
    return f;
  }
  // Solver 3: general LU of B = I + K * W.
  // Track permutation parity and U diagonal signs so SPD matrices whose
  // partial pivoting produces negative U pivots still yield log(det(B)).
  f.W_r = W;
  Eigen::MatrixXd B;
  Eigen::VectorXd w_diag;
  std::vector<double> w_blocks;
  if (block_size == 1 && extract_diag_if_diagonal(W, w_diag)) {
    B.resize(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
      const double wj = w_diag[j];
      const double* kc = K.data() + j * n;
      double* bc = B.data() + j * n;
      for (Eigen::Index i = 0; i < n; ++i) bc[i] = kc[i] * wj;
      bc[j] += 1.0;
    }
  } else if (small_blocks &&
             extract_diag_blocks_if_block_diag(W, block_size, w_blocks)) {
    const Eigen::Index b = block_size;
    const Eigen::Index n_blocks = n / b;
    const Eigen::Index bb = b * b;
    B.resize(n, n);
    for (Eigen::Index cb = 0; cb < n_blocks; ++cb) {
      const Eigen::Map<const Eigen::MatrixXd> W_blk(
          w_blocks.data() + static_cast<size_t>(cb * bb), b, b);
      B.middleCols(cb * b, b).noalias() = K.middleCols(cb * b, b) * W_blk;
    }
    B.diagonal().array() += 1.0;
  } else {
    B = Eigen::MatrixXd::Identity(n, n);
    B.noalias() += K * W.toDense();
  }
  f.LU.compute(B);
  const Eigen::ArrayXd u_diag = f.LU.matrixLU().diagonal().array();
  int sign = static_cast<int>(f.LU.permutationP().determinant());
  double log_abs_det = 0.0;
  for (Eigen::Index i = 0; i < u_diag.size(); ++i) {
    const double d = u_diag[i];
    if (d == 0.0) {
      log_abs_det = -std::numeric_limits<double>::infinity();
      sign = 0;
      break;
    }
    if (d < 0.0) sign = -sign;
    log_abs_det += std::log(std::fabs(d));
  }
  f.log_det_B = (sign > 0)
                    ? log_abs_det
                    : (sign == 0 ? -std::numeric_limits<double>::infinity()
                                 : std::numeric_limits<double>::quiet_NaN());
  return f;
}

// Requested solver first; thread-safe fallthrough 1 -> 2 -> 3 when enabled.
Factor factorize_with_fallback(const Eigen::MatrixXd& K,
                               const Eigen::SparseMatrix<double>& W,
                               const Options& opts,
                               Eigen::MatrixXd* cached_K_root = nullptr) {
  int start = opts.solver;
  int end = opts.allow_fallthrough ? 3 : start;
  std::string last_err;
  for (int s = start; s <= end; ++s) {
    try {
      return factorize_one(K, W, s, opts.hessian_block_size, cached_K_root);
    } catch (const std::domain_error& e) {
      last_err = e.what();
      if (s == end) throw;
    }
  }
  throw std::domain_error(last_err.empty() ? "laplace_marginal: solver failed"
                                           : last_err);
}

// Solve (I + W K) a_new = W theta + g_theta for a_new.
Eigen::VectorXd newton_target_a(const Eigen::MatrixXd& K, const Factor& f,
                                const Eigen::VectorXd& theta,
                                const Eigen::VectorXd& g_theta) {
  const Eigen::VectorXd b_vec = f.W * theta + g_theta;
  if (f.solver_used == 1) {
    const Eigen::VectorXd rhs = f.W_r * (K * b_vec);
    const Eigen::VectorXd y = f.L.triangularView<Eigen::Lower>().solve(rhs);
    const Eigen::VectorXd c =
        f.L.transpose().triangularView<Eigen::Upper>().solve(y);
    return b_vec - f.W_r * c;
  }
  if (f.solver_used == 2) {
    const Eigen::VectorXd rhs = f.K_root.transpose() * b_vec;
    const Eigen::VectorXd y = f.L.triangularView<Eigen::Lower>().solve(rhs);
    const Eigen::VectorXd c =
        f.L.transpose().triangularView<Eigen::Upper>().solve(y);
    return f.K_root.transpose().triangularView<Eigen::Upper>().solve(c);
  }
  // Solver 3: (I + K W) theta_new = K b_vec, then a_new = b_vec - W theta_new.
  const Eigen::VectorXd theta_new = f.LU.solve(K * b_vec);
  return b_vec - f.W * theta_new;
}

bool eval_obj_safe(const Eigen::MatrixXd& K, LikelihoodPrimal& lik,
                   const Eigen::VectorXd& a, Eigen::VectorXd& theta,
                   Eigen::VectorXd& g_theta, double& obj) {
  try {
    theta.noalias() = K * a;
    const double ll = lik.value_and_grad(theta, g_theta);
    obj = -0.5 * a.dot(theta) + ll;
    return std::isfinite(obj) && g_theta.allFinite() && theta.allFinite();
  } catch (const std::domain_error&) {
    obj = -std::numeric_limits<double>::infinity();
    return false;
  }
}

}  // namespace

ModeEstimate find_mode(const Eigen::MatrixXd& K, LikelihoodPrimal& lik,
                       const Options& opts) {
  validate_options(K, opts);
  const Eigen::Index n = K.rows();

  Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd theta = Eigen::VectorXd::Zero(n);
  Eigen::MatrixXd cached_K_root;
  if (opts.has_init_theta) {
    const auto k_llt = llt_with_jitter(K, "covariance K");
    if (opts.solver == 2 || opts.allow_fallthrough)
      cached_K_root = k_llt.matrixL();
    a = k_llt.solve(opts.theta_0);
    theta.noalias() = K * a;
  }

  Eigen::VectorXd g_theta(n);
  double obj_curr = -0.5 * a.dot(theta) + lik.value_and_grad(theta, g_theta);
  if (!std::isfinite(obj_curr) || !g_theta.allFinite())
    throw std::domain_error(
        "laplace_marginal: initial objective/gradient is not finite");

  Eigen::VectorXd prev_a = a;
  Eigen::VectorXd prev_grad_a = K * (g_theta - a);
  bool have_prev_step = false;
  bool converged = false;
  double obj_prev = -std::numeric_limits<double>::infinity();

  Factor cached_fac;
  bool have_cached_fac = false;
  auto ensure_factor = [&]() -> const Factor& {
    if (!have_cached_fac) {
      cached_fac = Factor{};
      const Eigen::SparseMatrix<double> W =
          eval_neg_hessian(lik, theta, opts.hessian_block_size);
      cached_fac = factorize_with_fallback(K, W, opts, &cached_K_root);
      have_cached_fac = true;
    }
    return cached_fac;
  };

  for (int step = 0; step < opts.max_num_steps; ++step) {
    const Factor& fac = ensure_factor();
    const Eigen::VectorXd a_new = newton_target_a(K, fac, theta, g_theta);
    if (!a_new.allFinite()) break;

    Eigen::VectorXd d_a = a_new - a;
    const Eigen::VectorXd grad_a = K * (g_theta - a);
    double dir_deriv = d_a.dot(grad_a);

    if (opts.max_steps_line_search == 0) {
      // Disable Wolfe line search, but preserve finite-evaluation backoff
      // retries when the raw Newton proposal overflows or fails domain checks
      // (matching Stan Math's retry_evaluate). When we have to halve alpha,
      // also require an objective increase so an overflowing step does not
      // land on a finite but astronomically worse point (e.g. exp(499.75)).
      double alpha = 1.0;
      Eigen::VectorXd cand_a, next_theta(n), next_g(n);
      double next_obj = -std::numeric_limits<double>::infinity();
      bool ok = false;
      while (alpha > 1e-16) {
        cand_a = a + alpha * d_a;
        if (eval_obj_safe(K, lik, cand_a, next_theta, next_g, next_obj) &&
            (alpha == 1.0 || next_obj >= obj_curr)) {
          ok = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!ok) break;
      obj_prev = obj_curr;
      prev_a = a;
      prev_grad_a = grad_a;
      have_prev_step = true;
      if (next_theta != theta) have_cached_fac = false;
      a = std::move(cand_a);
      theta = std::move(next_theta);
      g_theta = std::move(next_g);
      obj_curr = next_obj;
      if (std::fabs(obj_curr - obj_prev) < opts.tolerance) {
        const Factor& fac_pol = ensure_factor();
        const Eigen::VectorXd a_pol =
            newton_target_a(K, fac_pol, theta, g_theta);
        if (a_pol.allFinite()) {
          Eigen::VectorXd th_pol(n), g_pol(n);
          double obj_pol = -std::numeric_limits<double>::infinity();
          if (eval_obj_safe(K, lik, a_pol, th_pol, g_pol, obj_pol)) {
            if (th_pol != theta) have_cached_fac = false;
            a = a_pol;
            theta = std::move(th_pol);
            g_theta = std::move(g_pol);
            obj_curr = obj_pol;
          }
        }
        converged = true;
        break;
      }
      continue;
    }

    // Flip direction if directional derivative is negative.
    if (dir_deriv < 0.0) {
      d_a = -d_a;
      dir_deriv = -dir_deriv;
    }
    if (!(dir_deriv > 0.0) || !std::isfinite(dir_deriv)) {
      if (std::isfinite(dir_deriv) &&
          grad_a.lpNorm<Eigen::Infinity>() <= opts.tolerance)
        converged = true;
      break;
    }

    // Try full Newton step (alpha = 1.0) first, matching Stan Math's cached
    // proposal check (laplace_marginal_density_estimator.hpp:977-1015).
    constexpr double c1 = 1e-4;
    constexpr double c2 = 0.9;
    bool accepted = false;
    bool have_armijo = false;
    Eigen::VectorXd best_a, best_theta, best_g;
    double best_obj = -std::numeric_limits<double>::infinity();

    auto try_step = [&](double alpha, bool allow_armijo_only) -> bool {
      const Eigen::VectorXd cand_a = a + alpha * d_a;
      Eigen::VectorXd cand_theta(n), cand_g(n);
      double cand_obj = -std::numeric_limits<double>::infinity();
      if (!eval_obj_safe(K, lik, cand_a, cand_theta, cand_g, cand_obj))
        return false;
      const double obj_slack = 16.0 * std::numeric_limits<double>::epsilon() *
                               std::max(1.0, std::fabs(obj_curr));
      const bool armijo =
          cand_obj + obj_slack >= obj_curr + c1 * alpha * dir_deriv;
      if (!armijo) return false;
      if (!have_armijo || cand_obj > best_obj) {
        have_armijo = true;
        best_a = cand_a;
        best_theta = cand_theta;
        best_g = cand_g;
        best_obj = cand_obj;
      }
      if (allow_armijo_only) return true;
      const Eigen::VectorXd cand_grad_a = K * (cand_g - cand_a);
      const double cand_dd = d_a.dot(cand_grad_a);
      if (std::fabs(cand_dd) <= c2 * dir_deriv) {
        best_a = std::move(cand_a);
        best_theta = std::move(cand_theta);
        best_g = std::move(cand_g);
        best_obj = cand_obj;
        return true;
      }
      return false;
    };

    if (try_step(1.0, /*allow_armijo_only=*/true)) {
      accepted = true;
    } else {
      double alpha = 0.5;
      if (have_prev_step) {
        const Eigen::VectorXd s = a - prev_a;
        const Eigen::VectorXd y = prev_grad_a - grad_a;
        const double sy = s.dot(y);
        const double ss = s.dot(s);
        if (sy > 0.0 && ss > 0.0 && std::isfinite(sy) && std::isfinite(ss)) {
          alpha = std::min(0.5, std::max(1e-6, ss / sy));
        }
      }
      for (int ls = 0; ls < opts.max_steps_line_search; ++ls) {
        if (try_step(alpha, /*allow_armijo_only=*/false)) {
          accepted = true;
          break;
        }
        alpha *= 0.5;
        if (alpha < 1e-16) break;
      }
    }

    if (!accepted && have_armijo) accepted = true;
    if (!accepted) break;  // Return previous accepted state.

    obj_prev = obj_curr;
    prev_a = a;
    prev_grad_a = grad_a;
    have_prev_step = true;
    if (best_theta != theta) have_cached_fac = false;
    a = std::move(best_a);
    theta = std::move(best_theta);
    g_theta = std::move(best_g);
    obj_curr = best_obj;
    if (std::fabs(obj_curr - obj_prev) < opts.tolerance) {
      // Take one final full Newton polish step to match Stan Math's
      // final_loop quadratic convergence at the mode.
      const Factor& fac_pol = ensure_factor();
      const Eigen::VectorXd a_pol = newton_target_a(K, fac_pol, theta, g_theta);
      if (a_pol.allFinite()) {
        Eigen::VectorXd th_pol(n), g_pol(n);
        double obj_pol = -std::numeric_limits<double>::infinity();
        if (eval_obj_safe(K, lik, a_pol, th_pol, g_pol, obj_pol) &&
            obj_pol + 16.0 * std::numeric_limits<double>::epsilon() *
                          std::max(1.0, std::fabs(obj_curr)) >=
                obj_curr) {
          if (th_pol != theta) have_cached_fac = false;
          a = a_pol;
          theta = std::move(th_pol);
          g_theta = std::move(g_pol);
          obj_curr = obj_pol;
        }
      }
      converged = true;
      break;
    }
  }

  // Reuse cached factorization when theta did not change after it was built.
  ensure_factor();
  Factor fac_final = std::move(cached_fac);

  ModeEstimate est;
  est.lmd = obj_curr - 0.5 * fac_final.log_det_B;
  est.theta = std::move(theta);
  est.a = std::move(a);
  est.theta_grad = std::move(g_theta);
  est.W_r = std::move(fac_final.W_r);
  est.L = std::move(fac_final.L);
  est.K_root = std::move(fac_final.K_root);
  est.LU = std::move(fac_final.LU);
  est.solver_used = fac_final.solver_used;
  est.converged = converged;
  if (!std::isfinite(est.lmd))
    throw std::runtime_error(
        "laplace_marginal: mode finding failed to produce a finite objective");
  if (!est.converged)
    throw std::runtime_error(
        "laplace_marginal: mode finding failed to converge");
  return est;
}

Eigen::MatrixXd posterior_covariance(const Eigen::MatrixXd& K,
                                     const ModeEstimate& est) {
  if (est.solver_used == 1) {
    // V = L^{-1} W_r K, A = K - V^T V.
    const Eigen::MatrixXd V =
        est.L.triangularView<Eigen::Lower>().solve(est.W_r * K);
    return K - V.transpose() * V;
  }
  if (est.solver_used == 2) {
    // Matches Stan Math laplace_base_rng.hpp: C = L^{-1} K_root^T, A = C^T C.
    const Eigen::MatrixXd C =
        est.L.triangularView<Eigen::Lower>().solve(est.K_root.transpose());
    return C.transpose() * C;
  }
  // Solver 3: S = LU^{-1} K = A.
  return est.LU.solve(K);
}

double laplace_marginal_value_and_grad(CovarianceProvider& cov,
                                       LikelihoodPrimal& lik,
                                       LikelihoodContractions* contr,
                                       const Options& opts, double out_adj,
                                       double* arg_adj_out,
                                       ModeEstimate* est_out) {
  Eigen::MatrixXd K;
  cov.eval(K);
  ModeEstimate est = find_mode(K, lik, opts);
  const double lmd = est.lmd;

  if (contr != nullptr && out_adj != 0.0) {
    const Eigen::Index n = K.rows();
    Eigen::MatrixXd A;
    Eigen::MatrixXd R;
    if (est.solver_used == 1) {
      Eigen::VectorXd wr_diag;
      if (opts.hessian_block_size == 1 &&
          extract_diag_if_diagonal(est.W_r, wr_diag)) {
        Eigen::MatrixXd WrK(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
          const double* kc = K.data() + j * n;
          double* wc = WrK.data() + j * n;
          for (Eigen::Index i = 0; i < n; ++i) wc[i] = wr_diag[i] * kc[i];
        }
        const Eigen::MatrixXd C =
            est.L.triangularView<Eigen::Lower>().solve(WrK);
        A = K - C.transpose() * C;
        Eigen::MatrixXd WrD = Eigen::MatrixXd::Zero(n, n);
        WrD.diagonal() = wr_diag;
        const Eigen::MatrixXd U =
            est.L.triangularView<Eigen::Lower>().solve(WrD);
        R = U.transpose() * U;
      } else {
        const Eigen::MatrixXd C =
            est.L.triangularView<Eigen::Lower>().solve(est.W_r * K);
        A = K - C.transpose() * C;
        const Eigen::MatrixXd U =
            est.L.triangularView<Eigen::Lower>().solve(est.W_r.toDense());
        R = U.transpose() * U;
      }
    } else if (est.solver_used == 2) {
      const Eigen::MatrixXd C =
          est.L.triangularView<Eigen::Lower>().solve(est.K_root.transpose());
      A = C.transpose() * C;
      Eigen::VectorXd w_diag;
      if (opts.hessian_block_size == 1 &&
          extract_diag_if_diagonal(est.W_r, w_diag)) {
        Eigen::MatrixXd WK(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
          const double* kc = est.K_root.data() + j * n;
          double* wc = WK.data() + j * n;
          for (Eigen::Index i = 0; i < n; ++i) wc[i] = w_diag[i] * kc[i];
        }
        const Eigen::MatrixXd M =
            est.L.triangularView<Eigen::Lower>().solve(WK.transpose());
        R.noalias() = -(M.transpose() * M);
        R.diagonal() += w_diag;
      } else {
        const Eigen::MatrixXd WK = est.W_r * est.K_root;
        const Eigen::MatrixXd M =
            est.L.triangularView<Eigen::Lower>().solve(WK.transpose());
        R = est.W_r.toDense() - M.transpose() * M;
      }
    } else {
      const Eigen::MatrixXd S = est.LU.solve(K);
      A = S;
      R = est.W_r * (Eigen::MatrixXd::Identity(n, n) - S * est.W_r);
    }

    Eigen::VectorXd s2 = Eigen::VectorXd::Zero(n);
    contr->contract_s2_and_arg_hess(est.theta, A, opts.hessian_block_size,
                                    out_adj, s2, arg_adj_out);
    const Eigen::VectorXd v = A * s2;
    contr->contract_arg_direct_and_implicit(est.theta, v, out_adj, arg_adj_out);

    const Eigen::VectorXd rhs = (Eigen::MatrixXd::Identity(n, n) - R * K) * s2;
    const Eigen::MatrixXd K_adj =
        out_adj * (0.5 * est.a * est.a.transpose() - 0.5 * R +
                   rhs * est.theta_grad.transpose());
    cov.vjp(K_adj);
  }

  if (est_out != nullptr) *est_out = std::move(est);
  return lmd;
}

// ---- Built-in analytical likelihoods (pure double, overflow-safe) ---------

class BuiltinLikelihood final : public LikelihoodPrimal,
                                public LikelihoodContractions {
 public:
  BuiltinLikelihood(mir::LaplaceLikelihood kind, const double* y_d, size_t n_y,
                    const double* idx_d, const double* mean_d, size_t n_theta,
                    double phi)
      : kind_(kind),
        n_y_(n_y),
        n_theta_(n_theta),
        phi_(phi),
        mean_(Eigen::Map<const Eigen::VectorXd>(mean_d, (Eigen::Index)n_theta)),
        n_per_grp_(n_theta, 0.0),
        c_per_grp_(n_theta, 0.0),
        y_(n_y, 0),
        grp_(n_y, 0) {
    if (kind_ == mir::LaplaceLikelihood::NegBinomial2Log &&
        (!(phi_ > 0.0) || !std::isfinite(phi_)))
      throw std::domain_error(
          "laplace_marginal_neg_binomial_2_log: phi must be positive finite");
    for (size_t j = 0; j < n_y_; ++j) {
      const double idx_v = idx_d[j];
      const double y_v = y_d[j];
      if (!std::isfinite(idx_v) || idx_v < 1.0 || idx_v > (double)n_theta_ ||
          std::floor(idx_v) != idx_v)
        throw std::domain_error("laplace_marginal: y_index out of bounds");
      if (!std::isfinite(y_v) || std::floor(y_v) != y_v)
        throw std::domain_error("laplace_marginal: y must be integer-valued");
      const int64_t gi = static_cast<int64_t>(idx_v) - 1;
      const int64_t yj = static_cast<int64_t>(y_v);
      if ((kind_ == mir::LaplaceLikelihood::PoissonLog ||
           kind_ == mir::LaplaceLikelihood::NegBinomial2Log) &&
          yj < 0)
        throw std::domain_error("laplace_marginal: count y must be >= 0");
      y_[j] = yj;
      grp_[j] = (size_t)gi;
      n_per_grp_[(size_t)gi] += 1.0;
      c_per_grp_[(size_t)gi] += static_cast<double>(yj);
    }
    if (kind_ == mir::LaplaceLikelihood::PoissonLog) {
      poisson_const_ = 0.0;
      for (size_t j = 0; j < n_y_; ++j)
        poisson_const_ -= std::lgamma(static_cast<double>(y_[j]) + 1.0);
    } else if (kind_ == mir::LaplaceLikelihood::NegBinomial2Log) {
      log_phi_ = std::log(phi_);
      digamma_phi_ = stan::math::digamma(phi_);
      nb_const_ = 0.0;
      nb_digamma_shifted_ = 0.0;
      const double lg_phi = std::lgamma(phi_);
      for (size_t j = 0; j < n_y_; ++j) {
        const int64_t yi = y_[j];
        const double yj = static_cast<double>(yi);
        nb_const_ -= std::lgamma(yj + 1.0);
        if (phi_ >= 1e4 * std::max(1.0, yj)) {
          // Exact Pochhammer sum for small y; 4-term Faulhaber expansion for
          // large y with phi >= 1e4 * y (truncation error <= (y/phi)^5 <=
          // 1e-20).
          if (yi <= 64) {
            for (int64_t k = 0; k < yi; ++k) {
              const double kd = static_cast<double>(k);
              nb_const_ += std::log1p(kd / phi_);
              nb_digamma_shifted_ -= kd / (phi_ * (phi_ + kd));
            }
          } else {
            const double n = yj - 1.0;
            const double n1 = yj;
            const double s1 = 0.5 * n * n1;
            const double s2 = s1 * (2.0 * n + 1.0) / 3.0;
            const double s3 = s1 * s1;
            const double s4 = s2 * (3.0 * n * n + 3.0 * n - 1.0) / 5.0;
            const double t = 1.0 / phi_;
            const double t2 = t * t;
            const double t3 = t2 * t;
            const double t4 = t2 * t2;
            nb_const_ +=
                s1 * t - 0.5 * s2 * t2 + (1.0 / 3.0) * s3 * t3 - 0.25 * s4 * t4;
            nb_digamma_shifted_ -= t * (s1 * t - s2 * t2 + s3 * t3 - s4 * t4);
          }
        } else {
          nb_const_ += (std::lgamma(yj + phi_) - lg_phi) - yj * log_phi_;
          nb_digamma_shifted_ +=
              (stan::math::digamma(yj + phi_) - digamma_phi_) - yj / phi_;
        }
      }
    }
  }

  struct GroupTerms {
    double ll = 0.0;
    double g = 0.0;
    double w = 0.0;
    double l3 = 0.0;
    double w_phi = 0.0;
  };

  // Single per-group scalar primitive across value/grad (Order=1),
  // negative Hessian diagonal (Order=2), and third derivative (Order=3).
  // Compile-time Order eliminates unused derivative terms.
  template <int Order>
  GroupTerms eval_group(double ni, double ci, double u) const {
    GroupTerms out;
    if (kind_ == mir::LaplaceLikelihood::BernoulliLogit) {
      const double p = inv_logit_safe(u);
      if constexpr (Order == 1) {
        out.ll = ci * u - ni * log1p_exp_safe(u);
        out.g = ci - ni * p;
      } else {
        const double q = inv_logit_safe(-u);
        if constexpr (Order == 2) {
          out.w = ni * p * q;
        } else {
          out.l3 = -ni * p * q * (1.0 - 2.0 * p);
        }
      }
      return out;
    }
    if (kind_ == mir::LaplaceLikelihood::PoissonLog) {
      const double mu = std::exp(u);
      if constexpr (Order == 1) {
        out.ll = ci * u - ni * mu;
        out.g = ci - ni * mu;
      } else if constexpr (Order == 2) {
        out.w = ni * mu;
      } else {
        out.l3 = -ni * mu;
      }
      return out;
    }
    // NegBinomial2Log (overflow- and cancellation-safe formulation).
    const double d = u - log_phi_;
    const double r = inv_logit_safe(d);
    const double ni_phi = ni * phi_;
    const bool phi_huge = !std::isfinite(ni_phi);
    const double mu = phi_huge ? std::exp(u) : 0.0;
    const double ni_phi_r =
        phi_huge ? (ni * mu / (1.0 + mu / phi_)) : (ni_phi * r);
    if constexpr (Order == 1) {
      const double neg_l1pe_d = -log1p_exp_safe(d);
      const double ni_phi_neg_l1pe =
          (phi_huge && d < -37.0) ? (-ni * mu) : (ni_phi * neg_l1pe_d);
      out.ll = ci * (u + neg_l1pe_d) + ni_phi_neg_l1pe;
      out.g = ci - (ci * r + ni_phi_r);
    } else {
      const double q = inv_logit_safe(-d);
      if constexpr (Order == 2) {
        out.w = (ci * r + ni_phi_r) * q;
      } else {
        const double one_m_2r = 1.0 - 2.0 * r;
        out.l3 = -(ci * r + ni_phi_r) * q * one_m_2r;
        out.w_phi = 2.0 * ni * r * r * q - ci * r * q * one_m_2r / phi_;
      }
    }
    return out;
  }

  double value_and_grad(const Eigen::VectorXd& theta,
                        Eigen::VectorXd& g_theta) override {
    g_theta.setZero((Eigen::Index)n_theta_);
    double ll =
        (kind_ == mir::LaplaceLikelihood::PoissonLog)
            ? poisson_const_
            : (kind_ == mir::LaplaceLikelihood::NegBinomial2Log ? nb_const_
                                                                : 0.0);
    for (size_t i = 0; i < n_theta_; ++i) {
      const double ni = n_per_grp_[i];
      if (ni == 0.0) continue;
      const double u = theta[(Eigen::Index)i] + mean_[(Eigen::Index)i];
      const GroupTerms t = eval_group<1>(ni, c_per_grp_[i], u);
      ll += t.ll;
      g_theta[(Eigen::Index)i] = t.g;
    }
    return ll;
  }

  void neg_hessian_diag(const Eigen::VectorXd& theta,
                        Eigen::VectorXd& W_diag) override {
    W_diag.setZero((Eigen::Index)n_theta_);
    for (size_t i = 0; i < n_theta_; ++i) {
      const double ni = n_per_grp_[i];
      if (ni == 0.0) continue;
      const double u = theta[(Eigen::Index)i] + mean_[(Eigen::Index)i];
      W_diag[(Eigen::Index)i] = eval_group<2>(ni, c_per_grp_[i], u).w;
    }
  }

  void neg_hessian_blocks(const Eigen::VectorXd& theta, int /*block_size*/,
                          Eigen::SparseMatrix<double>& W_block) override {
    Eigen::VectorXd w_diag(n_theta_);
    neg_hessian_diag(theta, w_diag);
    W_block.resize((Eigen::Index)n_theta_, (Eigen::Index)n_theta_);
    W_block.reserve((Eigen::Index)n_theta_);
    for (size_t i = 0; i < n_theta_; ++i)
      if (w_diag[(Eigen::Index)i] != 0.0)
        W_block.insert((Eigen::Index)i, (Eigen::Index)i) =
            w_diag[(Eigen::Index)i];
    W_block.makeCompressed();
  }

  // arg_adj_out layout: [0..n_theta-1] = mean_adj, [n_theta] = phi_adj.
  void contract_s2_and_arg_hess(const Eigen::VectorXd& theta,
                                const Eigen::MatrixXd& A, int /*block_size*/,
                                double out_adj, Eigen::VectorXd& s2,
                                double* arg_adj_out) override {
    s2.setZero((Eigen::Index)n_theta_);
    double phi_w_term = 0.0;
    for (size_t i = 0; i < n_theta_; ++i) {
      const double ni = n_per_grp_[i];
      if (ni == 0.0) continue;
      const double ci = c_per_grp_[i];
      const double u = theta[(Eigen::Index)i] + mean_[(Eigen::Index)i];
      const double aii = A((Eigen::Index)i, (Eigen::Index)i);
      const GroupTerms t = eval_group<3>(ni, ci, u);
      if (kind_ == mir::LaplaceLikelihood::NegBinomial2Log) {
        phi_w_term += -0.5 * aii * t.w_phi;
      }
      // dW/dtheta_i = -l3 -> s2[i] = -0.5 * A_ii * (-l3) = 0.5 * A_ii * l3.
      s2[(Eigen::Index)i] = 0.5 * aii * t.l3;
    }
    // For mean shift symmetry: dW/dmean_i = dW/dtheta_i, so mean_adj gets
    // out_adj * s2[i] here.
    if (arg_adj_out != nullptr) {
      for (size_t i = 0; i < n_theta_; ++i)
        arg_adj_out[i] += out_adj * s2[(Eigen::Index)i];
      if (kind_ == mir::LaplaceLikelihood::NegBinomial2Log)
        arg_adj_out[n_theta_] += out_adj * phi_w_term;
    }
  }

  void contract_arg_direct_and_implicit(const Eigen::VectorXd& theta,
                                        const Eigen::VectorXd& v,
                                        double out_adj,
                                        double* arg_adj_out) override {
    if (arg_adj_out == nullptr) return;
    double ell_phi = (kind_ == mir::LaplaceLikelihood::NegBinomial2Log)
                         ? nb_digamma_shifted_
                         : 0.0;
    double v_gphi = 0.0;
    for (size_t i = 0; i < n_theta_; ++i) {
      const double ni = n_per_grp_[i];
      if (ni == 0.0) continue;
      const double ci = c_per_grp_[i];
      const double u = theta[(Eigen::Index)i] + mean_[(Eigen::Index)i];
      const double vi = v[(Eigen::Index)i];
      double g = 0.0, w = 0.0;
      if (kind_ == mir::LaplaceLikelihood::BernoulliLogit) {
        const double p = inv_logit_safe(u);
        const double q = inv_logit_safe(-u);
        g = ci - ni * p;
        w = ni * p * q;
      } else if (kind_ == mir::LaplaceLikelihood::PoissonLog) {
        const double mu = std::exp(u);
        g = ci - ni * mu;
        w = ni * mu;
      } else {
        const double d = u - log_phi_;
        const double r = inv_logit_safe(d);
        const double q = inv_logit_safe(-d);
        const double ni_phi = ni * phi_;
        const bool phi_huge = !std::isfinite(ni_phi);
        const double mu = phi_huge ? std::exp(u) : 0.0;
        const double ni_phi_r =
            phi_huge ? (ni * mu / (1.0 + mu / phi_)) : (ni_phi * r);
        g = ci - (ci * r + ni_phi_r);
        w = (ci * r + ni_phi_r) * q;
        double r_minus_l1pe = 0.0;
        if (d < -4.0) {
          const double x = std::exp(d);
          const double x2 = x * x;
          r_minus_l1pe =
              -x2 * (0.5 - (2.0 / 3.0) * x + 0.75 * x2 - 0.8 * x2 * x);
        } else {
          r_minus_l1pe = r - log1p_exp_safe(d);
        }
        ell_phi += ni * r_minus_l1pe + ci * r / phi_;
        const double g_phi = -ni * r * r + ci * r * q / phi_;
        v_gphi += vi * g_phi;
      }
      // d(ll)/dmean_i = g, d(g_i)/dmean_i = -w -> mean_adj += out_adj * (g -
      // w*v).
      arg_adj_out[i] += out_adj * (g - w * vi);
    }
    if (kind_ == mir::LaplaceLikelihood::NegBinomial2Log)
      arg_adj_out[n_theta_] += out_adj * (ell_phi + v_gphi);
  }

 private:
  mir::LaplaceLikelihood kind_;
  size_t n_y_;
  size_t n_theta_;
  double phi_;
  double log_phi_ = 0.0;
  double digamma_phi_ = 0.0;
  double poisson_const_ = 0.0;
  double nb_const_ = 0.0;
  double nb_digamma_shifted_ = 0.0;
  Eigen::VectorXd mean_;
  std::vector<double> n_per_grp_;
  std::vector<double> c_per_grp_;
  std::vector<int64_t> y_;
  std::vector<size_t> grp_;
};

// ---- General user-defined likelihood (High -> Tangent -> Reverse) ---------

class GeneralLikelihood final : public LikelihoodPrimal,
                                public LikelihoodContractions {
 public:
  GeneralLikelihood(const LaplaceGeneralPrograms& progs,
                    const double* raw_eta_ptr, int64_t raw_eta_len,
                    ir::StanLirRunner* primal_r, ir::StanLirRunner* jvp_r,
                    ir::StanLirRunner* h2_r)
      : p_(progs),
        primal_owned_(primal_r ? nullptr
                               : std::make_unique<ir::StanLirRunner>(
                                     progs.primal, /*allow_native=*/false)),
        jvp_owned_(jvp_r ? nullptr
                         : std::make_unique<ir::StanLirRunner>(
                               progs.jvp, /*allow_native=*/false)),
        h2_owned_((h2_r || !progs.h2) ? nullptr
                                      : std::make_unique<ir::StanLirRunner>(
                                            progs.h2, /*allow_native=*/false)),
        primal_(primal_r ? primal_r : primal_owned_.get()),
        jvp_(jvp_r ? jvp_r : jvp_owned_.get()),
        h2_(h2_r ? h2_r : h2_owned_.get()) {
    has_dyn_ = p_.primal && !p_.primal->callback.dyn_args.empty();
    if (has_dyn_) {
      int64_t hdr = 0;
      for (const ir::CallbackArgLayout& a : p_.primal->callback.dyn_args)
        hdr += a.rank;
      if (raw_eta_len < hdr + p_.n_eta)
        throw std::invalid_argument("Laplace ll_fun dynamic eta too short");
      dyn_hdr_ = raw_eta_ptr;
      eta_ptr_ = raw_eta_ptr + hdr;
      dyn_eta_ = eta_ptr_ + p_.n_eta;
      dyn_eta_len_ = raw_eta_len - hdr - p_.n_eta;
      eff_eta_len_ = p_.n_eta + dyn_eta_len_;
    } else {
      eta_ptr_ = raw_eta_ptr;
      eff_eta_len_ = p_.n_eta;
    }
  }

  int64_t eff_eta_len() const noexcept { return eff_eta_len_; }

  void run_fwd(ir::StanLirRunner* r, const double* in, double* out) const {
    if (!has_dyn_)
      r->callback_forward(in, out);
    else
      r->interp().callback_forward_dyn(in, dyn_hdr_, dyn_eta_, dyn_eta_len_,
                                       p_.primal->callback.dyn_args, out);
  }
  void run_bwd(ir::StanLirRunner* r, const double* seed, double* grad,
               double* dyn_grad) const {
    if (!has_dyn_)
      r->callback_backward(seed, grad);
    else
      r->interp().callback_backward_dyn(seed, grad, dyn_grad, dyn_hdr_,
                                        dyn_eta_len_,
                                        p_.primal->callback.dyn_args);
  }

  double value_and_grad(const Eigen::VectorXd& theta,
                        Eigen::VectorXd& g_theta) override {
    primal_in_.assign((size_t)p_.primal_in_len, 0.0);
    fill_base(primal_in_, theta);
    double out = 0.0;
    run_fwd(primal_, primal_in_.data(), &out);
    primal_grad_.assign((size_t)p_.primal_in_len, 0.0);
    const double seed = 1.0;
    run_bwd(primal_, &seed, primal_grad_.data(), nullptr);
    g_theta = Eigen::Map<const Eigen::VectorXd>(
        primal_grad_.data() + p_.theta_off, (Eigen::Index)p_.n_theta);
    return out;
  }

  void neg_hessian_diag(const Eigen::VectorXd& theta,
                        Eigen::VectorXd& W_diag) override {
    jvp_in_.assign((size_t)p_.jvp_in_len, 0.0);
    fill_base(jvp_in_, theta);
    std::fill_n(jvp_in_.data() + p_.jvp_v1_off, (size_t)p_.n_theta, 1.0);
    double out = 0.0;
    run_fwd(jvp_, jvp_in_.data(), &out);
    jvp_grad_.assign((size_t)p_.jvp_in_len, 0.0);
    const double seed = 1.0;
    run_bwd(jvp_, &seed, jvp_grad_.data(), nullptr);
    W_diag = -Eigen::Map<const Eigen::VectorXd>(jvp_grad_.data() + p_.theta_off,
                                                (Eigen::Index)p_.n_theta);
  }

  void neg_hessian_blocks(const Eigen::VectorXd& theta, int block_size,
                          Eigen::SparseMatrix<double>& W_block) override {
    const Eigen::Index n = (Eigen::Index)p_.n_theta;
    const int n_blocks = static_cast<int>(n) / block_size;
    W_block.resize(n, n);
    trips_.clear();
    trips_.reserve((size_t)n * (size_t)block_size);
    jvp_in_.assign((size_t)p_.jvp_in_len, 0.0);
    jvp_grad_.assign((size_t)p_.jvp_in_len, 0.0);
    const double seed = 1.0;
    for (int r = 0; r < block_size; ++r) {
      fill_base(jvp_in_, theta);
      std::fill_n(jvp_in_.data() + p_.jvp_v1_off, (size_t)p_.n_theta, 0.0);
      for (int k = 0; k < n_blocks; ++k)
        jvp_in_[(size_t)p_.jvp_v1_off + (size_t)(k * block_size + r)] = 1.0;
      double out = 0.0;
      run_fwd(jvp_, jvp_in_.data(), &out);
      std::fill(jvp_grad_.begin(), jvp_grad_.end(), 0.0);
      run_bwd(jvp_, &seed, jvp_grad_.data(), nullptr);
      for (int k = 0; k < n_blocks; ++k) {
        const int base = k * block_size;
        for (int i = 0; i < block_size; ++i) {
          trips_.emplace_back(
              base + i, base + r,
              -jvp_grad_[(size_t)p_.theta_off + (size_t)(base + i)]);
        }
      }
    }
    W_block.setFromTriplets(trips_.begin(), trips_.end());
  }

  void contract_s2_and_arg_hess(const Eigen::VectorXd& theta,
                                const Eigen::MatrixXd& A, int block_size,
                                double out_adj, Eigen::VectorXd& s2,
                                double* arg_adj_out) override {
    if (!h2_)
      throw std::logic_error(
          "GeneralLikelihood: missing second-order tangent program");
    const Eigen::Index n = (Eigen::Index)p_.n_theta;
    const int n_blocks = static_cast<int>(n) / block_size;
    sum_theta_.setZero(n);
    sum_eta_.assign((size_t)std::max<int64_t>(0, eff_eta_len_), 0.0);
    dyn_g_.assign((size_t)std::max<int64_t>(0, dyn_eta_len_), 0.0);
    h2_in_.assign((size_t)p_.h2_in_len, 0.0);
    h2_grad_.assign((size_t)p_.h2_in_len, 0.0);
    const double seed = 1.0;
    for (int r = 0; r < block_size; ++r) {
      fill_base(h2_in_, theta);
      std::fill_n(h2_in_.data() + p_.h2_v1_off, (size_t)p_.n_theta, 0.0);
      std::fill_n(h2_in_.data() + p_.h2_v2_off, (size_t)p_.n_theta, 0.0);
      for (int k = 0; k < n_blocks; ++k) {
        const int base = k * block_size;
        h2_in_[(size_t)p_.h2_v1_off + (size_t)(base + r)] = 1.0;
        for (int i = 0; i < block_size; ++i)
          h2_in_[(size_t)p_.h2_v2_off + (size_t)(base + i)] =
              A(base + i, base + r);
      }
      double out = 0.0;
      run_fwd(h2_, h2_in_.data(), &out);
      std::fill(h2_grad_.begin(), h2_grad_.end(), 0.0);
      if (has_dyn_ && !dyn_g_.empty())
        std::fill(dyn_g_.begin(), dyn_g_.end(), 0.0);
      run_bwd(h2_, &seed, h2_grad_.data(),
              (has_dyn_ && !dyn_g_.empty()) ? dyn_g_.data() : nullptr);
      sum_theta_ +=
          Eigen::Map<const Eigen::VectorXd>(h2_grad_.data() + p_.theta_off, n);
      if (p_.n_eta > 0 && p_.eta_off >= 0) {
        for (int64_t j = 0; j < p_.n_eta; ++j)
          sum_eta_[(size_t)j] += h2_grad_[(size_t)p_.eta_off + (size_t)j];
      }
      if (has_dyn_) {
        for (int64_t j = 0; j < dyn_eta_len_; ++j)
          sum_eta_[(size_t)(p_.n_eta + j)] += dyn_g_[(size_t)j];
      }
    }
    // Corrected RoFoF factor-of-2:
    //   grad_theta(sum_r v_r^T H w_r) = 2 * s2  => s2 = 0.5 * grad_theta
    //   grad_eta(sum_r v_r^T H w_r)   = -tr(A W_eta) => -0.5*tr = 0.5*grad_eta
    s2 = 0.5 * sum_theta_;
    if (arg_adj_out != nullptr && eff_eta_len_ > 0) {
      for (int64_t j = 0; j < eff_eta_len_; ++j)
        arg_adj_out[j] += out_adj * (0.5 * sum_eta_[(size_t)j]);
    }
  }

  void contract_arg_direct_and_implicit(const Eigen::VectorXd& theta,
                                        const Eigen::VectorXd& v,
                                        double out_adj,
                                        double* arg_adj_out) override {
    if (arg_adj_out == nullptr || eff_eta_len_ <= 0) return;
    const double seed = 1.0;
    dyn_g_.assign((size_t)std::max<int64_t>(0, dyn_eta_len_), 0.0);
    {
      primal_in_.assign((size_t)p_.primal_in_len, 0.0);
      fill_base(primal_in_, theta);
      double out = 0.0;
      run_fwd(primal_, primal_in_.data(), &out);
      primal_grad_.assign((size_t)p_.primal_in_len, 0.0);
      run_bwd(primal_, &seed, primal_grad_.data(),
              (has_dyn_ && !dyn_g_.empty()) ? dyn_g_.data() : nullptr);
      for (int64_t j = 0; j < p_.n_eta; ++j)
        arg_adj_out[j] +=
            out_adj * primal_grad_[(size_t)p_.eta_off + (size_t)j];
      if (has_dyn_)
        for (int64_t j = 0; j < dyn_eta_len_; ++j)
          arg_adj_out[p_.n_eta + j] += out_adj * dyn_g_[(size_t)j];
    }
    {
      jvp_in_.assign((size_t)p_.jvp_in_len, 0.0);
      fill_base(jvp_in_, theta);
      std::copy_n(v.data(), (size_t)p_.n_theta, jvp_in_.data() + p_.jvp_v1_off);
      double out = 0.0;
      run_fwd(jvp_, jvp_in_.data(), &out);
      jvp_grad_.assign((size_t)p_.jvp_in_len, 0.0);
      if (has_dyn_ && !dyn_g_.empty())
        std::fill(dyn_g_.begin(), dyn_g_.end(), 0.0);
      run_bwd(jvp_, &seed, jvp_grad_.data(),
              (has_dyn_ && !dyn_g_.empty()) ? dyn_g_.data() : nullptr);
      for (int64_t j = 0; j < p_.n_eta; ++j)
        arg_adj_out[j] += out_adj * jvp_grad_[(size_t)p_.eta_off + (size_t)j];
      if (has_dyn_)
        for (int64_t j = 0; j < dyn_eta_len_; ++j)
          arg_adj_out[p_.n_eta + j] += out_adj * dyn_g_[(size_t)j];
    }
  }

 private:
  void fill_base(std::vector<double>& in, const Eigen::VectorXd& theta) const {
    std::copy_n(theta.data(), (size_t)p_.n_theta, in.data() + p_.theta_off);
    if (p_.n_eta > 0 && p_.eta_off >= 0 && eta_ptr_ != nullptr) {
      std::copy_n(eta_ptr_, (size_t)p_.n_eta, in.data() + p_.eta_off);
    }
    if (p_.n_xr > 0 && p_.xr_off >= 0 && !p_.x_r.empty()) {
      std::copy_n(p_.x_r.data(), (size_t)p_.n_xr, in.data() + p_.xr_off);
    }
  }

  const LaplaceGeneralPrograms& p_;
  bool has_dyn_ = false;
  const double* dyn_hdr_ = nullptr;
  const double* eta_ptr_ = nullptr;
  const double* dyn_eta_ = nullptr;
  int64_t dyn_eta_len_ = 0;
  int64_t eff_eta_len_ = 0;
  std::unique_ptr<ir::StanLirRunner> primal_owned_;
  std::unique_ptr<ir::StanLirRunner> jvp_owned_;
  std::unique_ptr<ir::StanLirRunner> h2_owned_;
  ir::StanLirRunner* primal_;
  ir::StanLirRunner* jvp_;
  ir::StanLirRunner* h2_;
  mutable std::vector<double> primal_in_, primal_grad_;
  mutable std::vector<double> jvp_in_, jvp_grad_;
  mutable std::vector<double> h2_in_, h2_grad_;
  mutable std::vector<double> sum_eta_, dyn_g_;
  mutable Eigen::VectorXd sum_theta_;
  mutable std::vector<Eigen::Triplet<double>> trips_;
};

// ---- Kernel state and covariance CallbackRunner wrapper -------------------

struct LaplaceState final : KernelState {
  CallbackRunner cb;
  std::unique_ptr<ir::StanLirRunner> ll_primal;
  std::unique_ptr<ir::StanLirRunner> ll_jvp;
  std::unique_ptr<ir::StanLirRunner> ll_h2;
  // Stashed from forward for backward:
  double mean_adj_cached = 0.0;
  std::vector<double>
      arg_adj;  // [mean_adj..., (optional phi_adj)] or [eta_adj...]
  std::vector<double> cov_theta_adj;
};

struct CovarianceCallbackProvider final : CovarianceProvider {
  CovarianceCallbackProvider(CallbackRunner& cb, const LaplaceMarginalSpec& s,
                             const double* raw_th_ptr, int64_t raw_th_len,
                             bool need_grad, std::vector<double>& th_adj_out)
      : cb_(cb), spec_(s), need_grad_(need_grad), th_adj_out_(th_adj_out) {
    cb_.bind(spec_.prog);
    const auto& L = cb_.program().callback;
    int64_t th_len = raw_th_len;
    th_ptr_ = cb_.bind_dyn_theta(raw_th_ptr, raw_th_len, &th_len);
    has_dyn_ = !L.dyn_args.empty();
    eff_th_len_ = has_dyn_ ? th_len : spec_.cov_theta_len;
    const size_t off_theta = (size_t)(1 + L.n_y + L.n_yp);
    const size_t off_xr = off_theta + (size_t)L.n_theta;
    const size_t total_in = off_xr + (size_t)L.n_xr;
    packed_.assign(total_in, 0.0);
    // Dummy leading t = 0, y = 0 (each length 1).
    if (L.n_theta > 0 && th_ptr_ != nullptr) {
      std::copy_n(th_ptr_, (size_t)L.n_theta, packed_.data() + off_theta);
    }
    if (!spec_.x_r.empty()) {
      std::copy(spec_.x_r.begin(), spec_.x_r.end(), packed_.data() + off_xr);
    }
    k_flat_.assign((size_t)(spec_.n_theta * spec_.n_theta), 0.0);
  }

  void eval(Eigen::MatrixXd& K) override {
    if (need_grad_) {
      cb_.forward(packed_.data(), k_flat_.data());
    } else {
      cb_.in = packed_;
      cb_.values(k_flat_.data());
    }
    K = Eigen::Map<const Eigen::MatrixXd>(k_flat_.data(),
                                          (Eigen::Index)spec_.n_theta,
                                          (Eigen::Index)spec_.n_theta);
  }

  void vjp(const Eigen::MatrixXd& K_adj) override {
    if (!need_grad_ || eff_th_len_ <= 0) return;
    const auto& L = cb_.program().callback;
    const size_t off_theta = (size_t)(1 + L.n_y + L.n_yp);
    const size_t total_in = off_theta + (size_t)L.n_theta + (size_t)L.n_xr;
    std::vector<double> grad(total_in, 0.0);
    if (has_dyn_) {
      cb_.dyn_grad_buf.assign(static_cast<size_t>(cb_.dyn_theta_len), 0.0);
      cb_.dyn_theta_grad =
          cb_.dyn_grad_buf.empty() ? nullptr : cb_.dyn_grad_buf.data();
    } else {
      cb_.dyn_theta_grad = nullptr;
    }
    cb_.backward(K_adj.data(), grad.data());
    th_adj_out_.assign((size_t)eff_th_len_, 0.0);
    if (L.n_theta > 0)
      std::copy_n(grad.data() + off_theta, (size_t)L.n_theta,
                  th_adj_out_.data());
    if (has_dyn_ && !cb_.dyn_grad_buf.empty())
      std::copy(cb_.dyn_grad_buf.begin(), cb_.dyn_grad_buf.end(),
                th_adj_out_.data() + L.n_theta);
  }

 private:
  CallbackRunner& cb_;
  const LaplaceMarginalSpec& spec_;
  const double* th_ptr_ = nullptr;
  bool need_grad_;
  bool has_dyn_ = false;
  int64_t eff_th_len_ = 0;
  std::vector<double>& th_adj_out_;
  std::vector<double> packed_;
  std::vector<double> k_flat_;
};

void unpack_inputs(const KernelCtx& ctx, const LaplaceMarginalSpec& spec,
                   const double*& y_ptr, const double*& idx_ptr,
                   const double*& mean_ptr, const double*& phi_ptr,
                   const double*& cov_th_ptr, int64_t& cov_th_len,
                   Options& opts) {
  int k = 0;
  const auto& yi = ctx.in[k++];
  y_ptr = yi.data;
  idx_ptr = yi.data ? yi.data + spec.n_y : nullptr;
  mean_ptr = ctx.in[k++].data;
  phi_ptr = spec.has_phi ? ctx.in[k++].data : nullptr;
  const auto& ctrl = ctx.in[k++];
  opts.hessian_block_size = static_cast<int>(ctrl.data[0]);
  if (spec.with_tol) {
    opts.tolerance = ctrl.data[1];
    opts.max_num_steps = static_cast<int>(ctrl.data[2]);
    opts.solver = static_cast<int>(ctrl.data[3]);
    opts.max_steps_line_search = static_cast<int>(ctrl.data[4]);
    opts.allow_fallthrough = ctrl.data[5] > 0.0;
    const auto& t0 = ctx.in[k++];
    opts.has_init_theta = true;
    opts.theta_0 =
        Eigen::Map<const Eigen::VectorXd>(t0.data, (Eigen::Index)t0.len);
  }
  const bool has_cov = (spec.cov_theta_len > 0 ||
                        (spec.prog && !spec.prog->callback.dyn_args.empty())) &&
                       k < ctx.n_in;
  cov_th_ptr = has_cov ? ctx.in[k].data : nullptr;
  cov_th_len = has_cov ? ctx.in[k].len : 0;
}

void unpack_general_inputs(const KernelCtx& ctx,
                           const LaplaceMarginalSpec& spec,
                           const double*& eta_ptr, int64_t& eta_len,
                           const double*& cov_th_ptr, int64_t& cov_th_len,
                           Options& opts) {
  int k = 0;
  const auto& ctrl = ctx.in[k++];
  opts.hessian_block_size = static_cast<int>(ctrl.data[0]);
  if (spec.with_tol) {
    opts.tolerance = ctrl.data[1];
    opts.max_num_steps = static_cast<int>(ctrl.data[2]);
    opts.solver = static_cast<int>(ctrl.data[3]);
    opts.max_steps_line_search = static_cast<int>(ctrl.data[4]);
    opts.allow_fallthrough = ctrl.data[5] > 0.0;
    const auto& t0 = ctx.in[k++];
    opts.has_init_theta = true;
    opts.theta_0 =
        Eigen::Map<const Eigen::VectorXd>(t0.data, (Eigen::Index)t0.len);
  }
  const bool has_eta = (spec.ll_eta_len > 0 ||
                        (spec.ll_progs && spec.ll_progs->primal &&
                         !spec.ll_progs->primal->callback.dyn_args.empty())) &&
                       k < ctx.n_in;
  eta_ptr = has_eta ? ctx.in[k].data : nullptr;
  eta_len = has_eta ? ctx.in[k].len : 0;
  if (has_eta) ++k;
  const bool has_cov = (spec.cov_theta_len > 0 ||
                        (spec.prog && !spec.prog->callback.dyn_args.empty())) &&
                       k < ctx.n_in;
  cov_th_ptr = has_cov ? ctx.in[k].data : nullptr;
  cov_th_len = has_cov ? ctx.in[k].len : 0;
}

KernelState* make_laplace_state(const KernelShape& /*shape*/) {
  return new LaplaceState();
}

void ensure_ll_runners(LaplaceState* state,
                       const LaplaceGeneralPrograms& progs) {
  if (!state) return;
  if (!state->ll_primal && progs.primal)
    state->ll_primal = std::make_unique<ir::StanLirRunner>(progs.primal, false);
  if (!state->ll_jvp && progs.jvp)
    state->ll_jvp = std::make_unique<ir::StanLirRunner>(progs.jvp, false);
  if (!state->ll_h2 && progs.h2)
    state->ll_h2 = std::make_unique<ir::StanLirRunner>(progs.h2, false);
}

void laplace_marginal_fwd(KernelCtx& ctx) {
  const auto& spec = *static_cast<const LaplaceMarginalSpec*>(ctx.udata);
  if (!spec.prog) missing_callback_program("laplace_marginal");
  auto* state = static_cast<LaplaceState*>(ctx.state);
  CallbackRunner local_cb;
  CallbackRunner& cb = state ? state->cb : local_cb;
  const bool need_grad = (ctx.variant != 0) && (state != nullptr);

  if (spec.ll_progs) {
    const double *eta_ptr = nullptr, *cov_th_ptr = nullptr;
    int64_t eta_len = 0, cov_th_len = 0;
    Options opts;
    unpack_general_inputs(ctx, spec, eta_ptr, eta_len, cov_th_ptr, cov_th_len,
                          opts);
    ensure_ll_runners(state, *spec.ll_progs);
    GeneralLikelihood lik(*spec.ll_progs, eta_ptr, eta_len,
                          state ? state->ll_primal.get() : nullptr,
                          state ? state->ll_jvp.get() : nullptr,
                          state ? state->ll_h2.get() : nullptr);
    std::vector<double> arg_adj((size_t)std::max<int64_t>(0, lik.eff_eta_len()),
                                0.0);
    std::vector<double> cov_adj;
    CovarianceCallbackProvider cov(cb, spec, cov_th_ptr, cov_th_len, need_grad,
                                   cov_adj);
    const double lmd = laplace_marginal_value_and_grad(
        cov, lik, need_grad ? &lik : nullptr, opts, need_grad ? 1.0 : 0.0,
        (need_grad && !arg_adj.empty()) ? arg_adj.data() : nullptr, nullptr);
    ctx.out.data[0] = lmd;
    if (state != nullptr) {
      state->arg_adj = std::move(arg_adj);
      state->cov_theta_adj = std::move(cov_adj);
    }
    return;
  }

  const double *y_ptr = nullptr, *idx_ptr = nullptr, *mean_ptr = nullptr,
               *phi_ptr = nullptr, *cov_th_ptr = nullptr;
  int64_t cov_th_len = 0;
  Options opts;
  unpack_inputs(ctx, spec, y_ptr, idx_ptr, mean_ptr, phi_ptr, cov_th_ptr,
                cov_th_len, opts);

  std::vector<double> arg_adj((size_t)spec.n_theta + (spec.has_phi ? 1 : 0),
                              0.0);
  std::vector<double> cov_adj;
  CovarianceCallbackProvider cov(cb, spec, cov_th_ptr, cov_th_len, need_grad,
                                 cov_adj);
  BuiltinLikelihood lik(spec.likelihood, y_ptr, (size_t)spec.n_y, idx_ptr,
                        mean_ptr, (size_t)spec.n_theta,
                        phi_ptr ? phi_ptr[0] : 0.0);
  const double lmd = laplace_marginal_value_and_grad(
      cov, lik, need_grad ? &lik : nullptr, opts, need_grad ? 1.0 : 0.0,
      need_grad ? arg_adj.data() : nullptr, nullptr);
  ctx.out.data[0] = lmd;
  if (state != nullptr) {
    state->arg_adj = std::move(arg_adj);
    state->cov_theta_adj = std::move(cov_adj);
  }
}

void laplace_marginal_bwd(KernelCtx& ctx) {
  const auto& spec = *static_cast<const LaplaceMarginalSpec*>(ctx.udata);
  const auto* state = static_cast<const LaplaceState*>(ctx.state);
  if (!state) return;
  const double out_adj = ctx.out_adj;
  if (spec.ll_progs) {
    int k = 1;               // skip controls
    if (spec.with_tol) k++;  // skip theta_0
    const bool has_eta = spec.ll_eta_len > 0 ||
                         (spec.ll_progs && spec.ll_progs->primal &&
                          !spec.ll_progs->primal->callback.dyn_args.empty());
    const bool has_cov = spec.cov_theta_len > 0 ||
                         (spec.prog && !spec.prog->callback.dyn_args.empty());
    const int eta_idx = has_eta ? k++ : -1;
    const int cov_idx = has_cov ? k : -1;
    if (eta_idx >= 0 && (ctx.variant & LaplaceMarginalSpec::kEtaActive) &&
        ctx.in_adj[eta_idx].data != nullptr) {
      int64_t hdr = 0;
      if (spec.ll_progs && spec.ll_progs->primal)
        for (const ir::CallbackArgLayout& a :
             spec.ll_progs->primal->callback.dyn_args)
          hdr += a.rank;
      double* dst = ctx.in_adj[eta_idx].data + hdr;
      for (size_t i = 0; i < state->arg_adj.size(); ++i)
        dst[i] += out_adj * state->arg_adj[i];
    }
    if (cov_idx >= 0 && (ctx.variant & LaplaceMarginalSpec::kCovActive) &&
        ctx.in_adj[cov_idx].data != nullptr) {
      int64_t hdr = 0;
      if (spec.prog)
        for (const ir::CallbackArgLayout& a : spec.prog->callback.dyn_args)
          hdr += a.rank;
      double* dst = ctx.in_adj[cov_idx].data + hdr;
      for (size_t i = 0; i < state->cov_theta_adj.size(); ++i)
        dst[i] += out_adj * state->cov_theta_adj[i];
    }
    return;
  }

  int k = 1;  // skip y_and_idx
  const int mean_idx = k++;
  const int phi_idx = spec.has_phi ? k++ : -1;
  k++;                     // controls
  if (spec.with_tol) k++;  // theta_0
  const bool has_cov = spec.cov_theta_len > 0 ||
                       (spec.prog && !spec.prog->callback.dyn_args.empty());
  const int cov_idx = has_cov ? k : -1;

  if ((ctx.variant & LaplaceMarginalSpec::kMeanActive) &&
      ctx.in_adj[mean_idx].data != nullptr) {
    for (int64_t i = 0; i < spec.n_theta; ++i)
      ctx.in_adj[mean_idx].data[i] += out_adj * state->arg_adj[(size_t)i];
  }
  if (phi_idx >= 0 && (ctx.variant & LaplaceMarginalSpec::kPhiActive) &&
      ctx.in_adj[phi_idx].data != nullptr) {
    ctx.in_adj[phi_idx].data[0] +=
        out_adj * state->arg_adj[(size_t)spec.n_theta];
  }
  if (cov_idx >= 0 && (ctx.variant & LaplaceMarginalSpec::kCovActive) &&
      ctx.in_adj[cov_idx].data != nullptr) {
    int64_t hdr = 0;
    if (spec.prog)
      for (const ir::CallbackArgLayout& a : spec.prog->callback.dyn_args)
        hdr += a.rank;
    double* dst = ctx.in_adj[cov_idx].data + hdr;
    for (size_t i = 0; i < state->cov_theta_adj.size(); ++i)
      dst[i] += out_adj * state->cov_theta_adj[i];
  }
}

int64_t laplace_marginal_scratch(const KernelShape& /*shape*/) { return 0; }

void laplace_latent_rng_fwd(KernelCtx& ctx) {
  const auto& spec = *static_cast<const LaplaceMarginalSpec*>(ctx.udata);
  if (!spec.prog) missing_callback_program("laplace_latent_rng");
  if (!ctx.eval_state || !ctx.eval_state->wa_rng)
    throw std::logic_error("laplace_latent_rng: missing RNG stream");
  if (spec.ll_progs) {
    const double *eta_ptr = nullptr, *cov_th_ptr = nullptr;
    int64_t eta_len = 0, cov_th_len = 0;
    Options opts;
    unpack_general_inputs(ctx, spec, eta_ptr, eta_len, cov_th_ptr, cov_th_len,
                          opts);
    CallbackRunner cb;
    std::vector<double> unused_adj;
    CovarianceCallbackProvider cov(cb, spec, cov_th_ptr, cov_th_len, false,
                                   unused_adj);
    Eigen::MatrixXd K;
    cov.eval(K);
    GeneralLikelihood lik(*spec.ll_progs, eta_ptr, eta_len, nullptr, nullptr,
                          nullptr);
    const ModeEstimate est = find_mode(K, lik, opts);
    const Eigen::VectorXd mean_train = K * est.theta_grad;
    const Eigen::MatrixXd A = posterior_covariance(K, est);
    multi_normal_rng_draw(mean_train.data(), (size_t)mean_train.size(),
                          A.data(), (size_t)A.size(), (size_t)A.rows(),
                          (size_t)A.cols(), ctx.out.data, (size_t)ctx.out.len,
                          *ctx.eval_state->wa_rng, /*cholesky=*/false);
    return;
  }

  const double *y_ptr = nullptr, *idx_ptr = nullptr, *mean_ptr = nullptr,
               *phi_ptr = nullptr, *cov_th_ptr = nullptr;
  int64_t cov_th_len = 0;
  Options opts;
  unpack_inputs(ctx, spec, y_ptr, idx_ptr, mean_ptr, phi_ptr, cov_th_ptr,
                cov_th_len, opts);

  CallbackRunner cb;
  std::vector<double> unused_adj;
  CovarianceCallbackProvider cov(cb, spec, cov_th_ptr, cov_th_len, false,
                                 unused_adj);
  Eigen::MatrixXd K;
  cov.eval(K);
  BuiltinLikelihood lik(spec.likelihood, y_ptr, (size_t)spec.n_y, idx_ptr,
                        mean_ptr, (size_t)spec.n_theta,
                        phi_ptr ? phi_ptr[0] : 0.0);
  const ModeEstimate est = find_mode(K, lik, opts);
  const Eigen::VectorXd mean_train = K * est.theta_grad;
  const Eigen::MatrixXd A = posterior_covariance(K, est);
  multi_normal_rng_draw(mean_train.data(), (size_t)mean_train.size(), A.data(),
                        (size_t)A.size(), (size_t)A.rows(), (size_t)A.cols(),
                        ctx.out.data, (size_t)ctx.out.len,
                        *ctx.eval_state->wa_rng, /*cholesky=*/false);
}

void laplace_latent_solve_fwd(KernelCtx& ctx) {
  const auto& spec = *static_cast<const LaplaceMarginalSpec*>(ctx.udata);
  if (!spec.prog) missing_callback_program("laplace_latent_solve");
  if (!spec.ll_progs)
    throw std::logic_error("laplace_latent_solve: missing likelihood program");
  const double *eta_ptr = nullptr, *cov_th_ptr = nullptr;
  int64_t eta_len = 0, cov_th_len = 0;
  Options opts;
  unpack_general_inputs(ctx, spec, eta_ptr, eta_len, cov_th_ptr, cov_th_len,
                        opts);

  CallbackRunner cb;
  std::vector<double> unused_adj;
  CovarianceCallbackProvider cov(cb, spec, cov_th_ptr, cov_th_len, false,
                                 unused_adj);
  Eigen::MatrixXd K;
  cov.eval(K);
  GeneralLikelihood lik(*spec.ll_progs, eta_ptr, eta_len, nullptr, nullptr,
                        nullptr);
  const ModeEstimate est = find_mode(K, lik, opts);
  const Eigen::VectorXd mean_train = K * est.theta_grad;
  const Eigen::MatrixXd A = posterior_covariance(K, est);
  Eigen::LLT<Eigen::MatrixXd> llt(A);
  if (llt.info() != Eigen::Success)
    throw std::domain_error(
        "laplace_latent_solve: posterior covariance is not positive definite");
  const Eigen::MatrixXd L_A = llt.matrixL();
  const Eigen::Index n = mean_train.size();
  std::copy_n(mean_train.data(), (size_t)n, ctx.out.data);
  std::copy_n(L_A.data(), (size_t)(n * n), ctx.out.data + n);
}

}  // namespace laplace_marginal

void register_laplace_marginal_kernels() {
  register_kernel(OP_LAPLACE_MARGINAL,
                  Kernel{laplace_marginal::laplace_marginal_fwd,
                         laplace_marginal::laplace_marginal_bwd,
                         laplace_marginal::laplace_marginal_scratch,
                         laplace_marginal::make_laplace_state});
  register_kernel(OP_LAPLACE_LATENT_RNG,
                  Kernel{laplace_marginal::laplace_latent_rng_fwd, nullptr,
                         laplace_marginal::laplace_marginal_scratch, nullptr});
  register_kernel(OP_LAPLACE_LATENT_SOLVE,
                  Kernel{laplace_marginal::laplace_latent_solve_fwd, nullptr,
                         laplace_marginal::laplace_marginal_scratch, nullptr});
}

}  // namespace stanli
