#include "hmm_marginal.hpp"

#include <stanli/optable.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

using CMapMat = Eigen::Map<const Eigen::MatrixXd>;
using CMapVec = Eigen::Map<const Eigen::VectorXd>;

int64_t hmm_marginal_scratch(const KernelShape& shape) {
  if (shape.n_idata < 2) return 0;
  const int64_t states = shape.idata[0];
  const int64_t steps = shape.idata[1];
  if (states <= 0 || steps <= 0) return 0;
  if (steps > std::numeric_limits<int64_t>::max() / 2) return 0;
  const int64_t two_steps = 2 * steps;
  if (states > (std::numeric_limits<int64_t>::max() - steps - 1) / two_steps)
    return 0;
  // alphas (K * T) + omegas (K * T) + alpha_log_norms (T) + status (1)
  return two_steps * states + steps + 1;
}

// Expression-for-expression double copy of Stan Math's hmm_marginal_val.
double hmm_marginal_val_double(const Eigen::MatrixXd& omegas,
                               const Eigen::MatrixXd& Gamma_val,
                               const Eigen::VectorXd& rho_val,
                               Eigen::MatrixXd& alphas,
                               Eigen::VectorXd& alpha_log_norms,
                               double& norm_norm) {
  const int n_transitions = static_cast<int>(omegas.cols()) - 1;
  alphas.col(0) = omegas.col(0).cwiseProduct(rho_val);
  const double norm = alphas.col(0).maxCoeff();
  alphas.col(0) /= norm;
  alpha_log_norms(0) = std::log(norm);
  Eigen::MatrixXd Gamma_val_transpose = Gamma_val.transpose().eval();
  for (int n = 1; n <= n_transitions; ++n) {
    alphas.col(n) =
        omegas.col(n).cwiseProduct(Gamma_val_transpose * alphas.col(n - 1));
    const double col_norm = alphas.col(n).maxCoeff();
    alphas.col(n) /= col_norm;
    alpha_log_norms(n) = std::log(col_norm) + alpha_log_norms(n - 1);
  }
  norm_norm = alpha_log_norms(n_transitions);
  return std::log(alphas.col(n_transitions).sum()) + norm_norm;
}

void hmm_marginal_fwd_fallback(KernelCtx& ctx, int64_t states, int64_t steps) {
  const Eigen::MatrixXd Gamma_val = CMapMat(ctx.in[1].data, states, states);
  const Eigen::VectorXd rho_val = CMapVec(ctx.in[2].data, states);
  const CMapMat log_omega(ctx.in[0].data, states, steps);
  stanli::checks::hmm_check(log_omega, Gamma_val, rho_val, "hmm_marginal");
  Eigen::MatrixXd omegas(states, steps);
  for (int64_t i = 0; i < states * steps; ++i)
    omegas.data()[i] = std::exp(ctx.in[0].data[i]);
  Eigen::MatrixXd alphas(states, steps);
  Eigen::VectorXd alpha_log_norms(steps);
  double norm_norm = 0.0;
  ctx.out.data[0] = hmm_marginal_val_double(omegas, Gamma_val, rho_val, alphas,
                                            alpha_log_norms, norm_norm);
}

// Stan Math's partials for hmm_marginal (prim/prob/hmm_marginal.hpp) in
// double, expression for expression, for the inputs that the cached backward
// below refuses: no forward cache, a forward that fell back, a non-finite
// seed, or one step whose likelihood is not a normal number. Each adjoint
// gains the seed times its partial, as on Stan Math's tape. The emission
// exponentials are scalar std::exp, as Stan Math takes them from vars.
void hmm_marginal_bwd_fallback(KernelCtx& ctx) {
  using Mat = Eigen::MatrixXd;
  using Vec = Eigen::VectorXd;
  const int64_t states = ctx.idata[0];
  const int64_t steps = ctx.idata[1];
  // The forward rejects these before any backward runs.
  if (states <= 0 || steps <= 0)
    throw std::invalid_argument("hmm_marginal: invalid op metadata");
  const Mat Gamma_val = CMapMat(ctx.in[1].data, states, states);
  const Vec rho_val = CMapVec(ctx.in[2].data, states);
  const int n_transitions = static_cast<int>(steps) - 1;

  Mat omegas(states, steps);
  for (int64_t i = 0; i < states * steps; ++i)
    omegas.data()[i] = std::exp(ctx.in[0].data[i]);
  Mat alphas(states, n_transitions + 1);
  Vec alpha_log_norms(n_transitions + 1);
  double norm_norm = 0.0;
  const double log_marginal_density = hmm_marginal_val_double(
      omegas, Gamma_val, rho_val, alphas, alpha_log_norms, norm_norm);
  const double unnormed_marginal = alphas.col(n_transitions).sum();

  std::vector<Vec> kappa(static_cast<size_t>(n_transitions));
  Vec kappa_log_norms(n_transitions);
  std::vector<double> grad_corr(static_cast<size_t>(n_transitions), 0.0);
  if (n_transitions > 0) {
    kappa[n_transitions - 1] = Vec::Ones(states);
    kappa_log_norms(n_transitions - 1) = 0;
    grad_corr[n_transitions - 1] =
        std::exp(alpha_log_norms(n_transitions - 1) - norm_norm);
  }
  for (int n = n_transitions - 1; n-- > 0;) {
    kappa[n] = Gamma_val * (omegas.col(n + 2).cwiseProduct(kappa[n + 1]));
    const double norm = kappa[n].maxCoeff();
    kappa[n] /= norm;
    kappa_log_norms[n] = std::log(norm) + kappa_log_norms[n + 1];
    grad_corr[n] =
        std::exp(alpha_log_norms[n] + kappa_log_norms[n] - norm_norm);
  }

  const double out_adj = ctx.out_adj;
  const auto accumulate = [out_adj](double* adj, const auto& partials) {
    for (Eigen::Index i = 0; i < partials.size(); ++i)
      adj[i] += out_adj * partials.data()[i];
  };
  if (ctx.in_adj[1].data) {
    Mat partials = Mat::Zero(states, states);
    for (int n = n_transitions - 1; n >= 0; --n) {
      partials += grad_corr[n] * alphas.col(n) *
                  kappa[n].cwiseProduct(omegas.col(n + 1)).transpose() /
                  unnormed_marginal;
    }
    accumulate(ctx.in_adj[1].data, partials);
  }
  if (!ctx.in_adj[0].data && !ctx.in_adj[2].data) return;
  Mat log_omega_partials;
  Vec rho_partials;
  if (n_transitions == 0) {
    log_omega_partials =
        omegas.cwiseProduct(rho_val) / std::exp(log_marginal_density);
    rho_partials = omegas.col(0) / std::exp(log_marginal_density);
  } else {
    const double grad_corr_boundary = std::exp(kappa_log_norms(0) - norm_norm);
    const Vec C = Gamma_val * omegas.col(1).cwiseProduct(kappa[0]);
    Mat log_omega_jacad = Mat::Zero(states, n_transitions + 1);
    for (int n = n_transitions - 1; n >= 0; --n) {
      log_omega_jacad.col(n + 1) =
          grad_corr[n] *
          kappa[n].cwiseProduct(Gamma_val.transpose() * alphas.col(n));
    }
    log_omega_jacad.col(0) = grad_corr_boundary * C.cwiseProduct(rho_val);
    log_omega_partials =
        log_omega_jacad.cwiseProduct(omegas / unnormed_marginal);
    rho_partials =
        grad_corr_boundary * C.cwiseProduct(omegas.col(0)) / unnormed_marginal;
  }
  if (ctx.in_adj[0].data) accumulate(ctx.in_adj[0].data, log_omega_partials);
  if (ctx.in_adj[2].data) accumulate(ctx.in_adj[2].data, rho_partials);
}

inline double max_coeff(const double* v, int64_t n) {
  double m = v[0];
  for (int64_t i = 1; i < n; ++i) {
    if (v[i] > m) m = v[i];
  }
  return m;
}

void hmm_marginal_fwd(KernelCtx& ctx) {
  if (ctx.n_in != 3 || ctx.n_idata < 2)
    throw std::invalid_argument("hmm_marginal: invalid op metadata");
  const int64_t K = ctx.idata[0];
  const int64_t T = ctx.idata[1];
  if (K <= 0) {
    stanli::checks::check_nonzero_size("hmm_marginal", "Gamma",
                                       Eigen::MatrixXd(0, 0));
    throw std::invalid_argument("hmm_marginal: states must be positive");
  }
  if (T <= 0)
    throw std::invalid_argument(
        "hmm_marginal: log_omegas must have at least one column");

  const bool cache = ctx.scratch != nullptr && !values_only(ctx);
  if (cache) ctx.scratch[2 * K * T + T] = 0.0;

  if (ctx.in[2].len != K) {
    stanli::checks::check_consistent_size(
        "hmm_marginal", "rho", CMapVec(ctx.in[2].data, ctx.in[2].len), K);
  }
  if (ctx.in[0].len != K * T || ctx.in[1].len != K * K) {
    throw std::invalid_argument("hmm_marginal: inconsistent input sizes");
  }

  const double* const log_omega_ptr = ctx.in[0].data;
  const double* const gamma_ptr = ctx.in[1].data;
  const double* const rho_ptr = ctx.in[2].data;

  const CMapMat log_omega_map(log_omega_ptr, K, T);
  const CMapMat gamma_map(gamma_ptr, K, K);
  const CMapVec rho_map(rho_ptr, K);
  stanli::checks::hmm_check(log_omega_map, gamma_map, rho_map, "hmm_marginal");

  ScratchMark scratch(ctx_scratch(ctx));
  double* alpha_buf = nullptr;
  double* omega_buf = nullptr;
  double* log_norm_buf = nullptr;
  double* alpha_prev = nullptr;
  double* alpha_cur = nullptr;

  if (cache) {
    alpha_buf = ctx.scratch;
    omega_buf = ctx.scratch + K * T;
    log_norm_buf = ctx.scratch + 2 * K * T;
    alpha_cur = alpha_buf;
  } else {
    omega_buf = scratch.alloc<double>(static_cast<size_t>(K * T));
    alpha_prev = scratch.alloc<double>(static_cast<size_t>(K));
    alpha_cur = scratch.alloc<double>(static_cast<size_t>(K));
  }

  // Address-independent scalar exp: avoids Eigen's alignment-dependent
  // peeling between pexp<Packet2d> and std::exp across scratch layouts.
  const int64_t kt = K * T;
  for (int64_t idx = 0; idx < kt; ++idx) {
    const double oi = std::exp(log_omega_ptr[idx]);
    if (!std::isfinite(oi)) {
      hmm_marginal_fwd_fallback(ctx, K, T);
      return;
    }
    omega_buf[idx] = oi;
  }

  // Step t = 0: matches Stan Math's hmm_marginal_val order.
  for (int64_t i = 0; i < K; ++i) alpha_cur[i] = omega_buf[i] * rho_ptr[i];
  const double norm0 = max_coeff(alpha_cur, K);
  if (!(norm0 > 0.0) || !std::isfinite(norm0)) {
    hmm_marginal_fwd_fallback(ctx, K, T);
    return;
  }
  for (int64_t i = 0; i < K; ++i) alpha_cur[i] /= norm0;
  double running_log_norm = std::log(norm0);
  if (cache) log_norm_buf[0] = running_log_norm;

  // Steps t = 1 .. T - 1
  for (int64_t t = 1; t < T; ++t) {
    if (cache) {
      alpha_prev = alpha_buf + (t - 1) * K;
      alpha_cur = alpha_buf + t * K;
    } else {
      std::swap(alpha_prev, alpha_cur);
    }
    const double* const omega_t = omega_buf + t * K;

    for (int64_t j = 0; j < K; ++j) {
      const double* const g_col = gamma_ptr + j * K;
      double pred_j = 0.0;
      for (int64_t i = 0; i < K; ++i) pred_j += g_col[i] * alpha_prev[i];
      alpha_cur[j] = omega_t[j] * pred_j;
    }
    const double col_norm = max_coeff(alpha_cur, K);
    if (!(col_norm > 0.0) || !std::isfinite(col_norm)) {
      hmm_marginal_fwd_fallback(ctx, K, T);
      return;
    }
    for (int64_t j = 0; j < K; ++j) alpha_cur[j] /= col_norm;
    running_log_norm = std::log(col_norm) + running_log_norm;
    if (cache) log_norm_buf[t] = running_log_norm;
  }

  double sum_last = 0.0;
  for (int64_t j = 0; j < K; ++j) sum_last += alpha_cur[j];
  const double log_z = std::log(sum_last) + running_log_norm;
  if (!std::isfinite(log_z)) {
    hmm_marginal_fwd_fallback(ctx, K, T);
    return;
  }

  ctx.out.data[0] = log_z;
  if (cache) ctx.scratch[2 * K * T + T] = 1.0;
}

void hmm_marginal_bwd(KernelCtx& ctx) {
  double* const d_lo_out = ctx.in_adj[0].data;
  double* const d_gamma_out = ctx.in_adj[1].data;
  double* const d_rho_out = ctx.in_adj[2].data;
  if (d_lo_out == nullptr && d_gamma_out == nullptr && d_rho_out == nullptr)
    return;

  const int64_t K = ctx.idata[0];
  const int64_t T = ctx.idata[1];
  const double out_adj = ctx.out_adj;
  if (ctx.scratch == nullptr || K <= 0 || T <= 0 ||
      ctx.scratch[2 * K * T + T] != 1.0 || !std::isfinite(out_adj)) {
    hmm_marginal_bwd_fallback(ctx);
    return;
  }

  const double* const alpha_buf = ctx.scratch;
  const double* const omega_buf = ctx.scratch + K * T;
  const double* const log_norm_buf = ctx.scratch + 2 * K * T;
  const double* const gamma_ptr = ctx.in[1].data;
  const double* const rho_ptr = ctx.in[2].data;

  const int64_t n_transitions = T - 1;
  if (n_transitions == 0) {
    const double denom = std::exp(ctx.out.data[0]);
    if (std::isnormal(denom)) {
      if (d_lo_out != nullptr) {
        for (int64_t i = 0; i < K; ++i)
          d_lo_out[i] += out_adj * ((omega_buf[i] * rho_ptr[i]) / denom);
      }
      if (d_rho_out != nullptr) {
        for (int64_t i = 0; i < K; ++i)
          d_rho_out[i] += out_adj * (omega_buf[i] / denom);
      }
    } else {
      hmm_marginal_bwd_fallback(ctx);
    }
    return;
  }

  const double* const alpha_last = alpha_buf + n_transitions * K;
  double unnormed_marginal = 0.0;
  for (int64_t j = 0; j < K; ++j) unnormed_marginal += alpha_last[j];
  const double norm_norm = log_norm_buf[n_transitions];

  ScratchMark scratch(ctx_scratch(ctx));
  double* kappa = scratch.alloc<double>(static_cast<size_t>(K));
  double* tmp = scratch.alloc<double>(static_cast<size_t>(K));
  double* next_kappa = scratch.alloc<double>(static_cast<size_t>(K));

  double* dg = nullptr;
  if (d_gamma_out != nullptr) {
    dg = scratch.alloc_zero<double>(static_cast<size_t>(K * K));
  }

  // Backward sweep matching Stan Math's kappa recursion and accumulation order.
  std::fill_n(kappa, K, 1.0);
  double kappa_log_norm = 0.0;

  for (int64_t n = n_transitions - 1; n >= 0; --n) {
    if (n < n_transitions - 1) {
      const double* const omega_np2 = omega_buf + (n + 2) * K;
      for (int64_t j = 0; j < K; ++j) tmp[j] = omega_np2[j] * kappa[j];
      std::fill_n(next_kappa, K, 0.0);
      for (int64_t j = 0; j < K; ++j) {
        const double tj = tmp[j];
        const double* const g_col = gamma_ptr + j * K;
        for (int64_t i = 0; i < K; ++i) next_kappa[i] += g_col[i] * tj;
      }
      const double knorm = max_coeff(next_kappa, K);
      for (int64_t i = 0; i < K; ++i) kappa[i] = next_kappa[i] / knorm;
      kappa_log_norm = std::log(knorm) + kappa_log_norm;
    }

    const double grad_corr =
        (n == n_transitions - 1)
            ? std::exp(log_norm_buf[n] - norm_norm)
            : std::exp(log_norm_buf[n] + kappa_log_norm - norm_norm);
    const double* const alpha_n = alpha_buf + n * K;
    const double* const omega_np1 = omega_buf + (n + 1) * K;

    if (dg != nullptr) {
      for (int64_t j = 0; j < K; ++j) {
        const double ko = kappa[j] * omega_np1[j];
        double* const dg_col = dg + j * K;
        for (int64_t i = 0; i < K; ++i)
          dg_col[i] += (grad_corr * alpha_n[i] * ko) / unnormed_marginal;
      }
    }

    if (d_lo_out != nullptr) {
      double* const d_lo_np1 = d_lo_out + (n + 1) * K;
      for (int64_t j = 0; j < K; ++j) {
        const double* const g_col = gamma_ptr + j * K;
        double pred_j = 0.0;
        for (int64_t i = 0; i < K; ++i) pred_j += g_col[i] * alpha_n[i];
        const double jac = grad_corr * (kappa[j] * pred_j);
        d_lo_np1[j] += out_adj * (jac * (omega_np1[j] / unnormed_marginal));
      }
    }
  }

  if (dg != nullptr) {
    const int64_t kk = K * K;
    for (int64_t idx = 0; idx < kk; ++idx)
      d_gamma_out[idx] += out_adj * dg[idx];
  }

  if (d_lo_out != nullptr || d_rho_out != nullptr) {
    const double grad_corr_boundary = std::exp(kappa_log_norm - norm_norm);
    const double* const omega_1 = omega_buf + K;
    for (int64_t j = 0; j < K; ++j) tmp[j] = omega_1[j] * kappa[j];
    std::fill_n(next_kappa, K, 0.0);
    for (int64_t j = 0; j < K; ++j) {
      const double tj = tmp[j];
      const double* const g_col = gamma_ptr + j * K;
      for (int64_t i = 0; i < K; ++i) next_kappa[i] += g_col[i] * tj;
    }
    const double* const C = next_kappa;

    if (d_lo_out != nullptr) {
      for (int64_t i = 0; i < K; ++i) {
        const double jac = grad_corr_boundary * (C[i] * rho_ptr[i]);
        d_lo_out[i] += out_adj * (jac * (omega_buf[i] / unnormed_marginal));
      }
    }

    if (d_rho_out != nullptr) {
      for (int64_t i = 0; i < K; ++i) {
        const double p =
            (grad_corr_boundary * (C[i] * omega_buf[i])) / unnormed_marginal;
        d_rho_out[i] += out_adj * p;
      }
    }
  }
}

}  // namespace

void register_hmm_marginal_kernel() {
  Kernel k{hmm_marginal_fwd, hmm_marginal_bwd, hmm_marginal_scratch};
  k.derivative_mechanism = "closed form";
  register_kernel(OP_HMM_MARGINAL, k);
}

}  // namespace stanli
