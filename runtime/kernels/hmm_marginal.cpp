#include "hmm_marginal.hpp"

#include <stanli/legacy.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

using stan::math::var;
using CMapMat = Eigen::Map<const Eigen::MatrixXd>;
using CMapVec = Eigen::Map<const Eigen::VectorXd>;

constexpr int64_t kStackStates = 64;
constexpr int64_t kStackMatrixDim = 8;

int64_t hmm_marginal_scratch(const Op& op, const Slot*) {
  if (op.n_idata < 2) return 0;
  const int64_t states = op.idata[0];
  const int64_t steps = op.idata[1];
  if (states <= 0 || steps <= 0) return 0;
  if (steps > std::numeric_limits<int64_t>::max() / 2) return 0;
  const int64_t two_steps = 2 * steps;
  if (states > (std::numeric_limits<int64_t>::max() - steps - 1) / two_steps)
    return 0;
  // alphas (K * T) + omegas (K * T) + alpha_log_norms (T) + status (1)
  return two_steps * states + steps + 1;
}

void hmm_marginal_fwd_fallback(KernelCtx& ctx, int64_t states, int64_t steps) {
  const CMapMat log_omega(ctx.in[0].data, states, steps);
  const CMapMat Gamma(ctx.in[1].data, states, states);
  const CMapVec rho(ctx.in[2].data, states);
  ctx.out.data[0] = stan::math::hmm_marginal(log_omega, Gamma, rho);
}

void hmm_marginal_bwd_fallback(KernelCtx& ctx) {
  const int64_t states = ctx.idata[0];
  const int64_t steps = ctx.idata[1];
  nary_bwd(ctx, [states, steps](auto& xs) {
    using Mat = Eigen::Matrix<var, -1, -1>;
    return stan::math::hmm_marginal(
        Eigen::Map<Mat>(xs[0].data(), states, steps),
        Eigen::Map<Mat>(xs[1].data(), states, states), xs[2]);
  });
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
    stan::math::check_nonzero_size("hmm_marginal", "Gamma",
                                   Eigen::MatrixXd(0, 0));
    throw std::invalid_argument("hmm_marginal: states must be positive");
  }
  if (T <= 0)
    throw std::invalid_argument(
        "hmm_marginal: log_omegas must have at least one column");

  const bool cache = ctx.scratch != nullptr && !values_only(ctx);
  if (cache) ctx.scratch[2 * K * T + T] = 0.0;

  if (ctx.in[2].len != K) {
    stan::math::check_consistent_size(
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
  stan::math::hmm_check(log_omega_map, gamma_map, rho_map, "hmm_marginal");

  double* alpha_buf = nullptr;
  double* omega_buf = nullptr;
  double* log_norm_buf = nullptr;
  double stack_alpha[2 * kStackStates];
  std::vector<double> heap_buf;
  double* alpha_prev = nullptr;
  double* alpha_cur = nullptr;

  if (cache) {
    alpha_buf = ctx.scratch;
    omega_buf = ctx.scratch + K * T;
    log_norm_buf = ctx.scratch + 2 * K * T;
    alpha_cur = alpha_buf;
  } else {
    heap_buf.resize(
        static_cast<size_t>(K * T + (K > kStackStates ? 2 * K : 0)));
    omega_buf = heap_buf.data();
    if (K <= kStackStates) {
      alpha_prev = stack_alpha;
      alpha_cur = stack_alpha + K;
    } else {
      alpha_prev = heap_buf.data() + K * T;
      alpha_cur = alpha_prev + K;
    }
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

  double stack_buf[3 * kStackStates];
  std::vector<double> heap_buf;
  double* kappa = nullptr;
  double* tmp = nullptr;
  double* next_kappa = nullptr;
  if (K <= kStackStates) {
    kappa = stack_buf;
    tmp = stack_buf + K;
    next_kappa = stack_buf + 2 * K;
  } else {
    heap_buf.resize(static_cast<size_t>(3 * K));
    kappa = heap_buf.data();
    tmp = heap_buf.data() + K;
    next_kappa = heap_buf.data() + 2 * K;
  }

  double stack_dg[kStackMatrixDim * kStackMatrixDim];
  std::vector<double> heap_dg;
  double* dg = nullptr;
  if (d_gamma_out != nullptr) {
    const int64_t kk = K * K;
    if (K <= kStackMatrixDim) {
      dg = stack_dg;
      std::fill_n(dg, kk, 0.0);
    } else {
      heap_dg.assign(static_cast<size_t>(kk), 0.0);
      dg = heap_dg.data();
    }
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
