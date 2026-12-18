// Pure-double forward + closed-form reverse-AD kernels for:
//   - OP_BERNOULLI_LOGIT_GLM_LPMF
//   - OP_POISSON_LOG_GLM_LPMF
//   - OP_NEG_BINOMIAL_2_LOG_GLM_LPMF
//   - OP_NORMAL_ID_GLM_LPDF
//   - OP_BINOMIAL_LOGIT_GLM_LPMF
//
// Zero Stan Math autodiff tape (no rvar, no var, no nested_rev_autodiff) and
// no <stan/math/prim.hpp> aggregate: only Eigen + prim/err + digamma.
#include <stanli/block_math_prim.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_consistent_size.hpp>
#include <stan/math/prim/err/check_consistent_sizes.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1m_inv_logit.hpp>
#include <stan/math/prim/fun/log_inv_logit.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

inline double lgamma_int(int y) { return block_math::lgamma_factorial(y); }

inline bool all_finite(const double* p, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    if (!std::isfinite(p[i])) return false;
  return true;
}

inline bool all_nonnegative_int(const int* p, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    if (p[i] < 0) return false;
  return true;
}

inline bool all_binary_int(const int* p, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    if (p[i] < 0 || p[i] > 1) return false;
  return true;
}

inline bool all_positive_finite(const double* p, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    if (!(p[i] > 0.0 && std::isfinite(p[i]))) return false;
  return true;
}

// ============================================================================
// Pure-double GLM helpers
// ============================================================================

struct GlmShape {
  int64_t rows;
  int64_t cols;
  bool scalar_y;
  bool row_design;
  int64_t n_instances;
  int64_t y_len;
};

inline GlmShape parse_glm_shape(const KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const bool scalar_y = layout.scalar_outcome(0);
  const bool row_design = layout.row_vector_design();
  const int64_t y_len = scalar_y ? 1 : layout.n_outcomes;
  const int64_t n_instances = row_design ? y_len : layout.rows;
  return {layout.rows, layout.cols, scalar_y, row_design, n_instances, y_len};
}

inline void check_glm_sizes(const char* fn, const GlmShape& s,
                            const KernelCtx& ctx, bool has_phi) {
  if (!s.scalar_y && s.y_len != s.n_instances) {
    Eigen::Map<const Eigen::VectorXi> y_vec(ctx.idata, s.y_len);
    stan::math::check_consistent_size(fn, "Vector of dependent variables",
                                      y_vec, (size_t)s.n_instances);
  }
  if (ctx.in[2].len != s.cols) {
    Eigen::Map<const Eigen::VectorXd> beta(ctx.in[2].data, ctx.in[2].len);
    stan::math::check_consistent_size(fn, "Weight vector", beta,
                                      (size_t)s.cols);
  }
  if (has_phi && ctx.in[3].len != 1 && ctx.in[3].len != s.n_instances) {
    Eigen::Map<const Eigen::VectorXd> phi(ctx.in[3].data, ctx.in[3].len);
    stan::math::check_consistent_size(fn, "Vector of precision parameters", phi,
                                      (size_t)s.n_instances);
  }
  if (ctx.in[1].len != 1 && ctx.in[1].len != s.n_instances) {
    Eigen::Map<const Eigen::VectorXd> alpha(ctx.in[1].data, ctx.in[1].len);
    stan::math::check_consistent_size(fn, "Vector of intercepts", alpha,
                                      (size_t)s.n_instances);
  }
}

inline void compute_linear_predictor(const GlmShape& s, const double* x_ptr,
                                     const double* alpha_ptr, int64_t alpha_len,
                                     const double* beta_ptr, double* eta_out) {
  const int64_t N = s.n_instances;
  const int64_t P = s.cols;
  if (s.row_design) {
    const double xb = P == 0
                          ? 0.0
                          : Eigen::Map<const Eigen::RowVectorXd>(x_ptr, P).dot(
                                Eigen::Map<const Eigen::VectorXd>(beta_ptr, P));
    if (alpha_len == 1) {
      const double v = xb + alpha_ptr[0];
      std::fill_n(eta_out, N, v);
    } else {
      for (int64_t i = 0; i < N; ++i) eta_out[i] = xb + alpha_ptr[i];
    }
  } else {
    Eigen::Map<Eigen::VectorXd> eta(eta_out, N);
    if (P == 0) {
      eta.setZero();
    } else {
      eta.noalias() = Eigen::Map<const Eigen::MatrixXd>(x_ptr, N, P) *
                      Eigen::Map<const Eigen::VectorXd>(beta_ptr, P);
    }
    if (alpha_len == 1) {
      eta.array() += alpha_ptr[0];
    } else {
      eta.noalias() += Eigen::Map<const Eigen::VectorXd>(alpha_ptr, N);
    }
  }
}

inline void write_glm_xab_partials(const GlmShape& s, unsigned mask,
                                   const KernelCtx& ctx, const double* d_ptr,
                                   double d_sum, bool d_in_s_alpha) {
  const int64_t N = s.n_instances;
  const int64_t P = s.cols;
  double* s_x = ctx.scratch;
  double* s_alpha = s_x + ctx.in[0].len;
  double* s_beta = s_alpha + ctx.in[1].len;
  const double* x_ptr = ctx.in[0].data;
  const double* beta_ptr = ctx.in[2].data;
  const bool alpha_scalar = ctx.in[1].len == 1;

  if ((mask & 1u) != 0) {
    if (s.row_design) {
      Eigen::Map<Eigen::VectorXd>(s_x, P).noalias() =
          d_sum * Eigen::Map<const Eigen::VectorXd>(beta_ptr, P);
    } else {
      Eigen::Map<Eigen::MatrixXd>(s_x, N, P).noalias() =
          Eigen::Map<const Eigen::VectorXd>(d_ptr, N) *
          Eigen::Map<const Eigen::RowVectorXd>(beta_ptr, P);
    }
  }
  if ((mask & 2u) != 0) {
    if (alpha_scalar) {
      s_alpha[0] = d_sum;
    } else if (!d_in_s_alpha) {
      std::memcpy(s_alpha, d_ptr, sizeof(double) * static_cast<size_t>(N));
    }
  }
  if ((mask & 4u) != 0) {
    if (s.row_design) {
      Eigen::Map<Eigen::VectorXd>(s_beta, P).noalias() =
          d_sum * Eigen::Map<const Eigen::VectorXd>(x_ptr, P);
    } else if (P > 0) {
      Eigen::Map<Eigen::VectorXd>(s_beta, P).noalias() =
          Eigen::Map<const Eigen::MatrixXd>(x_ptr, N, P).transpose() *
          Eigen::Map<const Eigen::VectorXd>(d_ptr, N);
    }
  }
}

inline void set_glm_disconnected(KernelCtx& ctx, int nargs) {
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    int64_t total = 0;
    for (int k = 0; k < nargs; ++k) total += ctx.in[k].len;
    ctx.scratch[total] = 0.0;
  }
}

inline void check_finite_intercept(const char* fn, const Desc& alpha) {
  if (alpha.len == 1)
    stan::math::check_finite(fn, "Intercept", alpha.data[0]);
  else
    stan::math::check_finite(
        fn, "Intercept",
        Eigen::Map<const Eigen::VectorXd>(alpha.data, alpha.len));
}

// ============================================================================
// OP_BERNOULLI_LOGIT_GLM_LPMF
// ============================================================================

}  // namespace

namespace dens {

void bernoulli_logit_glm_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "bernoulli_logit_glm_lpmf";
  const GlmShape s = parse_glm_shape(ctx);
  check_glm_sizes(kFn, s, ctx, false);

  if (!s.scalar_y && s.y_len == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 3);
    return;
  }

  if (!all_binary_int(ctx.idata, s.y_len)) {
    if (s.scalar_y)
      stan::math::check_bounded(kFn, "Vector of dependent variables",
                                ctx.idata[0], 0, 1);
    else
      stan::math::check_bounded(
          kFn, "Vector of dependent variables",
          Eigen::Map<const Eigen::VectorXi>(ctx.idata, s.y_len), 0, 1);
  }

  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0x7u;
  if ((mode.propto && mask == 0) || s.n_instances == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 3);
    return;
  }

  const int64_t N = s.n_instances;
  const bool need_grad =
      !values_only(ctx) && ctx.scratch != nullptr && mask != 0;
  const bool d_in_s_alpha =
      need_grad && ((mask & 2u) != 0) && ctx.in[1].len == N && N > 1;

  ScratchMark scratch(ctx_scratch(ctx));
  double* eta_buf = scratch.alloc<double>(static_cast<size_t>(N));
  double* d_buf = nullptr;
  if (need_grad) {
    d_buf = d_in_s_alpha ? (ctx.scratch + ctx.in[0].len)
                         : scratch.alloc<double>(static_cast<size_t>(N));
  }

  compute_linear_predictor(s, ctx.in[0].data, ctx.in[1].data, ctx.in[1].len,
                           ctx.in[2].data, eta_buf);

  static constexpr double kCutoff = 20.0;
  block_math::CompensatedSum lp_sum;
  block_math::CompensatedSum d_sum;
  const int* y_ptr = ctx.idata;
  for (int64_t i = 0; i < N; ++i) {
    const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
    const double sign = yi ? 1.0 : -1.0;
    const double ytheta = sign * eta_buf[i];
    double lp_i;
    double d_i;
    if (ytheta > kCutoff) {
      const double e = std::exp(-ytheta);
      lp_i = -e;
      d_i = sign * e;
    } else if (ytheta < -kCutoff) {
      lp_i = ytheta;
      d_i = sign;
    } else {
      const double e = std::exp(-ytheta);
      lp_i = -std::log1p(e);
      d_i = sign * e / (e + 1.0);
    }
    lp_sum.add(lp_i);
    if (need_grad) {
      d_buf[i] = d_i;
      d_sum.add(d_i);
    }
  }

  const double logp = lp_sum.value();
  if (!std::isfinite(logp)) {
    stan::math::check_finite(
        kFn, "Weight vector",
        Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
    check_finite_intercept(kFn, ctx.in[1]);
    for (int64_t i = 0; i < N; ++i) {
      const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
      eta_buf[i] *= (yi ? 1.0 : -1.0);
    }
    stan::math::check_finite(kFn, "Matrix of independent variables",
                             Eigen::Map<const Eigen::VectorXd>(eta_buf, N));
  }

  ctx.out.data[0] = logp;
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    if (mask != 0) {
      write_glm_xab_partials(s, mask, ctx, d_buf, d_sum.value(), d_in_s_alpha);
      ctx.scratch[ctx.in[0].len + ctx.in[1].len + ctx.in[2].len] = 1.0;
    } else {
      ctx.scratch[ctx.in[0].len + ctx.in[1].len + ctx.in[2].len] = 0.0;
    }
  }
}

// ============================================================================
// OP_POISSON_LOG_GLM_LPMF
// ============================================================================

void poisson_log_glm_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "poisson_log_glm_lpmf";
  const GlmShape s = parse_glm_shape(ctx);
  check_glm_sizes(kFn, s, ctx, false);

  if (!all_nonnegative_int(ctx.idata, s.y_len)) {
    if (s.scalar_y)
      stan::math::check_nonnegative(kFn, "Vector of dependent variables",
                                    ctx.idata[0]);
    else
      stan::math::check_nonnegative(
          kFn, "Vector of dependent variables",
          Eigen::Map<const Eigen::VectorXi>(ctx.idata, s.y_len));
  }

  if (!s.scalar_y && s.y_len == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 3);
    return;
  }

  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0x7u;
  if ((mode.propto && mask == 0) || s.n_instances == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 3);
    return;
  }

  const int64_t N = s.n_instances;
  const bool need_grad =
      !values_only(ctx) && ctx.scratch != nullptr && mask != 0;
  const bool d_in_s_alpha =
      need_grad && ((mask & 2u) != 0) && ctx.in[1].len == N && N > 1;

  ScratchMark scratch(ctx_scratch(ctx));
  double* theta_buf = scratch.alloc<double>(static_cast<size_t>(N));
  double* d_buf = nullptr;
  if (need_grad) {
    d_buf = d_in_s_alpha ? (ctx.scratch + ctx.in[0].len)
                         : scratch.alloc<double>(static_cast<size_t>(N));
  }

  compute_linear_predictor(s, ctx.in[0].data, ctx.in[1].data, ctx.in[1].len,
                           ctx.in[2].data, theta_buf);

  const bool keep_norm = !mode.propto;
  const int* y_ptr = ctx.idata;
  const bool vec_norm = keep_norm && !s.scalar_y;
  block_math::CompensatedSum lgy_sum;
  block_math::CompensatedSum lp_sum;
  block_math::CompensatedSum d_sum;
  for (int64_t i = 0; i < N; ++i) {
    const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
    const double yd = static_cast<double>(yi);
    const double th = theta_buf[i];
    const double exp_th = std::exp(th);
    const double d_i = yd - exp_th;
    d_sum.add(d_i);
    if (need_grad) d_buf[i] = d_i;
    lp_sum.add(yd * th - exp_th);
    if (vec_norm && yi > 1) lgy_sum.add(lgamma_int(yi));
  }

  const double d_total = d_sum.value();
  if (!std::isfinite(d_total)) {
    stan::math::check_finite(
        kFn, "Weight vector",
        Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
    check_finite_intercept(kFn, ctx.in[1]);
    stan::math::check_finite(kFn, "Matrix of independent variables",
                             Eigen::Map<const Eigen::VectorXd>(theta_buf, N));
  }

  // Match Stan Math's poisson_log_glm_lpmf exact normalization: scalar y
  // subtracts lgamma(y + 1) once per call; vector y subtracts per row.
  double logp = 0.0;
  if (keep_norm) {
    logp -= s.scalar_y ? lgamma_int(y_ptr[0]) : lgy_sum.value();
  }
  logp += lp_sum.value();

  ctx.out.data[0] = logp;
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    if (mask != 0) {
      write_glm_xab_partials(s, mask, ctx, d_buf, d_total, d_in_s_alpha);
      ctx.scratch[ctx.in[0].len + ctx.in[1].len + ctx.in[2].len] = 1.0;
    } else {
      ctx.scratch[ctx.in[0].len + ctx.in[1].len + ctx.in[2].len] = 0.0;
    }
  }
}

// ============================================================================
// OP_NEG_BINOMIAL_2_LOG_GLM_LPMF
// ============================================================================

void neg_binomial_2_log_glm_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "neg_binomial_2_log_glm_lpmf";
  const GlmShape s = parse_glm_shape(ctx);
  check_glm_sizes(kFn, s, ctx, true);

  if (!all_finite(ctx.in[2].data, ctx.in[2].len))
    stan::math::check_finite(
        kFn, "Weight vector",
        Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
  if (!all_finite(ctx.in[1].data, ctx.in[1].len))
    check_finite_intercept(kFn, ctx.in[1]);

  if ((!s.scalar_y && s.y_len == 0) || ctx.in[3].len == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 4);
    return;
  }

  if (!all_nonnegative_int(ctx.idata, s.y_len)) {
    if (s.scalar_y)
      stan::math::check_nonnegative(kFn, "Failures variables", ctx.idata[0]);
    else
      stan::math::check_nonnegative(
          kFn, "Failures variables",
          Eigen::Map<const Eigen::VectorXi>(ctx.idata, s.y_len));
  }
  if (!all_positive_finite(ctx.in[3].data, ctx.in[3].len)) {
    if (ctx.in[3].len == 1)
      stan::math::check_positive_finite(kFn, "Precision parameter",
                                        ctx.in[3].data[0]);
    else
      stan::math::check_positive_finite(
          kFn, "Precision parameter",
          Eigen::Map<const Eigen::VectorXd>(ctx.in[3].data, ctx.in[3].len));
  }

  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0xFu;
  if ((mode.propto && mask == 0) || s.n_instances == 0) {
    ctx.out.data[0] = 0.0;
    set_glm_disconnected(ctx, 4);
    return;
  }

  const int64_t N = s.n_instances;
  const bool active_xab = (mask & 0x7u) != 0;
  const bool active_phi = (mask & 0x8u) != 0;
  const bool need_grad =
      !values_only(ctx) && ctx.scratch != nullptr && mask != 0;
  const bool need_xab_grad = need_grad && active_xab;
  const bool need_phi_grad = need_grad && active_phi;
  const bool d_in_s_alpha =
      need_xab_grad && ((mask & 2u) != 0) && ctx.in[1].len == N && N > 1;

  ScratchMark scratch(ctx_scratch(ctx));
  double* theta_buf = scratch.alloc<double>(static_cast<size_t>(N));
  double* d_buf = nullptr;
  if (need_xab_grad) {
    d_buf = d_in_s_alpha ? (ctx.scratch + ctx.in[0].len)
                         : scratch.alloc<double>(static_cast<size_t>(N));
  }

  compute_linear_predictor(s, ctx.in[0].data, ctx.in[1].data, ctx.in[1].len,
                           ctx.in[2].data, theta_buf);
  if (!all_finite(theta_buf, N))
    stan::math::check_finite(kFn, "Matrix of independent variables",
                             Eigen::Map<const Eigen::VectorXd>(theta_buf, N));

  const bool include_y_const = !mode.propto;
  const bool include_phi_const = !mode.propto || active_phi;
  const bool include_y_theta = !mode.propto || active_xab;
  const bool phi_scalar = ctx.in[3].len == 1;
  const double* phi_ptr = ctx.in[3].data;
  const double phi0 = phi_ptr[0];
  const double log_phi0 = phi_scalar ? std::log(phi0) : 0.0;
  const double dig_phi0 =
      (phi_scalar && need_phi_grad) ? stan::math::digamma(phi0) : 0.0;

  double* s_phi =
      need_phi_grad
          ? (ctx.scratch + ctx.in[0].len + ctx.in[1].len + ctx.in[2].len)
          : nullptr;

  double* lse_term = scratch.alloc<double>(static_cast<size_t>(N));
  double* lph_buf =
      !phi_scalar ? scratch.alloc<double>(static_cast<size_t>(N)) : nullptr;
  double* te_buf =
      need_grad ? scratch.alloc<double>(static_cast<size_t>(N)) : nullptr;
  if (!phi_scalar) {
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(lph_buf, N) =
        Eigen::Map<const Eigen::ArrayXd>(phi_ptr, N).log();
  }
  if (need_grad) {
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(te_buf, N) =
        Eigen::Map<const Eigen::ArrayXd>(theta_buf, N).exp();
  }

  block_math::CompensatedSum d_sum;
  block_math::CompensatedSum g_phi_sum;
  const int* y_ptr = ctx.idata;
  const bool vec_lgy = include_y_const && !s.scalar_y;
  const bool vec_lgyp = include_phi_const && (!s.scalar_y || !phi_scalar);
  double lgy_sum = 0.0;
  double vec_phi_const = 0.0;
  double yth_sum = 0.0;
  double lgyp_sum = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
    const double yd = static_cast<double>(yi);
    const double ph = phi_scalar ? phi0 : phi_ptr[i];
    const double lph = phi_scalar ? log_phi0 : lph_buf[i];
    const double th = theta_buf[i];
    const double y_plus_phi = yd + ph;

    const double lse = (th > lph) ? th + std::log1p(std::exp(lph - th))
                                  : lph + std::log1p(std::exp(th - lph));

    if (vec_lgy) lgy_sum += lgamma_int(yi);
    if (include_phi_const && !phi_scalar)
      vec_phi_const += ph * lph - stan::math::lgamma(ph);
    lse_term[i] = y_plus_phi * lse;
    if (include_y_theta) yth_sum += yd * th;
    if (vec_lgyp) lgyp_sum += stan::math::lgamma(y_plus_phi);

    if (need_grad) {
      const double te = te_buf[i];
      if (need_xab_grad) {
        const double d_i = yd - te * y_plus_phi / (te + ph);
        d_buf[i] = d_i;
        d_sum.add(d_i);
      }
      if (need_phi_grad) {
        const double dig_ph = phi_scalar ? dig_phi0 : stan::math::digamma(ph);
        const double g_phi_i = 1.0 - y_plus_phi / (te + ph) + lph - lse +
                               stan::math::digamma(y_plus_phi) - dig_ph;
        if (phi_scalar)
          g_phi_sum.add(g_phi_i);
        else
          s_phi[i] = g_phi_i;
      }
    }
  }

  // Match Stan Math's exact reduction order for bitwise parity.
  double logp = 0.0;
  if (include_y_const) {
    if (vec_lgy)
      logp -= lgy_sum;
    else
      logp -= lgamma_int(y_ptr[0]) * static_cast<double>(N);
  }
  if (include_phi_const) {
    if (phi_scalar)
      logp +=
          static_cast<double>(N) * (phi0 * log_phi0 - stan::math::lgamma(phi0));
    else
      logp += vec_phi_const;
  }
  logp -= Eigen::Map<const Eigen::ArrayXd, Eigen::Aligned16>(lse_term, N).sum();
  if (include_y_theta) logp += yth_sum;
  if (include_phi_const) {
    if (vec_lgyp)
      logp += lgyp_sum;
    else
      logp += stan::math::lgamma(static_cast<double>(y_ptr[0]) + phi0) *
              static_cast<double>(N);
  }

  ctx.out.data[0] = logp;
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    if (active_xab) {
      write_glm_xab_partials(s, mask & 0x7u, ctx, d_buf, d_sum.value(),
                             d_in_s_alpha);
    }
    if (active_phi && phi_scalar) {
      s_phi[0] = g_phi_sum.value();
    }
    ctx.scratch[ctx.in[0].len + ctx.in[1].len + ctx.in[2].len + ctx.in[3].len] =
        mask != 0 ? 1.0 : 0.0;
  }
}

}  // namespace dens

// ============================================================================
// OP_NORMAL_ID_GLM_LPDF
// ============================================================================
//
// normal_id_glm_lpdf(y | X, alpha, beta, sigma): Stan Math's prim
// implementation step for step, its checks in its order, and its Eigen
// expressions, so that the sums round as Stan Math's do. A y, alpha or sigma
// of length 1 is a scalar. The scratch (normal_id_glm_scratch) holds y's
// partials only when y is active and X's only when X is active, then those
// of alpha, beta and sigma, so a large data design matrix takes no scratch.

namespace {

using GlmVec = Eigen::VectorXd;
using GlmMat = Eigen::MatrixXd;
using GlmArr = Eigen::ArrayXd;
using GlmCVec = Eigen::Map<const GlmVec>;
using GlmCMat = Eigen::Map<const GlmMat>;
using GlmCArr = Eigen::Map<const GlmArr>;

// Accelerate's dgemv for X * beta and X' * d: a large dense data design with
// data y and an active beta. fuse_glm_gather leaves exactly these calls to
// this kernel (blas::prefers_direct_normal_glm).
bool nid_glm_use_blas(const KernelCtx& ctx, const DensityMode& mode,
                      int64_t rows, int64_t cols, bool row_x) {
#ifdef STANLI_ACCELERATE
  const blas::Thresholds& t = blas::thresholds();
  return !ctx.dyn_lengths && !row_x && !mode.is_active(0) &&
         !mode.is_active(1) && mode.is_active(3) &&
         ctx.in[1].len == rows * cols && rows >= t.glm_min_rows &&
         cols >= t.glm_min_cols && blas::active();
#else
  (void)ctx;
  (void)mode;
  (void)rows;
  (void)cols;
  (void)row_x;
  return false;
#endif
}

template <typename F>
void with_scalar_or_array(const Desc& d, int64_t n, F&& f) {
  if (d.len == 1)
    f(d.data[0]);
  else
    f(GlmCArr(d.data, n));
}

}  // namespace

namespace dens {

void normal_id_glm_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "normal_id_glm_lpdf";
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const bool row_x = layout.row_vector_design();
  const int64_t cols = layout.cols;
  const Desc& y = ctx.in[0];
  const Desc& x = ctx.in[1];
  const Desc& alpha = ctx.in[2];
  const Desc& beta = ctx.in[3];
  const Desc& sigma = ctx.in[4];
  const int64_t N = row_x ? y.len : layout.rows;
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0x1fu;

  if (y.len != 1 && y.len != N)
    stan::math::check_consistent_size(kFn, "Vector of dependent variables",
                                      GlmCVec(y.data, y.len), (size_t)N);
  if (beta.len != cols)
    stan::math::check_consistent_size(
        kFn, "Weight vector", GlmCVec(beta.data, beta.len), (size_t)cols);
  if (sigma.len != 1 && sigma.len != N)
    stan::math::check_consistent_size(kFn, "Vector of scale parameters",
                                      GlmCVec(sigma.data, sigma.len),
                                      (size_t)N);
  if (alpha.len != 1 && alpha.len != N)
    stan::math::check_consistent_size(
        kFn, "Vector of intercepts", GlmCVec(alpha.data, alpha.len), (size_t)N);
  if (sigma.len == 1)
    stan::math::check_positive_finite(kFn, "Scale vector", sigma.data[0]);
  else
    stan::math::check_positive_finite(kFn, "Scale vector",
                                      GlmCVec(sigma.data, sigma.len));

  // The partials' slots, in normal_id_glm_scratch's layout.
  const bool record = !values_only(ctx) && ctx.scratch != nullptr;
  double* d_y = nullptr;
  double* d_x = nullptr;
  double* d_alpha = nullptr;
  int64_t n_partials = 0;
  if (record) {
    double* p = ctx.scratch;
    if (mode.is_active(0)) d_y = p, p += y.len;
    if (mode.is_active(1)) d_x = p, p += x.len;
    d_alpha = p;
    n_partials = (d_alpha - ctx.scratch) + alpha.len + beta.len + sigma.len;
    std::fill_n(ctx.scratch, n_partials, 0.0);
  }
  double* d_beta = record ? d_alpha + alpha.len : nullptr;
  double* d_sigma = record ? d_beta + beta.len : nullptr;
  if (y.len == 0 || sigma.len == 0 || (mode.propto && mask == 0)) {
    ctx.out.data[0] = 0.0;
    return;
  }

  ScratchMark scratch(ctx_scratch(ctx));
  Eigen::Map<GlmArr> y_scaled(scratch.alloc<double>(static_cast<size_t>(N)), N);
  const GlmCVec beta_v(beta.data, cols);
  const bool blas_path = nid_glm_use_blas(ctx, mode, layout.rows, cols, row_x);
  double y_scaled_sq_sum = 0.0;
  // y_scaled = (y - X * beta - alpha) / sigma, then the partials.
  with_scalar_or_array(sigma, N, [&](const auto& sigma_v) {
    using SigmaT = std::decay_t<decltype(sigma_v)>;
    constexpr bool kSigmaVec = !std::is_same_v<SigmaT, double>;
    const auto inv_sigma = [&] {
      if constexpr (kSigmaVec)
        return GlmArr(1.0 / sigma_v);
      else
        return 1.0 / sigma_v;
    }();
    with_scalar_or_array(y, N, [&](const auto& y_v) {
      with_scalar_or_array(alpha, N, [&](const auto& alpha_v) {
        if (row_x) {
          const double xb =
              (Eigen::Map<const Eigen::RowVectorXd>(x.data, cols) * beta_v)
                  .coeff(0, 0);
          y_scaled = (y_v - xb - alpha_v) * inv_sigma;
        } else {
          if (blas_path) {
#ifdef STANLI_ACCELERATE
            blas::gemv(false, N, cols, 1.0, x.data, N, beta.data, 0.0,
                       y_scaled.data());
#endif
          } else {
            y_scaled.matrix().noalias() = GlmCMat(x.data, N, cols) * beta_v;
          }
          y_scaled = (y_v - y_scaled - alpha_v) * inv_sigma;
        }
      });
    });
    if (!record) {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
      return;
    }
    Eigen::Map<GlmVec> mu_derivative(
        scratch.alloc<double>(static_cast<size_t>(N)), N);
    mu_derivative = (inv_sigma * y_scaled).matrix();
    if (d_y) {
      if (y.len == 1)
        d_y[0] = -mu_derivative.sum();
      else
        Eigen::Map<GlmVec>(d_y, N) = -mu_derivative;
    }
    if (d_x) {
      if (row_x)
        Eigen::Map<GlmVec>(d_x, cols) = beta_v * mu_derivative.sum();
      else
        Eigen::Map<GlmMat>(d_x, N, cols).noalias() =
            mu_derivative * beta_v.transpose();
    }
    if (mode.is_active(3)) {
      if (row_x) {
        Eigen::Map<Eigen::RowVectorXd>(d_beta, cols) =
            mu_derivative.sum() *
            Eigen::Map<const Eigen::RowVectorXd>(x.data, cols);
      } else if (blas_path) {
#ifdef STANLI_ACCELERATE
        blas::gemv(true, N, cols, 1.0, x.data, N, mu_derivative.data(), 0.0,
                   d_beta);
#endif
      } else {
        Eigen::Map<Eigen::RowVectorXd>(d_beta, cols).noalias() =
            mu_derivative.transpose() * GlmCMat(x.data, N, cols);
      }
    }
    if (mode.is_active(2)) {
      if (alpha.len == 1)
        d_alpha[0] = mu_derivative.sum();
      else
        Eigen::Map<GlmVec>(d_alpha, N) = mu_derivative;
    }
    if (mode.is_active(4)) {
      if constexpr (kSigmaVec) {
        const GlmArr y_scaled_sq = y_scaled * y_scaled;
        y_scaled_sq_sum = y_scaled_sq.sum();
        Eigen::Map<GlmArr>(d_sigma, N) = (y_scaled_sq - 1) * inv_sigma;
      } else {
        y_scaled_sq_sum = (y_scaled * y_scaled).sum();
        d_sigma[0] = (y_scaled_sq_sum - static_cast<double>(N)) * inv_sigma;
      }
    } else {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
    }
  });

  if (!std::isfinite(y_scaled_sq_sum)) {
    if (y.len == 1)
      stan::math::check_finite(kFn, "Vector of dependent variables", y.data[0]);
    else
      stan::math::check_finite(kFn, "Vector of dependent variables",
                               GlmCVec(y.data, y.len));
    stan::math::check_finite(kFn, "Weight vector", beta_v);
    check_finite_intercept(kFn, alpha);
    stan::math::check_finite(kFn, "Matrix of independent variables",
                             y_scaled_sq_sum);
  }

  double logp = 0.0;
  if (!mode.propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
  if (!mode.propto || mode.is_active(4)) {
    if (sigma.len == 1)
      logp -= N * std::log(sigma.data[0]);
    else
      logp -= GlmCArr(sigma.data, N).log().sum();
  }
  logp -= 0.5 * y_scaled_sq_sum;
  ctx.out.data[0] = logp;
  // Stan Math's reverse pass adds each partial to an adjoint that starts at
  // +0, which turns a -0 partial into +0. Do the same.
  for (int64_t i = 0; i < n_partials; ++i)
    ctx.scratch[i] = 0.0 + ctx.scratch[i];
}

// ============================================================================
// OP_BINOMIAL_LOGIT_GLM_LPMF
// ============================================================================
//
// binomial_logit_glm_lpmf(n | N, X, alpha, beta): Stan Math's prim
// implementation step for step, its checks in its order and its Eigen sums.
// idata is a GlmLayout over the successes n, then the trials N; a scalar n or
// N reads its first entry. Scratch (density_scratch<3>): the partials of X,
// alpha and beta, then the connection flag.

void binomial_logit_glm_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "binomial_logit_glm_lpmf";
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const bool row_x = layout.row_vector_design();
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t n_rows = row_x ? layout.n_outcomes / 2 : rows;
  const bool scalar_n = layout.scalar_outcome(0);
  const bool scalar_N = layout.scalar_outcome(1);
  const int* n_ptr = ctx.idata;
  const int* N_ptr = ctx.idata + n_rows;
  const int64_t n_len = scalar_n ? 1 : n_rows;
  const int64_t N_len = scalar_N ? 1 : n_rows;
  const Desc& x = ctx.in[0];
  const Desc& alpha = ctx.in[1];
  const Desc& beta = ctx.in[2];
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0x7u;
  const bool record = !values_only(ctx) && ctx.scratch != nullptr;
  const int64_t n_partials = x.len + alpha.len + beta.len;
  if (record) std::fill_n(ctx.scratch, n_partials + 1, 0.0);

  if (n_len == 0 || N_len == 0 || alpha.len == 0 || beta.len == 0 ||
      x.len == 0 || (mode.propto && mask == 0)) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const int64_t N =
      std::max({n_len, N_len, row_x ? int64_t{1} : rows, alpha.len});
  using IntCVec = Eigen::Map<const Eigen::VectorXi>;
  if (!scalar_n && !scalar_N && n_len != N_len)
    stan::math::check_consistent_sizes(
        kFn, "Successes variable", IntCVec(n_ptr, n_len),
        "Population size parameter", IntCVec(N_ptr, N_len));
  // Only a scalar count broadcasts. An array of one count is a vector to
  // Stan Math, which rejects it unless there is one instance.
  if (!scalar_n && n_len != N)
    stan::math::check_consistent_size(kFn, "Successes variable",
                                      IntCVec(n_ptr, n_len), (size_t)N);
  if (!scalar_N && N_len != N)
    stan::math::check_consistent_size(kFn, "Population size parameter",
                                      IntCVec(N_ptr, N_len), (size_t)N);
  if (beta.len != cols)
    stan::math::check_consistent_size(
        kFn, "Weight vector", GlmCVec(beta.data, beta.len), (size_t)cols);
  if (alpha.len != 1 && alpha.len != N)
    stan::math::check_consistent_size(
        kFn, "Vector of intercepts", GlmCVec(alpha.data, alpha.len), (size_t)N);
  if (!row_x && N != rows)
    stan::math::check_size_match(kFn, "Rows of Matrix of independent variables",
                                 rows, "Number of outcomes", N);
  // n in [0, N] and N >= 0, with Stan Math's messages.
  const auto n_at = [&](int64_t i) { return scalar_n ? n_ptr[0] : n_ptr[i]; };
  const auto N_at = [&](int64_t i) { return scalar_N ? N_ptr[0] : N_ptr[i]; };
  bool counts_ok = true;
  for (int64_t i = 0; i < std::max(n_len, N_len); ++i)
    counts_ok = counts_ok && n_at(i) >= 0 && n_at(i) <= N_at(i);
  if (!counts_ok) {
    const auto with_counts = [&](auto&& f) {
      using IntCArr = Eigen::Map<const Eigen::ArrayXi>;
      if (scalar_n && scalar_N)
        f(n_ptr[0], N_ptr[0]);
      else if (scalar_n)
        f(n_ptr[0], IntCArr(N_ptr, N_len));
      else if (scalar_N)
        f(IntCArr(n_ptr, n_len), N_ptr[0]);
      else
        f(IntCArr(n_ptr, n_len), IntCArr(N_ptr, N_len));
    };
    with_counts([&](const auto& n_v, const auto& N_v) {
      stan::math::check_bounded(kFn, "Successes variable", n_v, 0, N_v);
      stan::math::check_nonnegative(kFn, "Population size parameter", N_v);
    });
  }

  // theta = X * beta + alpha, then each row's log probability.
  const GlmShape s{rows, cols, false, row_x, N, N};
  ScratchMark scratch(ctx_scratch(ctx));
  Eigen::Map<GlmArr> theta(scratch.alloc<double>(static_cast<size_t>(N)), N);
  compute_linear_predictor(s, x.data, alpha.data, alpha.len, beta.data,
                           theta.data());
  Eigen::Map<GlmArr> log_inv_logit_theta(
      scratch.alloc<double>(static_cast<size_t>(N)), N);
  Eigen::Map<GlmArr> terms(scratch.alloc<double>(static_cast<size_t>(N)), N);
  for (int64_t i = 0; i < N; ++i) {
    const double t = theta[i];
    const double n_i = n_at(i), N_i = N_at(i);
    log_inv_logit_theta[i] = stan::math::log_inv_logit(t);
    terms[i] = n_i * log_inv_logit_theta[i] +
               (N_i - n_i) * stan::math::log1m_inv_logit(t);
  }
  // Stan Math sums these lazy expressions, which Eigen cannot vectorize, one
  // after another.
  const auto sum_in_order = [&](int64_t n) {
    double sum = terms[0];
    for (int64_t i = 1; i < n; ++i) sum += terms[i];
    return sum;
  };
  double logp = sum_in_order(N);
  if (!std::isfinite(logp)) {
    stan::math::check_finite(kFn, "Weight vector",
                             GlmCVec(beta.data, beta.len));
    check_finite_intercept(kFn, alpha);
    stan::math::check_finite(kFn, "Matrix of independent variables",
                             GlmCMat(x.data, row_x ? 1 : N, cols));
  }
  if (!mode.propto) {
    // Stan Math adds sum(binomial_coefficient_log(N, n)), times the rows
    // when both counts are scalars broadcast over them.
    const int64_t n_terms = std::max(n_len, N_len);
    for (int64_t i = 0; i < n_terms; ++i)
      terms[i] = stan::math::binomial_coefficient_log(N_at(i), n_at(i));
    const int64_t broadcast = n_terms == N ? 1 : N;
    logp += sum_in_order(n_terms) * broadcast;
  }
  ctx.out.data[0] = logp;
  if (!record) return;

  // d lp / d theta = n - N * inv_logit(theta).
  Eigen::Map<GlmVec> d(terms.data(), N);
  for (int64_t i = 0; i < N; ++i)
    d[i] = n_at(i) - N_at(i) * std::exp(log_inv_logit_theta[i]);
  if (mask != 0) write_glm_xab_partials(s, mask, ctx, d.data(), d.sum(), false);
  ctx.scratch[n_partials] = mask != 0 ? 1.0 : 0.0;
}

void normal_id_glm_bwd(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  // The forward's layout: y's and X's partials are present exactly when
  // they are active.
  for (int k = 0; k < 5; ++k) {
    if (k < 2 && !mode.is_active(k)) continue;
    if (mode.is_active(k) && ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i)
        ctx.in_adj[k].data[i] += w * s[i];
    s += ctx.in[k].len;
  }
}

int64_t normal_id_glm_scratch(const KernelShape& shape) {
  const DensityMode mode = density_mode(shape);
  int64_t n = shape.in_len[2] + shape.in_len[3] + shape.in_len[4];
  if (mode.is_active(0)) n += shape.in_len[0];
  if (mode.is_active(1)) n += shape.in_len[1];
  return n;
}

}  // namespace dens

}  // namespace stanli
