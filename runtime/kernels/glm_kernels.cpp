// Pure-double forward + closed-form reverse-AD kernels for:
//   - OP_BERNOULLI_LOGIT_GLM_LPMF
//   - OP_POISSON_LOG_GLM_LPMF
//   - OP_NEG_BINOMIAL_2_LOG_GLM_LPMF
//   - OP_NORMAL_ID_GLM_LPDF
//
// Zero Stan Math autodiff tape (no rvar, no var, no nested_rev_autodiff) and
// no <stan/math/prim.hpp> aggregate: only Eigen + prim/err + digamma.
#include <stanli/block_math.hpp>
#include <stanli/block_math_prim.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>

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
    stanli::checks::check_consistent_size(fn, "Vector of dependent variables",
                                          y_vec, (size_t)s.n_instances);
  }
  if (ctx.in[2].len != s.cols) {
    Eigen::Map<const Eigen::VectorXd> beta(ctx.in[2].data, ctx.in[2].len);
    stanli::checks::check_consistent_size(fn, "Weight vector", beta,
                                          (size_t)s.cols);
  }
  if (has_phi && ctx.in[3].len != 1 && ctx.in[3].len != s.n_instances) {
    Eigen::Map<const Eigen::VectorXd> phi(ctx.in[3].data, ctx.in[3].len);
    stanli::checks::check_consistent_size(fn, "Vector of precision parameters",
                                          phi, (size_t)s.n_instances);
  }
  if (ctx.in[1].len != 1 && ctx.in[1].len != s.n_instances) {
    Eigen::Map<const Eigen::VectorXd> alpha(ctx.in[1].data, ctx.in[1].len);
    stanli::checks::check_consistent_size(fn, "Vector of intercepts", alpha,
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
    stanli::checks::check_finite(fn, "Intercept", alpha.data[0]);
  else
    stanli::checks::check_finite(
        fn, "Intercept",
        Eigen::Map<const Eigen::VectorXd>(alpha.data, alpha.len));
}

void run_block_unary_chunked(const double* in, double* out, int64_t n,
                             void (*fn)(const double*, double*, int) noexcept) {
  constexpr int64_t kMaxChunk = 1 << 20;
  for (int64_t off = 0; off < n; off += kMaxChunk) {
    const int m = static_cast<int>(std::min<int64_t>(n - off, kMaxChunk));
    fn(in + off, out + off, m);
  }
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
      stanli::checks::check_bounded(kFn, "Vector of dependent variables",
                                    ctx.idata[0], 0, 1);
    else
      stanli::checks::check_bounded(
          kFn, "Vector of dependent variables",
          Eigen::Map<const Eigen::VectorXi>(ctx.idata, s.y_len), 0, 1);
  }

  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 0x7u;
  if ((mode.propto && mask == 0) || s.n_instances == 0) {
    if (mode.propto && mask == 0 && s.n_instances > 0) {
      stanli::checks::check_finite(
          kFn, "Weight vector",
          Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
      check_finite_intercept(kFn, ctx.in[1]);
      stanli::checks::check_finite(
          kFn, "Matrix of independent variables",
          Eigen::Map<const Eigen::VectorXd>(ctx.in[0].data, ctx.in[0].len));
    }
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
  const bool use_block = N >= 16 && all_finite(eta_buf, N);
  if (use_block) {
    double* neg_abs = scratch.alloc<double>(static_cast<size_t>(N));
    double* e_buf = scratch.alloc<double>(static_cast<size_t>(N));
    double* l1p_buf = scratch.alloc<double>(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) neg_abs[i] = -std::fabs(eta_buf[i]);
    run_block_unary_chunked(neg_abs, e_buf, N, block_math::block_exp);
    run_block_unary_chunked(e_buf, l1p_buf, N,
                            block_math::block_log1p_unchecked);
    for (int64_t i = 0; i < N; ++i) {
      const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
      const double sign = yi ? 1.0 : -1.0;
      const double yt = sign * eta_buf[i];
      const double e = e_buf[i];
      double lp_i;
      double d_i;
      if (yt > kCutoff) {
        lp_i = -e;
        d_i = sign * e;
      } else if (yt < -kCutoff) {
        lp_i = yt;
        d_i = sign;
      } else if (yt >= 0.0) {
        lp_i = -l1p_buf[i];
        d_i = sign * (e / (1.0 + e));
      } else {
        lp_i = yt - l1p_buf[i];
        d_i = sign / (1.0 + e);
      }
      lp_sum.add(lp_i);
      if (need_grad) {
        d_buf[i] = d_i;
        d_sum.add(d_i);
      }
    }
  } else {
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
  }

  const double logp = lp_sum.value();
  if (!std::isfinite(logp)) {
    stanli::checks::check_finite(
        kFn, "Weight vector",
        Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
    check_finite_intercept(kFn, ctx.in[1]);
    for (int64_t i = 0; i < N; ++i) {
      const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
      eta_buf[i] *= (yi ? 1.0 : -1.0);
    }
    stanli::checks::check_finite(kFn, "Matrix of independent variables",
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
      stanli::checks::check_nonnegative(kFn, "Vector of dependent variables",
                                        ctx.idata[0]);
    else
      stanli::checks::check_nonnegative(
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
    if (mode.propto && mask == 0 && s.n_instances > 0) {
      stanli::checks::check_finite(
          kFn, "Weight vector",
          Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
      check_finite_intercept(kFn, ctx.in[1]);
      stanli::checks::check_finite(
          kFn, "Matrix of independent variables",
          Eigen::Map<const Eigen::VectorXd>(ctx.in[0].data, ctx.in[0].len));
    }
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
  const bool use_block_exp = N >= 16 && all_finite(theta_buf, N);
  double* exp_buf = nullptr;
  if (use_block_exp) {
    exp_buf = scratch.alloc<double>(static_cast<size_t>(N));
    run_block_unary_chunked(theta_buf, exp_buf, N, block_math::block_exp);
  }
  for (int64_t i = 0; i < N; ++i) {
    const int yi = s.scalar_y ? y_ptr[0] : y_ptr[i];
    const double yd = static_cast<double>(yi);
    const double th = theta_buf[i];
    const double exp_th = use_block_exp ? exp_buf[i] : std::exp(th);
    const double d_i = yd - exp_th;
    d_sum.add(d_i);
    if (need_grad) d_buf[i] = d_i;
    lp_sum.add(yd * th - exp_th);
    if (vec_norm && yi > 1) lgy_sum.add(lgamma_int(yi));
  }

  const double d_total = d_sum.value();
  if (!std::isfinite(d_total)) {
    stanli::checks::check_finite(
        kFn, "Weight vector",
        Eigen::Map<const Eigen::VectorXd>(ctx.in[2].data, ctx.in[2].len));
    check_finite_intercept(kFn, ctx.in[1]);
    stanli::checks::check_finite(
        kFn, "Matrix of independent variables",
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
    stanli::checks::check_finite(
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
      stanli::checks::check_nonnegative(kFn, "Failures variables",
                                        ctx.idata[0]);
    else
      stanli::checks::check_nonnegative(
          kFn, "Failures variables",
          Eigen::Map<const Eigen::VectorXi>(ctx.idata, s.y_len));
  }
  if (!all_positive_finite(ctx.in[3].data, ctx.in[3].len)) {
    if (ctx.in[3].len == 1)
      stanli::checks::check_positive_finite(kFn, "Precision parameter",
                                            ctx.in[3].data[0]);
    else
      stanli::checks::check_positive_finite(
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
    stanli::checks::check_finite(
        kFn, "Matrix of independent variables",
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
// this kernel (dense_blas::prefers_direct_normal_glm).
bool nid_glm_use_blas(const KernelCtx& ctx, const DensityMode& mode,
                      int64_t rows, int64_t cols, bool row_x) {
  return !row_x && !mode.is_active(0) && !mode.is_active(1) &&
         mode.is_active(3) && ctx.in[1].len == rows * cols &&
         dense_blas::use_glm_gemv(rows, cols);
}

template <bool AVec, bool WriteDa>
std::pair<double, double> fuse_scalar_sigma_pass(int64_t N,
                                                 const double* __restrict yp,
                                                 const double* __restrict ap,
                                                 double a0, double inv_s0,
                                                 double* __restrict ys,
                                                 double* __restrict d_alpha) {
  using A4 = Eigen::Array4d;
  block_math::CompensatedSum sq_total, sm_total;
  const A4 a_const = A4::Constant(a0);
  for (int64_t off = 0; off < N; off += 256) {
    const int64_t end = std::min(off + 256, N);
    A4 sq = A4::Zero(), sm = A4::Zero();
    int64_t i = off;
    for (; i + 4 <= end; i += 4) {
      A4 a = a_const;
      if constexpr (AVec) a = Eigen::Map<const A4>(ap + i);
      const A4 r =
          (Eigen::Map<const A4>(yp + i) - Eigen::Map<const A4>(ys + i) - a) *
          inv_s0;
      Eigen::Map<A4>(ys + i) = r;
      if constexpr (WriteDa) Eigen::Map<A4>(d_alpha + i) = r * inv_s0;
      sq += r * r, sm += r;
    }
    double sq_s = sq.sum(), sm_s = sm.sum();
    for (; i < end; ++i) {
      const double r = (yp[i] - ys[i] - (AVec ? ap[i] : a0)) * inv_s0;
      ys[i] = r;
      if constexpr (WriteDa) d_alpha[i] = r * inv_s0;
      sq_s += r * r, sm_s += r;
    }
    sq_total.add(sq_s), sm_total.add(sm_s);
  }
  return {sq_total.value(), sm_total.value()};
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
    stanli::checks::check_consistent_size(kFn, "Vector of dependent variables",
                                          GlmCVec(y.data, y.len), (size_t)N);
  if (beta.len != cols)
    stanli::checks::check_consistent_size(
        kFn, "Weight vector", GlmCVec(beta.data, beta.len), (size_t)cols);
  if (sigma.len != 1 && sigma.len != N)
    stanli::checks::check_consistent_size(kFn, "Vector of scale parameters",
                                          GlmCVec(sigma.data, sigma.len),
                                          (size_t)N);
  if (alpha.len != 1 && alpha.len != N)
    stanli::checks::check_consistent_size(
        kFn, "Vector of intercepts", GlmCVec(alpha.data, alpha.len), (size_t)N);
  if (sigma.len == 1)
    stanli::checks::check_positive_finite(kFn, "Scale vector", sigma.data[0]);
  else
    stanli::checks::check_positive_finite(kFn, "Scale vector",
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
    if (mode.propto && mask == 0 && y.len > 0 && sigma.len > 0) {
      stanli::checks::check_finite(kFn, "Weight vector",
                                   GlmCVec(beta.data, beta.len));
      check_finite_intercept(kFn, alpha);
      stanli::checks::check_finite(kFn, "Matrix of independent variables",
                                   GlmCVec(x.data, x.len));
      stanli::checks::check_finite(kFn, "Vector of dependent variables",
                                   GlmCVec(y.data, y.len));
    }
    ctx.out.data[0] = 0.0;
    return;
  }

  ScratchMark scratch(ctx_scratch(ctx));
  Eigen::Map<GlmArr> y_scaled(scratch.alloc<double>(static_cast<size_t>(N)), N);
  const GlmCVec beta_v(beta.data, cols);
  double y_scaled_sq_sum = 0.0;
  const bool blas_path = nid_glm_use_blas(ctx, mode, layout.rows, cols, row_x);
  const bool sigma_vec = sigma.len != 1;
  const double inv_s0 = sigma_vec ? 0.0 : 1.0 / sigma.data[0];
  const bool fused_blas = blas_path && !sigma_vec && record && y.len == N &&
                          (alpha.len == 1 || alpha.len == N) &&
                          inv_s0 >= 1e-100 && inv_s0 <= 1e10;
  if (fused_blas) {
    dense_blas::gemv(false, N, cols, 1.0, x.data, N, beta.data, 0.0,
                     y_scaled.data());
    const auto run = alpha.len == 1      ? &fuse_scalar_sigma_pass<false, false>
                     : mode.is_active(2) ? &fuse_scalar_sigma_pass<true, true>
                                         : &fuse_scalar_sigma_pass<true, false>;
    const auto [y_sq, y_sum] =
        run(N, y.data, alpha.data, alpha.len == 1 ? alpha.data[0] : 0.0, inv_s0,
            y_scaled.data(), d_alpha);
    y_scaled_sq_sum = y_sq;
    dense_blas::gemv(true, N, cols, inv_s0, x.data, N, y_scaled.data(), 0.0,
                     d_beta);
    const double underflow_cut = inv_s0 > 1.0 ? inv_s0 * 1e-300 : 0.0;
    if (std::isfinite(y_sq) &&
        std::any_of(d_beta, d_beta + cols, [underflow_cut](double v) {
          return !std::isfinite(v) || (v != 0.0 && !std::isnormal(v)) ||
                 std::fabs(v) < underflow_cut;
        })) {
      Eigen::Map<GlmVec> mu(scratch.alloc<double>(static_cast<size_t>(N)), N);
      mu = (inv_s0 * y_scaled).matrix();
      dense_blas::gemv(true, N, cols, 1.0, x.data, N, mu.data(), 0.0, d_beta);
    }
    if (mode.is_active(2) && alpha.len == 1) {
      double a_sum = y_sum * inv_s0;
      if (!std::isfinite(a_sum))
        for (int64_t i = a_sum = 0; i < N; ++i) a_sum += y_scaled[i] * inv_s0;
      d_alpha[0] = a_sum;
    }
    if (mode.is_active(4))
      d_sigma[0] = (y_sq - static_cast<double>(N)) * inv_s0;
  }
  double* inv_sigma_buf =
      sigma_vec ? scratch.alloc<double>(static_cast<size_t>(N)) : nullptr;
  if (sigma_vec)
    Eigen::Map<GlmArr>(inv_sigma_buf, N) = 1.0 / GlmCArr(sigma.data, N);

  if (fused_blas) {
  } else if (row_x) {
    const double xb =
        (Eigen::Map<const Eigen::RowVectorXd>(x.data, cols) * beta_v)
            .coeff(0, 0);
    const int64_t y_stride = y.len == 1 ? 0 : 1;
    const int64_t a_stride = alpha.len == 1 ? 0 : 1;
    const int64_t s_stride = sigma_vec ? 1 : 0;
    const double* const inv_s_ptr = sigma_vec ? inv_sigma_buf : &inv_s0;
    for (int64_t i = 0; i < N; ++i) {
      y_scaled[i] = (y.data[i * y_stride] - xb - alpha.data[i * a_stride]) *
                    inv_s_ptr[i * s_stride];
    }
  } else {
    if (blas_path) {
      dense_blas::gemv(false, N, cols, 1.0, x.data, N, beta.data, 0.0,
                       y_scaled.data());
    } else {
      y_scaled.matrix().noalias() = GlmCMat(x.data, N, cols) * beta_v;
    }
    if (!sigma_vec && y.len == N && alpha.len == 1) {
      y_scaled = (GlmCArr(y.data, N) - y_scaled - alpha.data[0]) * inv_s0;
    } else if (!sigma_vec && y.len == N && alpha.len == N) {
      y_scaled =
          (GlmCArr(y.data, N) - y_scaled - GlmCArr(alpha.data, N)) * inv_s0;
    } else {
      const int64_t y_stride = y.len == 1 ? 0 : 1;
      const int64_t a_stride = alpha.len == 1 ? 0 : 1;
      const int64_t s_stride = sigma_vec ? 1 : 0;
      const double* const inv_s_ptr = sigma_vec ? inv_sigma_buf : &inv_s0;
      for (int64_t i = 0; i < N; ++i) {
        y_scaled[i] =
            (y.data[i * y_stride] - y_scaled[i] - alpha.data[i * a_stride]) *
            inv_s_ptr[i * s_stride];
      }
    }
  }

  if (fused_blas) {
  } else if (!record) {
    y_scaled_sq_sum = (y_scaled * y_scaled).sum();
  } else {
    Eigen::Map<GlmVec> mu_derivative(
        scratch.alloc<double>(static_cast<size_t>(N)), N);
    if (sigma_vec)
      mu_derivative =
          (Eigen::Map<const GlmArr>(inv_sigma_buf, N) * y_scaled).matrix();
    else
      mu_derivative = (inv_s0 * y_scaled).matrix();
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
        dense_blas::gemv(true, N, cols, 1.0, x.data, N, mu_derivative.data(),
                         0.0, d_beta);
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
      if (sigma_vec) {
        const GlmArr y_scaled_sq = y_scaled * y_scaled;
        y_scaled_sq_sum = y_scaled_sq.sum();
        Eigen::Map<GlmArr>(d_sigma, N) =
            (y_scaled_sq - 1) * Eigen::Map<const GlmArr>(inv_sigma_buf, N);
      } else {
        y_scaled_sq_sum = (y_scaled * y_scaled).sum();
        d_sigma[0] = (y_scaled_sq_sum - static_cast<double>(N)) * inv_s0;
      }
    } else {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
    }
  }

  if (!std::isfinite(y_scaled_sq_sum)) {
    if (y.len == 1)
      stanli::checks::check_finite(kFn, "Vector of dependent variables",
                                   y.data[0]);
    else
      stanli::checks::check_finite(kFn, "Vector of dependent variables",
                                   GlmCVec(y.data, y.len));
    stanli::checks::check_finite(kFn, "Weight vector", beta_v);
    check_finite_intercept(kFn, alpha);
    stanli::checks::check_finite(kFn, "Matrix of independent variables",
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
