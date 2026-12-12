// Pure-double forward + closed-form reverse-AD kernels for:
//   - OP_DIRICHLET_LPDF
//   - OP_BERNOULLI_LOGIT_GLM_LPMF
//   - OP_POISSON_LOG_GLM_LPMF
//   - OP_NEG_BINOMIAL_2_LOG_GLM_LPMF
//
// Zero Stan Math autodiff tape (no rvar, no var, no nested_rev_autodiff) and
// no <stan/math/prim.hpp> aggregate: only Eigen + prim/err + digamma.
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_consistent_size.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/err/check_simplex.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

constexpr int64_t kStackN = 1024;

// Knuth TwoSum compensated accumulator, matching stdlib_density.hpp:
// returns the plain sum once any non-finite term appears.
struct GlmCompensatedSum {
  double sum = 0.0;
  double error = 0.0;
  double plain = 0.0;
  int64_t n = 0;

  void add(double x) {
    if (n++ == 0) {
      sum = plain = x;
      return;
    }
    two_sum_into(sum, x, error);
    plain += x;
  }

  double value() const {
    if (n <= 1 || !std::isfinite(plain)) return plain;
    return sum + error;
  }
};

inline double lgamma_int(int y) {
  static constexpr int kTableN = 512;
  static const auto kTable = []() {
    std::array<double, kTableN> t{};
    t[0] = 0.0;
    t[1] = 0.0;
    for (int k = 2; k < kTableN; ++k)
      t[(size_t)k] = stan::math::lgamma(static_cast<double>(k) + 1.0);
    return t;
  }();
  if (y < kTableN) return kTable[(size_t)y];
  return stan::math::lgamma(static_cast<double>(y) + 1.0);
}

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
// OP_DIRICHLET_LPDF
// ============================================================================

void dirichlet_fwd(KernelCtx& ctx) {
  static constexpr const char* kFn = "dirichlet_lpdf";
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 2);
  const int64_t width = layout.width;
  const int64_t c0 = layout.count[0];
  const int64_t c1 = layout.count[1];
  if (c0 != c1 && c0 != 1 && c1 != 1)
    throw std::invalid_argument(
        "dirichlet_lpdf: inconsistent sizes of probabilities and prior sample "
        "sizes");
  const int64_t t_length = (c0 == 0 || c1 == 0) ? 0 : std::max(c0, c1);

  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const unsigned mask = mode.active & 3u;
  const bool a0 = (mask & 1u) != 0;
  const bool a1 = (mask & 2u) != 0;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;

  if (t_length == 0) {
    ctx.out.data[0] = 0.0;
    if (need_grad) std::fill_n(ctx.scratch, ctx.in[0].len + ctx.in[1].len, 0.0);
    return;
  }

  for (int64_t t = 0; t < t_length; ++t) {
    const double* a_t = ctx.in[1].data + (c1 == 1 ? 0 : t * width);
    const double* th_t = ctx.in[0].data + (c0 == 1 ? 0 : t * width);
    stan::math::check_positive(kFn, "prior sample sizes",
                               Eigen::Map<const Eigen::VectorXd>(a_t, width));
    stan::math::check_simplex(kFn, "probabilities",
                              Eigen::Map<const Eigen::VectorXd>(th_t, width));
  }

  if (need_grad) std::fill_n(ctx.scratch, ctx.in[0].len + ctx.in[1].len, 0.0);

  if (propto && mask == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }

  const bool include_alpha_norm = !propto || a1;
  const bool include_theta_term = !propto || a0 || a1;
  double* s_theta = need_grad ? ctx.scratch : nullptr;
  double* s_alpha = need_grad ? (ctx.scratch + ctx.in[0].len) : nullptr;

  Eigen::ArrayXXd theta_dbl(width, t_length);
  Eigen::ArrayXXd alpha_dbl(width, t_length);
  for (int64_t t = 0; t < t_length; ++t) {
    theta_dbl.col(t) = Eigen::Map<const Eigen::ArrayXd>(
        ctx.in[0].data + (c0 == 1 ? 0 : t * width), width);
    alpha_dbl.col(t) = Eigen::Map<const Eigen::ArrayXd>(
        ctx.in[1].data + (c1 == 1 ? 0 : t * width), width);
  }

  double lp = 0.0;
  if (include_alpha_norm) {
    lp += (stan::math::lgamma(alpha_dbl.colwise().sum()) -
           stan::math::lgamma(alpha_dbl).colwise().sum())
              .sum();
  }

  const Eigen::ArrayXXd alpha_m_1 = alpha_dbl - 1.0;
  const Eigen::ArrayXXd theta_log = theta_dbl.log();

  if (include_theta_term) {
    lp += (theta_log * alpha_m_1).sum();
  }

  if (need_grad) {
    if (a0) {
      for (int64_t t = 0; t < t_length; ++t) {
        Eigen::Map<Eigen::ArrayXd>(s_theta + (c0 == 1 ? 0 : t * width),
                                   width) +=
            alpha_m_1.col(t) / theta_dbl.col(t);
      }
    }
    if (a1) {
      for (int64_t t = 0; t < t_length; ++t) {
        Eigen::Map<Eigen::ArrayXd>(s_alpha + (c1 == 1 ? 0 : t * width),
                                   width) +=
            stan::math::digamma(alpha_dbl.col(t).sum()) -
            stan::math::digamma(alpha_dbl.col(t)) + theta_log.col(t);
      }
    }
  }
  ctx.out.data[0] = lp;
}

void dirichlet_bwd(KernelCtx& ctx) {
  const unsigned mask = density_mode(ctx).active & 3u;
  const double* s = ctx.scratch;
  for (int k = 0; k < 2; ++k) {
    if (((mask >> k) & 1u) != 0 && ctx.in_adj[k].data != nullptr)
      Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) +=
          ctx.out_adj * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
    s += ctx.in[k].len;
  }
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

  double eta_stack[kStackN];
  double d_stack[kStackN];
  std::vector<double> eta_heap;
  std::vector<double> d_heap;
  double* eta_buf = eta_stack;
  if (N > kStackN) {
    eta_heap.resize(static_cast<size_t>(N));
    eta_buf = eta_heap.data();
  }
  double* d_buf = nullptr;
  if (need_grad) {
    if (d_in_s_alpha) {
      d_buf = ctx.scratch + ctx.in[0].len;
    } else if (N <= kStackN) {
      d_buf = d_stack;
    } else {
      d_heap.resize(static_cast<size_t>(N));
      d_buf = d_heap.data();
    }
  }

  compute_linear_predictor(s, ctx.in[0].data, ctx.in[1].data, ctx.in[1].len,
                           ctx.in[2].data, eta_buf);

  static constexpr double kCutoff = 20.0;
  GlmCompensatedSum lp_sum;
  GlmCompensatedSum d_sum;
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

  alignas(64) double theta_stack[kStackN];
  alignas(64) double d_stack[kStackN];
  Eigen::ArrayXd theta_heap, d_heap;
  double* theta_buf = theta_stack;
  if (N > kStackN) {
    theta_heap.resize(N);
    theta_buf = theta_heap.data();
  }
  double* d_buf = nullptr;
  if (need_grad) {
    if (d_in_s_alpha) {
      d_buf = ctx.scratch + ctx.in[0].len;
    } else if (N <= kStackN) {
      d_buf = d_stack;
    } else {
      d_heap.resize(N);
      d_buf = d_heap.data();
    }
  }

  compute_linear_predictor(s, ctx.in[0].data, ctx.in[1].data, ctx.in[1].len,
                           ctx.in[2].data, theta_buf);

  const bool keep_norm = !mode.propto;
  const int* y_ptr = ctx.idata;
  const bool vec_norm = keep_norm && !s.scalar_y;
  GlmCompensatedSum lgy_sum;
  GlmCompensatedSum lp_sum;
  GlmCompensatedSum d_sum;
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

  double theta_stack[kStackN];
  double d_stack[kStackN];
  std::vector<double> theta_heap;
  std::vector<double> d_heap;
  double* theta_buf = theta_stack;
  if (N > kStackN) {
    theta_heap.resize(static_cast<size_t>(N));
    theta_buf = theta_heap.data();
  }
  double* d_buf = nullptr;
  if (need_xab_grad) {
    if (d_in_s_alpha) {
      d_buf = ctx.scratch + ctx.in[0].len;
    } else if (N <= kStackN) {
      d_buf = d_stack;
    } else {
      d_heap.resize(static_cast<size_t>(N));
      d_buf = d_heap.data();
    }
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

  alignas(64) double lse_term_stack[kStackN];
  alignas(64) double lph_stack[kStackN];
  alignas(64) double te_stack[kStackN];
  Eigen::ArrayXd lse_heap, lph_heap, te_heap;
  double* lse_term = lse_term_stack;
  double* lph_buf = lph_stack;
  double* te_buf = te_stack;
  if (N > kStackN) {
    lse_heap.resize(N);
    lse_term = lse_heap.data();
    if (!phi_scalar) {
      lph_heap.resize(N);
      lph_buf = lph_heap.data();
    }
    if (need_grad) {
      te_heap.resize(N);
      te_buf = te_heap.data();
    }
  }
  if (!phi_scalar) {
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(lph_buf, N) =
        Eigen::Map<const Eigen::ArrayXd>(phi_ptr, N).log();
  }
  if (need_grad) {
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16>(te_buf, N) =
        Eigen::Map<const Eigen::ArrayXd>(theta_buf, N).exp();
  }

  GlmCompensatedSum d_sum;
  GlmCompensatedSum g_phi_sum;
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

void register_dirichlet_kernel() {
  Kernel dirichlet{dirichlet_fwd, dirichlet_bwd, sum_in_lens, nullptr,
                   backward_reads_none};
  dirichlet.derivative_mechanism = "closed form";
  register_kernel(OP_DIRICHLET_LPDF, dirichlet);
}

}  // namespace stanli
