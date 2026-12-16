// normal_id_glm_lpdf, split from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/prob/normal_id_glm_lpdf.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sum.hpp>

namespace stanli {
namespace {

// ---- normal_id_glm_lpdf(y | X, alpha, beta, sigma) ------------------------
// Preserve the established activity and broadcast overloads while recording
// Stan Math's analytical partials directly, without a temporary var tape.
double nid_glm_eval(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const bool y_var = mode.is_active(0);
  const bool x_var = mode.is_active(1);
  sink s;
  double* partials = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    if ((k == 0 && !y_var) || (k == 1 && !x_var)) continue;
    s.len[k] = ctx.in[k].len;
    if (!values_only(ctx)) {
      s.buf[k] = partials;
      partials += ctx.in[k].len;
    }
  }
  sink_scope active(s);
  const bool one_y = ctx.in[0].len == 1;
  CMapV yd(ctx.in[0].data, ctx.in[0].len);
  CMapM Xd(ctx.in[1].data, rows, cols);
  const auto Xv = as_rvar_matrix(ctx.in[1], rows, cols);
  const auto yv = as_rvar(ctx.in[0]);
  const auto alpha = as_rvar(ctx.in[2]);
  const auto beta = as_rvar(ctx.in[3]);
  const auto sigma = as_rvar(ctx.in[4]);
  const bool one_a = ctx.in[2].len == 1, one_s = ctx.in[4].len == 1;
  const bool sigma_data = propto && !mode.is_active(4);
  const bool others_data = propto && (mode.active & 0xfu) == 0;
  if (!values_only(ctx) && sigma_data)
    for (int k = others_data ? 2 : 4; k <= 4; ++k)
      if (s.buf[k]) std::fill_n(s.buf[k], ctx.in[k].len, 0.0);
  auto call = [&](const auto& y, const auto& x, const auto& a,
                  const auto& scale) {
    record_probability_call([&] {
      return propto
                 ? stan::math::normal_id_glm_lpdf<true>(y, x, a, beta, scale)
                 : stan::math::normal_id_glm_lpdf<false>(y, x, a, beta, scale);
    });
  };
  auto call_data_scale = [&](const auto& y, const auto& x, const auto& a,
                             const auto& b, const auto& scale) {
    record_probability_call([&] {
      return stan::math::normal_id_glm_lpdf<true>(y, x, a, b, scale);
    });
  };
  auto with_scale_data = [&](auto&& f) {
    if (one_s)
      f(ctx.in[4].data[0]);
    else
      f(CMapV(ctx.in[4].data, ctx.in[4].len));
  };
  auto dispatch = [&](const auto& y, const auto& x) {
    if (sigma_data) {
      with_scale_data([&](const auto& scale) {
        if (one_a)
          call_data_scale(y, x, alpha(0), beta, scale);
        else
          call_data_scale(y, x, alpha, beta, scale);
      });
    } else if (one_a && one_s) {
      call(y, x, alpha(0), sigma(0));
    } else if (one_a) {
      call(y, x, alpha(0), sigma);
    } else if (one_s) {
      call(y, x, alpha, sigma(0));
    } else {
      call(y, x, alpha, sigma);
    }
  };
  const bool row_x = layout.row_vector_design();
  auto pick_x = [&](const auto& y) {
    if (row_x) {
      if (x_var)
        dispatch(y, Xv.row(0));
      else
        dispatch(y, Xd.row(0));
    } else if (x_var) {
      dispatch(y, Xv);
    } else {
      dispatch(y, Xd);
    }
  };
  if (sigma_data && others_data) {
    const CMapV beta_data(ctx.in[3].data, ctx.in[3].len);
    auto all_data = [&](const auto& y, const auto& x) {
      with_scale_data([&](const auto& scale) {
        if (one_a)
          call_data_scale(y, x, ctx.in[2].data[0], beta_data, scale);
        else
          call_data_scale(y, x, CMapV(ctx.in[2].data, ctx.in[2].len), beta_data,
                          scale);
      });
    };
    auto pick_data_x = [&](const auto& y) {
      if (row_x)
        all_data(y, Xd.row(0));
      else
        all_data(y, Xd);
    };
    if (one_y)
      pick_data_x(ctx.in[0].data[0]);
    else
      pick_data_x(yd);
  } else if (y_var) {
    if (one_y)
      pick_x(yv(0));
    else
      pick_x(yv);
  } else if (one_y) {
    pick_x(ctx.in[0].data[0]);
  } else {
    pick_x(yd);
  }
  // The previous unit reverse accumulated each partial into an initially
  // positive-zero adjoint. Preserve that addition, including signed zero.
  if (!values_only(ctx))
    for (int k = 0; k < 5; ++k)
      if (s.buf[k])
        for (int64_t i = 0; i < s.len[k]; ++i) s.buf[k][i] = 0.0 + s.buf[k][i];
  return s.value;
}

int64_t nid_glm_scratch(const KernelShape& shape) {
  const DensityMode mode = density_mode(shape);
  int64_t n = shape.in_len[2] + shape.in_len[3] + shape.in_len[4];
  if (mode.is_active(0)) n += shape.in_len[0];
  if (mode.is_active(1)) n += shape.in_len[1];
  return n;
}

#ifdef STANLI_ACCELERATE
// normal_id_glm with data y (one per row) and a data design X, and an active
// beta: Stan Math's prim normal_id_glm_lpdf step for step, with X * beta and
// X' * mu_derivative from dgemv. The partials of alpha, beta and sigma go to
// scratch in nid_glm_eval's layout, so nid_glm_bwd reads them.
double nid_glm_blas_value(KernelCtx& ctx) {
  static constexpr const char* function = "normal_id_glm_lpdf";
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const bool alpha_var = mode.is_active(2), sigma_var = mode.is_active(4);
  const int64_t na = ctx.in[2].len, ns = ctx.in[4].len;
  CMapV y(ctx.in[0].data, rows), beta(ctx.in[3].data, cols);
  CMapV alpha(ctx.in[2].data, na), sigma(ctx.in[4].data, ns);
  const double* x = ctx.in[1].data;
  if (ns == 1)
    stan::math::check_positive_finite(function, "Scale vector", sigma(0));
  else
    stan::math::check_positive_finite(function, "Scale vector", sigma);
  const bool record = !values_only(ctx);
  if (rows == 0 || ns == 0) {
    if (record) std::fill_n(ctx.scratch, na + cols + ns, 0.0);
    return 0;
  }

  double* d_alpha = nullptr;
  double* d_beta = nullptr;
  double* d_sigma = nullptr;
  if (record) {
    d_alpha = ctx.scratch;
    d_beta = d_alpha + na;
    d_sigma = d_beta + cols;
    std::fill_n(ctx.scratch, na + cols + ns, 0.0);
  }

  Eigen::ArrayXd y_scaled(rows);
  blas::gemv(false, rows, cols, 1.0, x, rows, beta.data(), 0.0,
             y_scaled.data());
  double y_scaled_sq_sum;
  const auto finish = [&](const auto& inv_sigma) {
    if (na == 1)
      y_scaled = (y.array() - y_scaled - alpha(0)) * inv_sigma;
    else
      y_scaled = (y.array() - y_scaled - alpha.array()) * inv_sigma;
    if (!record) {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
      return;
    }
    const VecD mu_derivative = (inv_sigma * y_scaled).matrix();
    blas::gemv(true, rows, cols, 1.0, x, rows, mu_derivative.data(), 0.0,
               d_beta);
    if (alpha_var) {
      if (na == 1)
        d_alpha[0] = mu_derivative.sum();
      else
        Eigen::Map<VecD>(d_alpha, na) = mu_derivative;
    }
    if (sigma_var) {
      if constexpr (std::is_same_v<std::decay_t<decltype(inv_sigma)>, double>) {
        y_scaled_sq_sum = (y_scaled * y_scaled).sum();
        d_sigma[0] = (y_scaled_sq_sum - double(rows)) * inv_sigma;
      } else {
        const Eigen::ArrayXd y_scaled_sq = y_scaled * y_scaled;
        y_scaled_sq_sum = y_scaled_sq.sum();
        Eigen::Map<Eigen::ArrayXd>(d_sigma, ns) = (y_scaled_sq - 1) * inv_sigma;
      }
    } else {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
    }
  };
  if (ns == 1)
    finish(1.0 / sigma(0));
  else
    finish((1.0 / sigma.array()).eval());

  if (!std::isfinite(y_scaled_sq_sum)) {
    stan::math::check_finite(function, "Vector of dependent variables", y);
    stan::math::check_finite(function, "Weight vector", beta);
    if (na == 1)
      stan::math::check_finite(function, "Intercept", alpha(0));
    else
      stan::math::check_finite(function, "Intercept", alpha);
    stan::math::check_finite(function, "Matrix of independent variables",
                             y_scaled_sq_sum);
  }
  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * rows;
  if (!propto || sigma_var) {
    if (ns == 1)
      logp -= rows * std::log(sigma(0));
    else
      logp -= stan::math::sum(stan::math::log(sigma));
  }
  logp -= 0.5 * y_scaled_sq_sum;
  if (record)
    for (int64_t i = 0; i < na + cols + ns; ++i)
      ctx.scratch[i] = 0.0 + ctx.scratch[i];
  return logp;
}
#endif

void nid_glm_fwd(KernelCtx& ctx) {
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && ctx.n_in == 5) {
    const DensityMode mode = density_mode(ctx);
    const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
    const int64_t rows = layout.rows, cols = layout.cols;
    const int64_t na = ctx.in[2].len, ns = ctx.in[4].len;
    const blas::Thresholds& t = blas::thresholds();
    if (!mode.is_active(0) && !mode.is_active(1) && mode.is_active(3) &&
        !mode.elementwise && !layout.row_vector_design() &&
        ctx.in[0].len == rows && ctx.in[1].len == rows * cols &&
        ctx.in[3].len == cols && (na == 1 || na == rows) &&
        (ns == 1 || ns == rows) && rows >= t.glm_min_rows &&
        cols >= t.glm_min_cols && blas::active()) {
      ctx.out.data[0] = nid_glm_blas_value(ctx);
      return;
    }
  }
#endif
  ctx.out.data[0] = nid_glm_eval(ctx);
}

void nid_glm_bwd(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active;
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  // Mirror of the forward's scratch layout: y's partials are present
  // exactly when y is active.
  if (mode.is_active(0)) {
    if (ctx.in_adj[0].data)
      for (int64_t i = 0; i < ctx.in[0].len; ++i)
        ctx.in_adj[0].data[i] += w * s[i];
    s += ctx.in[0].len;
  }
  if (mode.is_active(1)) {
    if (ctx.in_adj[1].data)
      for (int64_t i = 0; i < ctx.in[1].len; ++i)
        ctx.in_adj[1].data[i] += w * s[i];
    s += ctx.in[1].len;
  }
  for (int k = 2; k <= 4; ++k) {
    const bool active = (mask & (0x4u << (k - 2))) && ctx.in_adj[k].data;
    for (int64_t i = 0; i < ctx.in[k].len; ++i, ++s)
      if (active) ctx.in_adj[k].data[i] += w * *s;
  }
}

}  // namespace

void register_matrix_normal_glm_kernels() {
  Kernel normal_glm{nid_glm_fwd, nid_glm_bwd, nid_glm_scratch, nullptr,
                    backward_reads_none};
  normal_glm.derivative_mechanism = "recorded_partials";
  register_kernel(OP_NORMAL_ID_GLM_LPDF, normal_glm);
}

}  // namespace stanli
