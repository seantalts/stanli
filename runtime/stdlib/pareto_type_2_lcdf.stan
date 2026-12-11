// pareto_type_2_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  // Straight-line log(1 - exp(-u)) given log_u = log(u) and u > 0.
  // Uses a small-u series around log_u so reverse mode never forms 1/(-expm1(-u)).
  real log1m_exp_pos(real log_u, real u) {
    real cut_small = -10.0;
    real cut_mid = -0.3665129205816643;
    real is_small = log_u < cut_small ? 1.0 : 0.0;
    real lt_mid = log_u < cut_mid ? 1.0 : 0.0;
    real ge_mid = log_u >= cut_mid ? 1.0 : 0.0;
    real lt_hi = log_u < 6.7 ? 1.0 : 0.0;
    real ge_hi = log_u >= 6.7 ? 1.0 : 0.0;
    real u_ok = u == u ? 1.0 : 0.0;
    real is_mid = is_small != 0.0 ? 0.0 : lt_mid;
    real is_big = ge_mid != 0.0 ? lt_hi : 0.0;
    real is_hi = ge_hi != 0.0 ? u_ok : 0.0;
    real u_s = is_small != 0.0 ? u : 0.0;
    real u_m = is_mid != 0.0 ? u : 0.5;
    real u_b = is_big != 0.0 ? u : 812.4;
    real a = log_u + log1p(-u_s * (0.5 - u_s * ((1.0 / 6.0) - u_s * ((1.0 / 24.0) - u_s * (1.0 / 120.0)))));
    real b = log(-expm1(-u_m));
    real c = log1p(-exp(-u_b));
    real valid_bh = is_big != 0.0 ? 1.0 : is_hi;
    real valid_mbh = is_mid != 0.0 ? 1.0 : valid_bh;
    real is_valid = is_small != 0.0 ? 1.0 : valid_mbh;
    real sum_nan = log_u + u;
    real s_nan = is_valid != 0.0 ? 0.0 : sum_nan;
    real nan_val = s_nan * s_nan;
    real hi_or_nan = is_hi != 0.0 ? 0.0 : nan_val;
    real big_or_hi = is_big != 0.0 ? c : hi_or_nan;
    real mid_or_big = is_mid != 0.0 ? b : big_or_hi;
    return is_small != 0.0 ? a : mid_or_big;
  }
  void pareto_type_2_lcdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("pareto_type_2_lcdf: Random variable[", idx, "] is ", y,
               ", but must be nonnegative!");
      reject("pareto_type_2_lcdf: Random variable is ", y, ", but must be nonnegative!");
    }
  }
  void pareto_type_2_lcdf_check2(real lambda, int idx) {
    if (!(lambda > 0.0) || is_inf(lambda)) {
      if (idx > 0)
        reject("pareto_type_2_lcdf: Scale parameter[", idx, "] is ", lambda, ", but must be positive finite!");
      reject("pareto_type_2_lcdf: Scale parameter is ", lambda, ", but must be positive finite!");
    }
  }
  void pareto_type_2_lcdf_check3(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("pareto_type_2_lcdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("pareto_type_2_lcdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void pareto_type_2_lcdf_check4(real y, real mu, int idx) {
    if (!(y >= mu)) {
      if (idx > 0)
        reject("pareto_type_2_lcdf: Random variable[", idx, "] is ", y,
               ", but must be greater than or equal to ", mu);
      reject("pareto_type_2_lcdf: Random variable is ", y,
             ", but must be greater than or equal to ", mu);
    }
  }
  real pareto_type_2_lcdf_support(real y, real mu, real lambda, real alpha) {
    if (y == mu) return negative_infinity();
    return 0.0;
  }
  real pareto_type_2_lcdf_t1(real y, real mu, real lambda, real alpha) {
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real y_fb = mu + lambda;
    real ys = y_inf != 0.0 ? y_fb : y;
    real diff = ys - mu;
    real hi = diff > lambda ? diff : lambda;
    real log_ratio = log(hi) - log(lambda);
    real use_log = log_ratio > 345.0 ? 1.0 : 0.0;
    real diff_s = use_log != 0.0 ? 0.0 : diff;
    real lam_s = use_log != 0.0 ? 1.0 : lambda;
    real d_norm = log1p(diff_s / lam_s);
    real lam_big = use_log != 0.0 ? lambda : 0.0;
    real d_big = log_ratio + log1p(lam_big / hi);
    real d = use_log != 0.0 ? d_big : d_norm;
    real val = log1m_exp_pos(log(alpha) + log(d), alpha * d);
    return y_inf != 0.0 ? 0.0 : val;
  }
}
