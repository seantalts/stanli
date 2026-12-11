// gumbel_lccdf, for tools/stdlib_emit/gen_stdlib.py.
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
  void gumbel_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("gumbel_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("gumbel_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void gumbel_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("gumbel_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("gumbel_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void gumbel_lccdf_check3(real beta, int idx) {
    if (!(beta > 0.0)) {
      if (idx > 0)
        reject("gumbel_lccdf: Scale parameter[", idx, "] is ", beta, ", but must be positive!");
      reject("gumbel_lccdf: Scale parameter is ", beta, ", but must be positive!");
    }
  }
  real gumbel_lccdf_support(real y, real mu, real beta) {
    if (y == positive_infinity()) return negative_infinity();
    return 0.0;
  }
  real gumbel_lccdf_t1(real y, real mu, real beta) {
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real ys = y_inf != 0.0 ? mu : y;
    real log_u = -(ys - mu) / beta;
    real log_u_c = log_u < 6.7 ? log_u : 6.7;
    real val = log1m_exp_pos(log_u, exp(log_u_c));
    return y_inf != 0.0 ? 0.0 : val;
  }
}
