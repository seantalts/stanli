// exp_mod_normal_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void exp_mod_normal_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("exp_mod_normal_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("exp_mod_normal_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void exp_mod_normal_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("exp_mod_normal_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("exp_mod_normal_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void exp_mod_normal_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("exp_mod_normal_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("exp_mod_normal_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  void exp_mod_normal_cdf_check4(real lambda, int idx) {
    if (!(lambda > 0.0) || is_inf(lambda)) {
      if (idx > 0)
        reject("exp_mod_normal_cdf: Inv_scale parameter[", idx, "] is ", lambda, ", but must be positive finite!");
      reject("exp_mod_normal_cdf: Inv_scale parameter is ", lambda, ", but must be positive finite!");
    }
  }
  real exp_mod_normal_cdf_t1(real y, real mu, real sigma, real lambda) {
    real is_neg_inf = y == negative_infinity() ? 1.0 : 0.0;
    real is_pos_inf = y == positive_infinity() ? 1.0 : 0.0;
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real ys = y_inf != 0.0 ? mu : y;
    real inv_sqrt2 = 0.707106781186547524400844362104849039;
    real inv_sigma = inv(sigma);
    real diff = ys - mu;
    real v = lambda * sigma;
    real scaled_diff = diff * inv_sqrt2 * inv_sigma;
    real scaled_diff_diff = scaled_diff - v * inv_sqrt2;
    real erf_calc = 0.5 * (1.0 + erf(scaled_diff_diff));
    real exp_term = exp(0.5 * square(v) - lambda * diff);
    real cdf_n = 0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc;
    real p = is_pos_inf != 0.0 ? 1.0 : cdf_n;
    return is_neg_inf != 0.0 ? 0.0 : p;
  }
}
