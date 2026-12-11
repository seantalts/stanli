// logistic_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void logistic_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("logistic_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("logistic_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void logistic_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("logistic_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("logistic_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void logistic_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("logistic_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("logistic_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real logistic_cdf_t1(real y, real mu, real sigma) {
    real y_safe = is_inf(y) ? 0.0 : y;
    real z = (y_safe - mu) / sigma;
    real f = inv_logit(z);
    real inf_val = y > 0.0 ? 1.0 : 0.0;
    return is_inf(y) ? inf_val : f;
  }
}
