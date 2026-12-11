// logistic_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void logistic_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("logistic_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("logistic_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void logistic_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("logistic_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("logistic_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void logistic_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("logistic_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("logistic_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real logistic_lccdf_support(real y, real mu, real sigma) {
    if (y == positive_infinity()) return negative_infinity();
    return 0.0;
  }
  real logistic_lccdf_t1(real y, real mu, real sigma) {
    real y_safe = is_inf(y) ? 0.0 : y;
    real z = (y_safe - mu) / sigma;
    real neg_z = -z;
    real neg_abs = z < 0.0 ? z : neg_z;
    real val = (z < 0.0 ? 0.0 : neg_z) - log1p(exp(neg_abs));
    return is_inf(y) ? 0.0 : val;
  }
}
