// double_exponential_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void double_exponential_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("double_exponential_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("double_exponential_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void double_exponential_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("double_exponential_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("double_exponential_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void double_exponential_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("double_exponential_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("double_exponential_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real double_exponential_cdf_t1(real y, real mu, real sigma) {
    real z = (y - mu) / sigma;
    real zl = z < 0.0 ? z : 0.0;
    real zr = z < 0.0 ? 0.0 : z;
    real fl = 0.5 * exp(zl);
    real fr = 1.0 - 0.5 * exp(-zr);
    return z < 0.0 ? fl : fr;
  }
}
