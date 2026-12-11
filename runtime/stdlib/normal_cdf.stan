// normal_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void normal_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("normal_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("normal_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void normal_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("normal_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("normal_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void normal_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0)) {
      if (idx > 0)
        reject("normal_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive!");
      reject("normal_cdf: Scale parameter is ", sigma, ", but must be positive!");
    }
  }
  real normal_cdf_t1(real y, real mu, real sigma) {
    real z = (y - mu) / sigma;
    return 0.5 * erfc(-z * 0.707106781186547524400844362104849039);
  }
}
