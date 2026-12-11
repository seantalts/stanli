// lognormal_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void lognormal_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("lognormal_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("lognormal_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void lognormal_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("lognormal_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("lognormal_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void lognormal_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("lognormal_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("lognormal_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real lognormal_cdf_t1(real y, real mu, real sigma) {
    real ys = y == 0.0 ? 1.0 : y;
    real z = (log(ys) - mu) / sigma;
    real p = 0.5 * erfc(-z * 0.707106781186547524400844362104849039);
    return y == 0.0 ? 0.0 : p;
  }
}
