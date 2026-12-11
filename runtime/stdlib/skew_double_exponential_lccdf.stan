// skew_double_exponential_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void skew_double_exponential_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("skew_double_exponential_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("skew_double_exponential_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void skew_double_exponential_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("skew_double_exponential_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("skew_double_exponential_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void skew_double_exponential_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("skew_double_exponential_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("skew_double_exponential_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  void skew_double_exponential_lccdf_check4(real tau, int idx) {
    if (!(tau >= 0.0 && tau <= 1.0)) {
      if (idx > 0)
        reject("skew_double_exponential_lccdf: Skewness parameter[", idx, "] is ", tau, ", but must be in the interval [0, 1]");
      reject("skew_double_exponential_lccdf: Skewness parameter is ", tau, ", but must be in the interval [0, 1]");
    }
  }
  real skew_double_exponential_lccdf_support(real y, real mu, real sigma, real tau) {
    if (y == positive_infinity()) return negative_infinity();
    return 0.0;
  }
  real skew_double_exponential_lccdf_t1(real y, real mu, real sigma, real tau) {
    real d = (y - mu) / sigma;
    real dl = d < 0.0 ? d : 0.0;
    real dr = d < 0.0 ? 0.0 : d;
    real fl = log1p(-tau * exp(2.0 * (1.0 - tau) * dl));
    real fr = log1m(tau) - 2.0 * tau * dr;
    return d < 0.0 ? fl : fr;
  }
}
