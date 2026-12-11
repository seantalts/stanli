// skew_double_exponential_lpdf(y | mu, sigma, tau), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void skew_double_exponential_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("skew_double_exponential_lpdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("skew_double_exponential_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void skew_double_exponential_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("skew_double_exponential_lpdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("skew_double_exponential_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void skew_double_exponential_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("skew_double_exponential_lpdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("skew_double_exponential_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  void skew_double_exponential_check4(real tau, int idx) {
    if (!(0 <= tau && tau <= 1)) {
      if (idx > 0)
        reject("skew_double_exponential_lpdf: Skewness parameter[", idx, "] is ", tau, ", but must be in the interval [0, 1]");
      reject("skew_double_exponential_lpdf: Skewness parameter is ", tau, ", but must be in the interval [0, 1]");
    }
  }
  real skew_double_exponential_t1() {
    return 0.693147180559945309417232121458176568;  // log(2)
  }
  real skew_double_exponential_t2(real sigma) {
    return -log(sigma);
  }
  real skew_double_exponential_t3(real tau) {
    return log(tau) + log1m(tau);
  }
  real skew_double_exponential_t4(real y, real mu, real sigma, real tau) {
    // Stan Math's (step(-sign(d)) + sign(d) tau) |d|, d = y - mu, without a
    // branch: with s = 1 where d >= 0 (step(d); the checks exclude NaN), the
    // factor is tau above mu and 1 - tau below it, each with Stan Math's one
    // rounding, and at d = 0 the partials of y, mu and tau are 0, as there.
    real d = y - mu;
    real s = d >= 0;
    return -2 * ((1 - s) + (2 * s - 1) * tau) * abs(d) * inv(sigma);
  }
}
