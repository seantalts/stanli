// logistic_lpdf(y | mu, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void logistic_check1(real y, int idx) {
    if (is_inf(y) || is_nan(y)) {
      if (idx > 0)
        reject("logistic_lpdf: Random variable[", idx, "] is ", y, ", but must be finite!");
      reject("logistic_lpdf: Random variable is ", y, ", but must be finite!");
    }
  }
  void logistic_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("logistic_lpdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("logistic_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void logistic_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("logistic_lpdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("logistic_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real logistic_t1(real sigma) {
    return -log(sigma);
  }
  real logistic_t2(real y, real mu, real sigma) {
    // Stan Math's -z - 2 log1p_exp(-z), z = (y - mu) / sigma, is even in z:
    // at |z| it is log1p_exp's own branch for a negative argument, and it
    // is -inf rather than inf - inf where z overflows to -inf.
    real z = abs(y - mu) * inv(sigma);
    return -z - 2 * log1p(exp(-z));
  }
}
