// weibull_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void weibull_lccdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("weibull_lccdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("weibull_lccdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void weibull_lccdf_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("weibull_lccdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("weibull_lccdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void weibull_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("weibull_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("weibull_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real weibull_lccdf_support(real y, real alpha, real sigma) {
    if (is_inf(y)) return negative_infinity();
    return 0.0;
  }
  real weibull_lccdf_t1(real y, real alpha, real sigma) {
    real ys = y == 0.0 ? 1.0 : y;
    real neg_u = -exp(alpha * (log(ys) - log(sigma)));
    return y == 0.0 ? 0.0 : neg_u;
  }
}
