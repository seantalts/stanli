// loglogistic_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void loglogistic_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("loglogistic_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("loglogistic_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void loglogistic_cdf_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("loglogistic_cdf: Scale parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("loglogistic_cdf: Scale parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void loglogistic_cdf_check3(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("loglogistic_cdf: Shape parameter[", idx, "] is ", beta, ", but must be positive finite!");
      reject("loglogistic_cdf: Shape parameter is ", beta, ", but must be positive finite!");
    }
  }
  real loglogistic_cdf_t1(real y, real alpha, real beta) {
    real ys = y == 0.0 ? 1.0 : y;
    real p = inv(1.0 + pow(alpha / ys, beta));
    return y == 0.0 ? 0.0 : p;
  }
}
