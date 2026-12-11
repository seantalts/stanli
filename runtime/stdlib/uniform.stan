// uniform_lpdf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS); the bound of check 4 prints as
// Stan Math prints it (STANLI_STDLIB_CHECK_BOUND_FORMATS).
functions {
  void uniform_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("uniform_lpdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("uniform_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void uniform_check2(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("uniform_lpdf: Lower bound parameter[", idx, "] is ", alpha, ", but must be finite!");
      reject("uniform_lpdf: Lower bound parameter is ", alpha, ", but must be finite!");
    }
  }
  void uniform_check3(real beta, int idx) {
    if (is_inf(beta) || is_nan(beta)) {
      if (idx > 0)
        reject("uniform_lpdf: Upper bound parameter[", idx, "] is ", beta, ", but must be finite!");
      reject("uniform_lpdf: Upper bound parameter is ", beta, ", but must be finite!");
    }
  }
  void uniform_check4(real beta, real alpha, int idx) {
    if (!(beta > alpha)) {
      if (idx > 0)
        reject("uniform_lpdf: Upper bound parameter[", idx, "] is ", beta,
               ", but must be greater than ", alpha);
      reject("uniform_lpdf: Upper bound parameter is ", beta,
             ", but must be greater than ", alpha);
    }
  }
  real uniform_support(real y, real alpha, real beta) {
    return (y < alpha || y > beta) ? negative_infinity() : 0;
  }
  real uniform_t1(real alpha, real beta) {
    return -log(beta - alpha);
  }
  real uniform_t2(real y) {
    // No term of y; with propto it keeps an autodiff y's call, which Stan
    // Math runs through the support (LOG_ZERO outside it).
    return 0;
  }
}
