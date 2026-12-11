// loglogistic_lpdf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void loglogistic_check1(real y, int idx) {
    if (!(y > 0) || is_inf(y)) {
      if (idx > 0)
        reject("loglogistic_lpdf: Random variable[", idx, "] is ", y,
               ", but must be positive finite!");
      reject("loglogistic_lpdf: Random variable is ", y,
             ", but must be positive finite!");
    }
  }
  void loglogistic_check2(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("loglogistic_lpdf: Scale parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("loglogistic_lpdf: Scale parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  void loglogistic_check3(real beta, int idx) {
    if (!(beta > 0) || is_inf(beta)) {
      if (idx > 0)
        reject("loglogistic_lpdf: Shape parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("loglogistic_lpdf: Shape parameter is ", beta,
             ", but must be positive finite!");
    }
  }
  real loglogistic_t1(real alpha, real beta) {
    return log(beta) - beta * log(alpha);
  }
  real loglogistic_t2(real y, real alpha, real beta) {
    // (y / alpha)^beta with the same FMA remainder correction as weibull_lpdf,
    // plus log1p for accuracy when (y / alpha)^beta is small.
    real z = y / alpha;
    real c = beta * fma(-z, alpha, y) * inv(y);
    real p = pow(z, beta) * (1.0 + fmin(fmax(c, -0.5), 0.5));
    return (beta - 1.0) * log(y) - 2.0 * log1p(p);
  }
}
