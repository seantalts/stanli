// inv_gamma_lpdf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void inv_gamma_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("inv_gamma_lpdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("inv_gamma_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void inv_gamma_check2(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("inv_gamma_lpdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("inv_gamma_lpdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void inv_gamma_check3(real beta, int idx) {
    if (!(beta > 0) || is_inf(beta)) {
      if (idx > 0)
        reject("inv_gamma_lpdf: Scale parameter[", idx, "] is ", beta, ", but must be positive finite!");
      reject("inv_gamma_lpdf: Scale parameter is ", beta, ", but must be positive finite!");
    }
  }
  real inv_gamma_support(real y) {
    return y <= 0 ? negative_infinity() : 0;
  }
  real inv_gamma_t1(real alpha) {
    return -lgamma(alpha);
  }
  real inv_gamma_t2(real alpha, real beta) {
    return alpha * log(beta);
  }
  real inv_gamma_t3(real y, real alpha) {
    return -(alpha + 1) * log(y);
  }
  real inv_gamma_t4(real y, real beta) {
    // beta * (1 / y), as Stan Math: the partial of beta is the same 1 / y,
    // so an element divides once.
    return -beta * inv(y);
  }
}
