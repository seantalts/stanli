// gamma_lpdf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused kernel.
functions {
  void gamma_check1(real y, int idx) {
    if (!(y > 0) || is_inf(y)) {
      if (idx > 0)
        reject("gamma_lpdf: Random variable[", idx, "] is ", y,
               ", but must be positive finite!");
      reject("gamma_lpdf: Random variable is ", y, ", but must be positive finite!");
    }
  }
  void gamma_check2(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("gamma_lpdf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("gamma_lpdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void gamma_check3(real beta, int idx) {
    if (!(beta > 0) || is_inf(beta)) {
      if (idx > 0)
        reject("gamma_lpdf: Inverse scale parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("gamma_lpdf: Inverse scale parameter is ", beta, ", but must be positive finite!");
    }
  }
  // Stan Math's return of LOG_ZERO for y < 0 cannot be reached: check1
  // rejects every y that is not positive and finite.
  real gamma_t1(real alpha) {
    return -lgamma(alpha);
  }
  real gamma_t2(real alpha, real beta) {
    return alpha * log(beta);
  }
  real gamma_t3(real y, real alpha) {
    return (alpha - 1) * log(y);
  }
  real gamma_t4(real y, real beta) {
    return -beta * y;
  }
}
