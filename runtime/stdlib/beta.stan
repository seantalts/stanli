// beta_lpdf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused kernel.
functions {
  void beta_check1(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("beta_lpdf: First shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("beta_lpdf: First shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void beta_check2(real beta, int idx) {
    if (!(beta > 0) || is_inf(beta)) {
      if (idx > 0)
        reject("beta_lpdf: Second shape parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("beta_lpdf: Second shape parameter is ", beta, ", but must be positive finite!");
    }
  }
  void beta_check3(real y, int idx) {
    if (!(y >= 0 && y <= 1)) {
      if (idx > 0)
        reject("beta_lpdf: Random variable[", idx, "] is ", y,
               ", but must be in the interval [0, 1]");
      reject("beta_lpdf: Random variable is ", y, ", but must be in the interval [0, 1]");
    }
  }
  // At y = 0 (or 1) the term of alpha (or beta) is (alpha - 1) * -inf, as
  // in Stan Math: +inf below 1, -inf above 1 and NaN at 1.
  real beta_t1(real alpha) {
    return -lgamma(alpha);
  }
  real beta_t2(real beta) {
    return -lgamma(beta);
  }
  real beta_t3(real y, real alpha) {
    return (alpha - 1) * log(y);
  }
  real beta_t4(real y, real beta) {
    return (beta - 1) * log1m(y);
  }
  real beta_t5(real alpha, real beta) {
    return lgamma(alpha + beta);
  }
}
