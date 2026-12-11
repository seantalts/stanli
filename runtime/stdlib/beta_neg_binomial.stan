// beta_neg_binomial_lpmf(y | r, alpha, beta), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void beta_neg_binomial_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("beta_neg_binomial_lpmf: Failures variable[", idx, "] is ", y,
               ", but must be >= 0!");
      reject("beta_neg_binomial_lpmf: Failures variable is ", y, ", but must be >= 0!");
    }
  }
  void beta_neg_binomial_check2(real r, int idx) {
    if (!(r > 0.0) || is_inf(r)) {
      if (idx > 0)
        reject("beta_neg_binomial_lpmf: Number of successes parameter[", idx, "] is ", r,
               ", but must be positive finite!");
      reject("beta_neg_binomial_lpmf: Number of successes parameter is ", r,
             ", but must be positive finite!");
    }
  }
  void beta_neg_binomial_check3(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("beta_neg_binomial_lpmf: Prior success parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("beta_neg_binomial_lpmf: Prior success parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  void beta_neg_binomial_check4(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("beta_neg_binomial_lpmf: Prior failure parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("beta_neg_binomial_lpmf: Prior failure parameter is ", beta,
             ", but must be positive finite!");
    }
  }
  real beta_neg_binomial_t1(real y) {
    return -lgamma(y + 1.0);
  }
  real beta_neg_binomial_t2(real y, real r, real alpha, real beta) {
    return lbeta(y + r, alpha + beta) + lgamma(y + beta) - lbeta(r, alpha) - lgamma(beta);
  }
}
