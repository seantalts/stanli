// beta_binomial_lpmf(n | N, alpha, beta), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void beta_binomial_check1(int N, int idx) {
    if (N < 0) {
      if (idx > 0)
        reject("beta_binomial_lpmf: Population size parameter[", idx, "] is ", N,
               ", but must be >= 0!");
      reject("beta_binomial_lpmf: Population size parameter is ", N, ", but must be >= 0!");
    }
  }
  void beta_binomial_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("beta_binomial_lpmf: First prior sample size parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("beta_binomial_lpmf: First prior sample size parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  void beta_binomial_check3(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("beta_binomial_lpmf: Second prior sample size parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("beta_binomial_lpmf: Second prior sample size parameter is ", beta,
             ", but must be positive finite!");
    }
  }
  real beta_binomial_support(real n, real N) {
    if (n < 0.0 || n > N)
      return negative_infinity();
    return 0.0;
  }
  real beta_binomial_t1(real n, real N) {
    return lchoose(N, n);
  }
  real beta_binomial_t2(real n, real N, real alpha, real beta) {
    // Keep the lbeta subtraction inside each element to avoid N-fold
    // cancellation when alpha, beta are large; gen_stdlib still hoists
    // lbeta(alpha, beta) into pre[] when alpha, beta are scalar.
    return lbeta(n + alpha, N - n + beta) - lbeta(alpha, beta);
  }
}
