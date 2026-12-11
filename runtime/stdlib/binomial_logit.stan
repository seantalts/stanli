// binomial_logit_lpmf(n | N, alpha), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void binomial_logit_check1(int n, int N, int idx) {
    if (n < 0 || n > N) {
      if (idx > 0)
        reject("binomial_logit_lpmf: Successes variable[", idx, "] is ", n,
               ", but must be in the interval [0, ", N, "]");
      reject("binomial_logit_lpmf: Successes variable is ", n,
             ", but must be in the interval [0, ", N, "]");
    }
  }
  void binomial_logit_check2(int N, int idx) {
    if (N < 0) {
      if (idx > 0)
        reject("binomial_logit_lpmf: Population size parameter[", idx, "] is ", N,
               ", but must be >= 0!");
      reject("binomial_logit_lpmf: Population size parameter is ", N, ", but must be >= 0!");
    }
  }
  void binomial_logit_check3(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("binomial_logit_lpmf: Probability parameter[", idx, "] is ", alpha,
               ", but must be finite!");
      reject("binomial_logit_lpmf: Probability parameter is ", alpha, ", but must be finite!");
    }
  }
  real binomial_logit_t1(real n, real N) {
    return lchoose(N, n);
  }
  real binomial_logit_t2(real n, real N, real alpha) {
    real neg_alpha = -alpha;
    real neg_abs = alpha < 0.0 ? alpha : neg_alpha;
    real l1pe = log1p(exp(neg_abs));
    real log_p = (alpha < 0.0 ? alpha : 0.0) - l1pe;
    real log_1mp = (alpha < 0.0 ? 0.0 : neg_alpha) - l1pe;
    return n * log_p + (N - n) * log_1mp;
  }
}
