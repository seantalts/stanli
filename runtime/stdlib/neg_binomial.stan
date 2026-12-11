// neg_binomial_lpmf(y | alpha, beta), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void neg_binomial_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("neg_binomial_lpmf: Failures variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("neg_binomial_lpmf: Failures variable is ", y, ", but must be >= 0!");
    }
  }
  void neg_binomial_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("neg_binomial_lpmf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("neg_binomial_lpmf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void neg_binomial_check3(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("neg_binomial_lpmf: Inverse scale parameter[", idx, "] is ", beta,
               ", but must be positive finite!");
      reject("neg_binomial_lpmf: Inverse scale parameter is ", beta,
             ", but must be positive finite!");
    }
  }
  real neg_binomial_t1(real y, real alpha) {
    real zero = 0.0;
    real one = 1.0;
    real y_safe = y == zero ? one : y;
    real lb = -lbeta(alpha, y_safe + one) - log(y_safe + alpha);
    return y == zero ? zero : lb;
  }
  real neg_binomial_t2(real y, real alpha, real beta) {
    real inv_beta = inv(beta);
    real r = beta > 1.0 ? inv_beta : beta;
    real neg_l1pr = -log1p(r);
    real log_r_minus = log(r) + neg_l1pr;
    real log_p = beta > 1.0 ? neg_l1pr : log_r_minus;
    real log_1mp = beta > 1.0 ? log_r_minus : neg_l1pr;
    real y_term = y * log_1mp;
    return alpha * log_p + (y == 0.0 ? 0.0 : y_term);
  }
}
