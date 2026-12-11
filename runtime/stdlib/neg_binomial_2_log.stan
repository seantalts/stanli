// neg_binomial_2_log_lpmf(y | eta, phi), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void neg_binomial_2_log_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("neg_binomial_2_log_lpmf: Failures variable[", idx, "] is ", y,
               ", but must be >= 0!");
      reject("neg_binomial_2_log_lpmf: Failures variable is ", y, ", but must be >= 0!");
    }
  }
  void neg_binomial_2_log_check2(real eta, int idx) {
    if (is_inf(eta) || is_nan(eta)) {
      if (idx > 0)
        reject("neg_binomial_2_log_lpmf: Log location parameter[", idx, "] is ", eta,
               ", but must be finite!");
      reject("neg_binomial_2_log_lpmf: Log location parameter is ", eta, ", but must be finite!");
    }
  }
  void neg_binomial_2_log_check3(real phi, int idx) {
    if (!(phi > 0.0) || is_inf(phi)) {
      if (idx > 0)
        reject("neg_binomial_2_log_lpmf: Precision parameter[", idx, "] is ", phi,
               ", but must be positive finite!");
      reject("neg_binomial_2_log_lpmf: Precision parameter is ", phi,
             ", but must be positive finite!");
    }
  }
  real neg_binomial_2_log_t1(real y, real phi) {
    real zero = 0.0;
    real one = 1.0;
    real y_safe = y == zero ? one : y;
    real lb = -lbeta(phi, y_safe + one) - log(y_safe + phi);
    return y == zero ? zero : lb;
  }
  real neg_binomial_2_log_t2(real y, real eta) {
    real y_term = y * eta;
    return y == 0.0 ? 0.0 : y_term;
  }
  real neg_binomial_2_log_t3(real y, real eta, real phi) {
    // Let d = eta - log(phi). Both log_sum_exp(eta, log(phi)) and
    // log(phi) - log_sum_exp(eta, log(phi)) share one exp(-|d|) and log1p.
    real log_phi = log(phi);
    real d = eta - log_phi;
    real neg_d = -d;
    real neg_abs_d = d < 0.0 ? d : neg_d;
    real l1pe = log1p(exp(neg_abs_d));
    real log_mp = (d < 0.0 ? log_phi : eta) + l1pe;
    real log_phi_term = (d < 0.0 ? 0.0 : neg_d) - l1pe;
    real y_mp = y * log_mp;
    return phi * log_phi_term - (y == 0.0 ? 0.0 : y_mp);
  }
  real neg_binomial_2_log_t2_3(real y, real eta, real phi) {
    // Combined cancellation-free form of t2 + t3: avoids +y*eta - y*eta
    // cancellation in both value and d/deta when eta >= log(phi).
    real log_phi = log(phi);
    real d = eta - log_phi;
    real neg_d = -d;
    real neg_abs_d = d < 0.0 ? d : neg_d;
    real l1pe = log1p(exp(neg_abs_d));
    real log_mu_term = (d < 0.0 ? d : 0.0) - l1pe;
    real log_phi_term = (d < 0.0 ? 0.0 : neg_d) - l1pe;
    real y_term = y * log_mu_term;
    return (y == 0.0 ? 0.0 : y_term) + phi * log_phi_term;
  }
}
