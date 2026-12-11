// neg_binomial_2_lpmf(y | mu, phi), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void neg_binomial_2_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("neg_binomial_2_lpmf: Failures variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("neg_binomial_2_lpmf: Failures variable is ", y, ", but must be >= 0!");
    }
  }
  void neg_binomial_2_check2(real mu, int idx) {
    if (!(mu > 0.0) || is_inf(mu)) {
      if (idx > 0)
        reject("neg_binomial_2_lpmf: Location parameter[", idx, "] is ", mu,
               ", but must be positive finite!");
      reject("neg_binomial_2_lpmf: Location parameter is ", mu, ", but must be positive finite!");
    }
  }
  void neg_binomial_2_check3(real phi, int idx) {
    if (!(phi > 0.0) || is_inf(phi)) {
      if (idx > 0)
        reject("neg_binomial_2_lpmf: Precision parameter[", idx, "] is ", phi,
               ", but must be positive finite!");
      reject("neg_binomial_2_lpmf: Precision parameter is ", phi,
             ", but must be positive finite!");
    }
  }
  real neg_binomial_2_t1(real y, real phi) {
    // At y == 0 the binomial coefficient log(y + phi - 1 choose y) is 0.
    // Elsewhere -lbeta(phi, y + 1) - log(y + phi) avoids rounding phi to ULP(y).
    // Guard phi with 1.0 when y == 0 so dead-arm digamma(phi) never sees
    // subnormal phi (where 0.0 * -Inf would produce NaN in reverse mode).
    real zero = 0.0;
    real one = 1.0;
    real y_safe = y == zero ? one : y;
    real phi_safe = y == zero ? one : phi;
    real lb = -lbeta(phi_safe, y_safe + one) - log(y_safe + phi_safe);
    return y == zero ? zero : lb;
  }
  real neg_binomial_2_t2(real y, real mu) {
    real prod = y * log(mu);
    return y == 0.0 ? 0.0 : prod;
  }
  real neg_binomial_2_t3(real y, real mu, real phi) {
    // Range-safe form of phi * log(phi / (mu + phi)) - y * log(mu + phi):
    // uses r = lo / hi in [0, 1] so mu / phi never overflows,
    // log(lo) - log(hi) - log1p(r) when mu > phi, and a 5-term Taylor series
    // for mu / phi < 1e-3 so d/dphi at y == 0 does not cancel.
    real mu_gt = mu > phi ? 1.0 : 0.0;
    real hi = mu_gt != 0.0 ? mu : phi;
    real lo = mu_gt != 0.0 ? phi : mu;
    real r = lo / hi;
    real neg_l1pr = -log1p(r);
    real log_lo_minus_hi = log(lo) - log(hi) + neg_l1pr;
    real r_lt = r < 1e-3 ? 1.0 : 0.0;
    real small = mu_gt != 0.0 ? 0.0 : r_lt;
    real r_s = small != 0.0 ? r : 0.0;
    real taylor = -mu * (1.0 - r_s * (0.5 - r_s * ((1.0 / 3.0) - r_s * (0.25 - r_s * 0.2))));
    real phi_exact = phi * (mu_gt != 0.0 ? log_lo_minus_hi : neg_l1pr);
    real phi_term = small != 0.0 ? taylor : phi_exact;
    real y_term = y * (log(hi) + log1p(r));
    return phi_term - (y == 0.0 ? 0.0 : y_term);
  }
  real neg_binomial_2_t2_3(real y, real mu, real phi) {
    // Combined cancellation-free, overflow-free, underflow-free form of t2 + t3
    // when mu is kept: uses log(lo) - log(hi) - log1p(lo / hi) instead of
    // log(lo / hi) so r = lo / hi underflow never produces -Inf or 1/r overflow
    // in the reverse pass, and a 5-term Taylor series for mu / phi < 1e-3 so
    // d/dphi at y == 0 does not cancel.
    real mu_gt = mu > phi ? 1.0 : 0.0;
    real hi = mu_gt != 0.0 ? mu : phi;
    real lo = mu_gt != 0.0 ? phi : mu;
    real r = lo / hi;
    real neg_l1pr = -log1p(r);
    real log_lo_minus_hi = log(lo) - log(hi) + neg_l1pr;
    real r_lt = r < 1e-3 ? 1.0 : 0.0;
    real small = mu_gt != 0.0 ? 0.0 : r_lt;
    real r_s = small != 0.0 ? r : 0.0;
    real taylor = -mu * (1.0 - r_s * (0.5 - r_s * ((1.0 / 3.0) - r_s * (0.25 - r_s * 0.2))));
    real phi_exact = phi * (mu_gt != 0.0 ? log_lo_minus_hi : neg_l1pr);
    real phi_term = small != 0.0 ? taylor : phi_exact;
    real log_mu_term = mu_gt != 0.0 ? neg_l1pr : log_lo_minus_hi;
    real y_term = y * log_mu_term;
    return (y == 0.0 ? 0.0 : y_term) + phi_term;
  }
}
