// exp_mod_normal_lpdf(y | mu, sigma, lambda), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  // Straight-line log(erfc(x)): 8-term asymptotic series for x >= 15 (stays
  // finite and differentiable where erfc(x) underflows) and log(erfc(x)) below.
  // Clamping preserves NaN (x >= 15 is false for NaN) and avoids 0 * NaN in AD.
  real log_erfc(real x) {
    real xa = x >= 15.0 ? x : 15.0;
    real inv_xa = inv(xa);
    real t = 0.5 * square(inv_xa);
    real s = 1.0 + t * (-1.0 + t * (3.0 + t * (-15.0 + t * (105.0
             + t * (-945.0 + t * (10395.0 - 135135.0 * t))))));
    real xm = x >= 15.0 ? 15.0 : x;
    real e_val = erfc(xm);
    real s_val = s * inv_xa;
    real arg = x >= 15.0 ? s_val : e_val;
    real log_arg = log(arg);
    real asymp = log_arg - square(xa) - 0.5723649429247000870717136756012478;
    return x >= 15.0 ? asymp : log_arg;
  }
  void exp_mod_normal_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("exp_mod_normal_lpdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("exp_mod_normal_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void exp_mod_normal_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("exp_mod_normal_lpdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("exp_mod_normal_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void exp_mod_normal_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("exp_mod_normal_lpdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("exp_mod_normal_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  void exp_mod_normal_check4(real lambda, int idx) {
    if (!(lambda > 0) || is_inf(lambda)) {
      if (idx > 0)
        reject("exp_mod_normal_lpdf: Inv_scale parameter[", idx, "] is ", lambda, ", but must be positive finite!");
      reject("exp_mod_normal_lpdf: Inv_scale parameter is ", lambda, ", but must be positive finite!");
    }
  }
  real exp_mod_normal_t1() {
    return -0.693147180559945309417232121458176568;  // -log(2)
  }
  real exp_mod_normal_t2(real lambda) {
    return log(lambda);
  }
  real exp_mod_normal_t3(real y, real mu, real sigma, real lambda) {
    real mu_minus_y = mu - y;
    // (mu - y + lambda sigma^2) / (sigma sqrt(2))
    real inner = (mu_minus_y * inv(sigma) + lambda * sigma)
                 * 0.707106781186547524400844362104849039;
    return lambda * (mu_minus_y + 0.5 * lambda * square(sigma)) + log_erfc(inner);
  }
}
