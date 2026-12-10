// exp_mod_normal_lpdf(y | mu, sigma, lambda), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  // log(erfc(x)), the runtime's primitive (no body here): its value and
  // derivative stay finite where erfc(x) is subnormal.
  real log_erfc(real x);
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
    real lambda_sigma_sq = lambda * square(sigma);
    real mu_minus_y = mu - y;
    // (mu - y + lambda sigma^2) / (sigma sqrt(2))
    real inner = (mu_minus_y + lambda_sigma_sq)
                 * 0.707106781186547524400844362104849039 / sigma;
    return lambda * (mu_minus_y + 0.5 * lambda_sigma_sq) + log_erfc(inner);
  }
}
