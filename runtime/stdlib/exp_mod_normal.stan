// exp_mod_normal_lpdf(y | mu, sigma, lambda), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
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
    // lambda (mu - y) + (lambda sigma)^2 / 2 + log(erfc(x)), with
    // z = (mu - y) / sigma, ls = lambda sigma and x = (z + ls) / sqrt(2).
    // For x >= 15, log(erfc(x)) is log(s(x) / x) - x^2 - log(pi) / 2 with
    // s(x) an 8-term asymptotic series (finite and differentiable where
    // erfc(x) underflows), and ls z + ls^2 / 2 - x^2 is exactly -z^2 / 2,
    // so that branch never forms the quadratic terms, which overflow for
    // a large ls (lambda = 1e155) where the density is finite. Each
    // branch's inputs are 0 or clamped where it is not taken, so neither
    // overflows there; NaN takes the erfc branch (x >= 15 is false).
    real mu_minus_y = mu - y;
    real z = mu_minus_y / sigma;
    real ls = lambda * sigma;
    real x = (z + ls) * 0.707106781186547524400844362104849039;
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
    real z_asymp = x >= 15.0 ? z : 0.0;
    real asymp = log_arg - 0.5 * square(z_asymp)
                 - 0.5723649429247000870717136756012478;  // log(pi) / 2
    real mu_minus_y_erfc = x >= 15.0 ? 0.0 : mu_minus_y;
    real ls_erfc = x >= 15.0 ? 0.0 : ls;
    // x < 15 with ls above 1e150 has z < 15 sqrt(2) - ls, so the quadratic
    // is about -ls^2 / 2: ls (z + ls / 2) keeps it from inf - inf.
    real ls_big = ls_erfc > 1e150 ? ls_erfc : 0.0;
    real z_big = ls_erfc > 1e150 ? z : 0.0;
    real ls_small = ls_erfc > 1e150 ? 0.0 : ls_erfc;
    real mu_minus_y_small = ls_erfc > 1e150 ? 0.0 : mu_minus_y_erfc;
    real quad_big = ls_big * (z_big + 0.5 * ls_big);
    real quad_small = lambda * mu_minus_y_small + 0.5 * square(ls_small);
    real quad = ls_erfc > 1e150 ? quad_big : quad_small;
    real erfc_branch = quad + log_arg;
    return x >= 15.0 ? asymp : erfc_branch;
  }
}
