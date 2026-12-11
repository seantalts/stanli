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
    real dbl_max = 1.7976931348623157e308;
    real x = (z + ls) * 0.707106781186547524400844362104849039;
    // When ls = lambda * sigma overflows DBL_MAX, both lambda > 1 and sigma > 1
    // and x = lambda * (z / lambda + sigma) / sqrt(2) >= 15 for every finite
    // input, so log(s / x) = log(s) + 0.5 * log(2) - log(z / lambda + sigma)
    // - log(lambda) avoids the overflow and lets cse_regroup cancel log(lambda)
    // with t2.
    real ls_asymp = x >= 15.0 ? ls : 0.0;
    real xa_raw = x >= 15.0 ? x : 15.0;
    real xa = ls_asymp > dbl_max ? 15.0 : xa_raw;
    real z_ovf = ls_asymp > dbl_max ? z : 0.0;
    real lambda_ovf = ls_asymp > dbl_max ? lambda : 1.0;
    real sigma_ovf = ls_asymp > dbl_max ? sigma : 1.0;
    real u_scaled = z_ovf / lambda_ovf + sigma_ovf;
    real inv_xa_ovf = (1.414213562373095048801688724209698079 / lambda_ovf) / u_scaled;
    real inv_xa_norm = inv(xa);
    real inv_xa = ls_asymp > dbl_max ? inv_xa_ovf : inv_xa_norm;
    real t = 0.5 * square(inv_xa);
    real s = 1.0 + t * (-1.0 + t * (3.0 + t * (-15.0 + t * (105.0
             + t * (-945.0 + t * (10395.0 - 135135.0 * t))))));
    real xm = x >= 15.0 ? 15.0 : x;
    real e_val = erfc(xm);
    real s_norm = s * inv_xa;
    real s_val = ls_asymp > dbl_max ? s : s_norm;
    real arg = x >= 15.0 ? s_val : e_val;
    real log_arg = log(arg);
    real log_ovf_raw = 0.346573590279972654708616060729088284
                       - log(u_scaled) - log(lambda);
    real log_ovf_shift = ls_asymp > dbl_max ? log_ovf_raw : 0.0;
    real z_asymp = x >= 15.0 ? z : 0.0;
    real asymp = log_arg + log_ovf_shift - (0.5 * z_asymp) * z_asymp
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
