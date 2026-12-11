// weibull_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void weibull_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("weibull_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("weibull_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void weibull_cdf_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("weibull_cdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("weibull_cdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void weibull_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("weibull_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("weibull_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real weibull_cdf_t1(real y, real alpha, real sigma) {
    real y_zero = y == 0.0 ? 1.0 : 0.0;
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real y_special = y_zero != 0.0 ? 1.0 : y_inf;
    real ys = y_special != 0.0 ? 1.0 : y;
    real log_r = log(ys) - log(sigma);
    real log_u = alpha * log_r;
    real abs_lr_ok = abs(log_r) < 708.0 ? 1.0 : 0.0;
    real lu_lt = log_u < 6.7 ? 1.0 : 0.0;
    real use_pow = abs_lr_ok != 0.0 ? lu_lt : 0.0;
    real ys_p = use_pow != 0.0 ? ys : 1.0;
    real sig_p = use_pow != 0.0 ? sigma : 1.0;
    real r_pow = ys_p / sig_p;
    real u_pow = pow(r_pow, alpha);
    real log_u_c = log_u < 6.7 ? log_u : 6.7;
    real u_exp = exp(log_u_c);
    real u = use_pow != 0.0 ? u_pow : u_exp;
    real p = -expm1(-u);
    real inf_or_p = y_inf != 0.0 ? 1.0 : p;
    return y_zero != 0.0 ? 0.0 : inf_or_p;
  }
}
