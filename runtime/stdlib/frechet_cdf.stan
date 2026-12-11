// frechet_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void frechet_cdf_check1(real y, int idx) {
    if (!(y > 0.0)) {
      if (idx > 0)
        reject("frechet_cdf: Random variable[", idx, "] is ", y, ", but must be positive!");
      reject("frechet_cdf: Random variable is ", y, ", but must be positive!");
    }
  }
  void frechet_cdf_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("frechet_cdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("frechet_cdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void frechet_cdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("frechet_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("frechet_cdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real frechet_cdf_t1(real y, real alpha, real sigma) {
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real ys = y_inf != 0.0 ? 1.0 : y;
    real log_r = log(sigma) - log(ys);
    real log_u = alpha * log_r;
    real abs_lr_ok = abs(log_r) < 708.0 ? 1.0 : 0.0;
    real lu_lt = log_u < 6.7 ? 1.0 : 0.0;
    real use_pow = abs_lr_ok != 0.0 ? lu_lt : 0.0;
    real sig_p = use_pow != 0.0 ? sigma : 1.0;
    real ys_p = use_pow != 0.0 ? ys : 1.0;
    real r_pow = sig_p / ys_p;
    real u_pow = pow(r_pow, alpha);
    real log_u_c = log_u < 6.7 ? log_u : 6.7;
    real u_exp = exp(log_u_c);
    real u = use_pow != 0.0 ? u_pow : u_exp;
    real p = exp(-u);
    return y_inf != 0.0 ? 1.0 : p;
  }
}
