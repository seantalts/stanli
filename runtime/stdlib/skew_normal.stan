// skew_normal_lpdf(y | xi, omega, alpha), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  // Straight-line log(erfc(x + dx)): 8-term asymptotic series for x >= 15
  // (stays finite and differentiable where erfc(x) underflows) and
  // log(erfc(x)) + dx * d(log_erfc)/dx below. The first-order dx correction on
  // (-27, 15) compensates for 2 * x^2 amplification of x rounding in exp(-x^2).
  real log_erfc_dx(real x, real dx) {
    real c15 = 15.0;
    real zero = 0.0;
    real xa = x >= c15 ? x : c15;
    real inv_xa = inv(xa);
    real t = 0.5 * square(inv_xa);
    real s = 1.0 + t * (-1.0 + t * (3.0 + t * (-15.0 + t * (105.0
             + t * (-945.0 + t * (10395.0 - 135135.0 * t))))));
    real xm = x >= c15 ? c15 : x;
    real e_val = erfc(xm);
    real s_val = s * inv_xa;
    real arg = x >= c15 ? s_val : e_val;
    real log_arg = log(arg);
    real asymp = log_arg - square(xa) - 0.5723649429247000870717136756012478;
    real dx_clamped = fmin(fmax(dx, -1e-6), 1e-6);
    real dx_safe = (x > -27.0) * (x < c15) * dx_clamped;
    real xm2 = fmax(xm, -27.0);
    real corr = -1.1283791670955125738961589031215452 * exp(-square(xm2))
                * inv(e_val) * dx_safe;
    real body_dx = log_arg + corr;
    real body = abs(x) > 4.0 ? body_dx : log_arg;
    return x >= c15 ? asymp : body;
  }
  void skew_normal_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("skew_normal_lpdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("skew_normal_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void skew_normal_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("skew_normal_lpdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("skew_normal_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void skew_normal_check3(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("skew_normal_lpdf: Shape parameter[", idx, "] is ", alpha, ", but must be finite!");
      reject("skew_normal_lpdf: Shape parameter is ", alpha, ", but must be finite!");
    }
  }
  void skew_normal_check4(real sigma, int idx) {
    if (!(sigma > 0)) {
      if (idx > 0)
        reject("skew_normal_lpdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive!");
      reject("skew_normal_lpdf: Scale parameter is ", sigma, ", but must be positive!");
    }
  }
  real skew_normal_t1() {
    return -0.918938533204672741780329736405617639;  // -log(2 pi) / 2
  }
  real skew_normal_t2(real sigma) {
    return -log(sigma);
  }
  real skew_normal_t3(real y, real mu, real sigma) {
    return -0.5 * square((y - mu) / sigma);
  }
  real skew_normal_t4(real y, real mu, real sigma, real alpha) {
    real d = y - mu;
    real q = d / sigma;
    real u = alpha * q;
    real inv_sqrt2_hi = 0.70710678118654757273731092936941422522068023681640625;
    real inv_sqrt2_lo = -4.8336466567264567255e-17;
    real x = -u * inv_sqrt2_hi;
    real dbl_max = 1.7976931348623157e308;
    real sigma_fin = sigma > dbl_max ? alpha : sigma;
    real r_q = fma(-q, sigma_fin, d);
    real r_u = fma(alpha, q, -u) + alpha * (r_q / sigma);
    real dx = -(fma(u, inv_sqrt2_hi, x) + u * inv_sqrt2_lo
                + r_u * inv_sqrt2_hi);
    return log_erfc_dx(x, dx);
  }
}
