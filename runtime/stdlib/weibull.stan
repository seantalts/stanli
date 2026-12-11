// weibull_lpdf(y | alpha, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void weibull_check1(real y, int idx) {
    if (is_inf(y) || is_nan(y)) {
      if (idx > 0)
        reject("weibull_lpdf: Random variable[", idx, "] is ", y,
               ", but must be finite!");
      reject("weibull_lpdf: Random variable is ", y, ", but must be finite!");
    }
  }
  void weibull_check2(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("weibull_lpdf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("weibull_lpdf: Shape parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  void weibull_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("weibull_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive finite!");
      reject("weibull_lpdf: Scale parameter is ", sigma,
             ", but must be positive finite!");
    }
  }
  real weibull_support(real y) {
    return y < 0 ? negative_infinity() : 0;
  }
  real weibull_t1(real alpha) {
    return log(alpha);
  }
  real weibull_t2(real y, real alpha) {
    return (alpha - 1) * log(y);
  }
  real weibull_t3(real alpha, real sigma) {
    return -alpha * log(sigma);
  }
  real weibull_t4(real y, real alpha, real sigma) {
    // (y / sigma)^alpha. The quotient z rounds, and the power multiplies
    // that rounding by alpha. y - z sigma is exact in one fma, so
    // c = alpha (y - z sigma) / y is alpha times z's relative error, and
    // (z (1 + dz/z))^alpha = z^alpha (1 + c) to within a rounding while
    // alpha is below about 1e8. Clamping c to [-0.5, 0.5] keeps (1 + c)
    // positive and finite even if z overflows to +inf (making fma -inf),
    // and multiplying p * (1 + c) keeps p = +inf with c = 0 at -inf rather
    // than NaN. At y = 0 the remainder is 0 and fmax avoids dividing by 0.
    real z = y / sigma;
    real c = alpha * (fma(-z, sigma, y) / fmax(y, 4.9406564584124654e-324));
    real p = pow(z, alpha);
    // A positive y with z below DBL_MIN leaves z with few or no digits (or
    // 0), which the power can raise to a large share of the density
    // (alpha = 0.001); there p = exp(alpha (log y - log sigma)). The other
    // arm's exponent is 0 and y = 0 reads log(1), so that neither arm
    // overflows or divides 0 by 0 where it is not taken.
    real z_sub = y > 0 ? z : 1.0;
    real lz_all = log(y > 0 ? y : 1.0) - log(sigma);
    real lz = z_sub < 2.2250738585072014e-308 ? lz_all : 0.0;
    real p_sub = exp(alpha * lz);
    real p_norm = p * (1.0 + fmin(fmax(c, -0.5), 0.5));
    return -(z_sub < 2.2250738585072014e-308 ? p_sub : p_norm);
  }
}
