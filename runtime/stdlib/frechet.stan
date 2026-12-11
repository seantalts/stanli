// frechet_lpdf(y | alpha, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void frechet_check1(real y, int idx) {
    if (!(y > 0)) {
      if (idx > 0)
        reject("frechet_lpdf: Random variable[", idx, "] is ", y,
               ", but must be positive!");
      reject("frechet_lpdf: Random variable is ", y,
             ", but must be positive!");
    }
  }
  void frechet_check2(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("frechet_lpdf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("frechet_lpdf: Shape parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  void frechet_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("frechet_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive finite!");
      reject("frechet_lpdf: Scale parameter is ", sigma,
             ", but must be positive finite!");
    }
  }
  real frechet_t1(real alpha) {
    return log(alpha);
  }
  real frechet_t2(real y, real alpha) {
    return -(alpha + 1.0) * log(y);
  }
  real frechet_t3(real alpha, real sigma) {
    return alpha * log(sigma);
  }
  real frechet_t4(real y, real alpha, real sigma) {
    // (sigma / y)^alpha. The quotient z rounds, and the power multiplies that
    // rounding by alpha. sigma - z y is exact in one fma, so
    // c = alpha (sigma - z y) / sigma is alpha times z's relative error, and
    // (z (1 + dz/z))^alpha = z^alpha (1 + c) to within a rounding while alpha
    // is below about 1e8. Clamping c to [-0.5, 0.5] keeps (1 + c) positive and
    // finite even if z overflows to +inf or y = +inf (making fma NaN), and
    // multiplying p * (1 + c) keeps p = +inf at -inf rather than NaN.
    real z = sigma / y;
    real dbl_max = 1.7976931348623157e308;
    real y_fin = y > dbl_max ? sigma : y;
    real c = alpha * (fma(-z, y_fin, sigma) / sigma);
    real p = pow(z, alpha);
    return -p * (1.0 + fmin(fmax(c, -0.5), 0.5));
  }
}
