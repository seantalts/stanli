// lognormal_lpdf(y | mu, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused kernel.
functions {
  void lognormal_check1(real y, int idx) {
    if (!(y >= 0)) {
      if (idx > 0)
        reject("lognormal_lpdf: Random variable[", idx, "] is ", y,
               ", but must be nonnegative!");
      reject("lognormal_lpdf: Random variable is ", y, ", but must be nonnegative!");
    }
  }
  void lognormal_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("lognormal_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("lognormal_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void lognormal_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("lognormal_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive finite!");
      reject("lognormal_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real lognormal_support(real y) {
    // Stan Math returns LOG_ZERO, with zero partials, at y = 0.
    return y == 0 ? negative_infinity() : 0;
  }
  real lognormal_t1(real y, real mu, real sigma) {
    // Stan Math adds -log(sqrt(2 pi)) whenever an argument is autodiff, even
    // propto, which is exactly when this term is kept.
    real inv_sigma = inv(sigma);
    return -0.918938533204672741780329736405617639
           - 0.5 * (square(log(y) - mu) * square(inv_sigma));
  }
  real lognormal_t2(real sigma) {
    return -log(sigma);
  }
  real lognormal_t3(real y) {
    return -log(y);
  }
}
