// normal_lpdf(y | mu, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused SIMD kernel.
functions {
  void normal_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("normal_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("normal_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void normal_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("normal_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("normal_lpdf: Location parameter is ", mu,
             ", but must be finite!");
    }
  }
  void normal_check3(real sigma, int idx) {
    if (!(sigma > 0)) {
      if (idx > 0)
        reject("normal_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive!");
      reject("normal_lpdf: Scale parameter is ", sigma,
             ", but must be positive!");
    }
  }
  real normal_t1() {
    return -0.918938533204672741780329736405617639;  // -log(2 pi) / 2
  }
  real normal_t2(real sigma) {
    return -log(sigma);
  }
  real normal_t3(real y, real mu, real sigma) {
    real z = (y - mu) * inv(sigma);
    return -0.5 * square(z);
  }
}
