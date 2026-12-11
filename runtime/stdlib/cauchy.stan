// cauchy_lpdf(y | mu, sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the hand-fused kernel.
functions {
  void cauchy_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("cauchy_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("cauchy_lpdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void cauchy_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("cauchy_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("cauchy_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void cauchy_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("cauchy_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive finite!");
      reject("cauchy_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real cauchy_t1(real y, real mu, real sigma) {
    return -log1p(square((y - mu) * inv(sigma)));
  }
  real cauchy_t2() {
    return -1.14472988584940017414342735135305871165;  // -log(pi)
  }
  real cauchy_t3(real sigma) {
    return -log(sigma);
  }
}
