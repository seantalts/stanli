// double_exponential_lpdf(y | mu, sigma), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void double_exponential_check1(real y, int idx) {
    if (is_inf(y) || is_nan(y)) {
      if (idx > 0)
        reject("double_exponential_lpdf: Random variable[", idx, "] is ", y, ", but must be finite!");
      reject("double_exponential_lpdf: Random variable is ", y, ", but must be finite!");
    }
  }
  void double_exponential_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("double_exponential_lpdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("double_exponential_lpdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void double_exponential_check3(real sigma, int idx) {
    if (!(sigma > 0) || is_inf(sigma)) {
      if (idx > 0)
        reject("double_exponential_lpdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("double_exponential_lpdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real double_exponential_t1() {
    return -0.693147180559945309417232121458176568;  // -log(2)
  }
  real double_exponential_t2(real sigma) {
    return -log(sigma);
  }
  real double_exponential_t3(real y, real mu, real sigma) {
    // |y - mu| * (1 / sigma), as Stan Math; the pullback of abs is 0 at
    // y == mu, where Stan Math's sign(y - mu) is.
    return -abs(y - mu) * inv(sigma);
  }
}
