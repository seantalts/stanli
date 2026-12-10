// skew_normal_lpdf(y | xi, omega, alpha), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  // log(erfc(x)), the runtime's primitive (no body here): its value and
  // derivative stay finite where erfc(x) is subnormal.
  real log_erfc(real x);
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
    return log_erfc(-alpha * ((y - mu) / sigma)
                    * 0.707106781186547524400844362104849039);
  }
}
