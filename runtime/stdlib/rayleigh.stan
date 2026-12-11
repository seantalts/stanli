// rayleigh_lpdf(y | sigma), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void rayleigh_check1(real sigma, int idx) {
    if (!(sigma > 0)) {
      if (idx > 0)
        reject("rayleigh_lpdf: Scale parameter[", idx, "] is ", sigma,
               ", but must be positive!");
      reject("rayleigh_lpdf: Scale parameter is ", sigma,
             ", but must be positive!");
    }
  }
  void rayleigh_check2(real y, int idx) {
    if (!(y > 0)) {
      if (idx > 0)
        reject("rayleigh_lpdf: Random variable[", idx, "] is ", y,
               ", but must be positive!");
      reject("rayleigh_lpdf: Random variable is ", y,
             ", but must be positive!");
    }
  }
  real rayleigh_t1(real y) {
    return log(y);
  }
  real rayleigh_t2(real sigma) {
    return -2.0 * log(sigma);
  }
  real rayleigh_t3(real y, real sigma) {
    return -0.5 * square(y * inv(sigma));
  }
}
