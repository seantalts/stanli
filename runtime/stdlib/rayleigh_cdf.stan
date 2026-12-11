// rayleigh_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void rayleigh_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("rayleigh_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("rayleigh_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void rayleigh_cdf_check2(real sigma, int idx) {
    if (!(sigma > 0.0)) {
      if (idx > 0)
        reject("rayleigh_cdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive!");
      reject("rayleigh_cdf: Scale parameter is ", sigma, ", but must be positive!");
    }
  }
  real rayleigh_cdf_t1(real y, real sigma) {
    return -expm1(-0.5 * square(y / sigma));
  }
}
