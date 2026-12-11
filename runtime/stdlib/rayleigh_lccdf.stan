// rayleigh_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void rayleigh_lccdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("rayleigh_lccdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("rayleigh_lccdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void rayleigh_lccdf_check2(real sigma, int idx) {
    if (!(sigma > 0.0)) {
      if (idx > 0)
        reject("rayleigh_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive!");
      reject("rayleigh_lccdf: Scale parameter is ", sigma, ", but must be positive!");
    }
  }
  real rayleigh_lccdf_support(real y, real sigma) {
    if (is_inf(y)) return negative_infinity();
    return 0.0;
  }
  real rayleigh_lccdf_t1(real y, real sigma) {
    return -0.5 * square(y / sigma);
  }
}
