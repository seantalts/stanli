// exponential_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void exponential_lccdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("exponential_lccdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("exponential_lccdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void exponential_lccdf_check2(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("exponential_lccdf: Inverse scale parameter[", idx, "] is ", beta, ", but must be positive finite!");
      reject("exponential_lccdf: Inverse scale parameter is ", beta, ", but must be positive finite!");
    }
  }
  real exponential_lccdf_support(real y, real beta) {
    if (is_inf(y)) return negative_infinity();
    return 0.0;
  }
  real exponential_lccdf_t1(real y, real beta) {
    return -beta * y;
  }
}
