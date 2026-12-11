// exponential_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void exponential_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("exponential_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("exponential_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void exponential_cdf_check2(real beta, int idx) {
    if (!(beta > 0.0) || is_inf(beta)) {
      if (idx > 0)
        reject("exponential_cdf: Inverse scale parameter[", idx, "] is ", beta, ", but must be positive finite!");
      reject("exponential_cdf: Inverse scale parameter is ", beta, ", but must be positive finite!");
    }
  }
  real exponential_cdf_t1(real y, real beta) {
    return -expm1(-beta * y);
  }
}
