// gumbel_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void gumbel_lcdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("gumbel_lcdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("gumbel_lcdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void gumbel_lcdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("gumbel_lcdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("gumbel_lcdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void gumbel_lcdf_check3(real beta, int idx) {
    if (!(beta > 0.0)) {
      if (idx > 0)
        reject("gumbel_lcdf: Scale parameter[", idx, "] is ", beta, ", but must be positive!");
      reject("gumbel_lcdf: Scale parameter is ", beta, ", but must be positive!");
    }
  }
  real gumbel_lcdf_support(real y, real mu, real beta) {
    if (y == negative_infinity()) return negative_infinity();
    return 0.0;
  }
  real gumbel_lcdf_t1(real y, real mu, real beta) {
    return -exp(-(y - mu) / beta);
  }
}
