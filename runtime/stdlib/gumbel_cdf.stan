// gumbel_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void gumbel_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("gumbel_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("gumbel_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void gumbel_cdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("gumbel_cdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("gumbel_cdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void gumbel_cdf_check3(real beta, int idx) {
    if (!(beta > 0.0)) {
      if (idx > 0)
        reject("gumbel_cdf: Scale parameter[", idx, "] is ", beta, ", but must be positive!");
      reject("gumbel_cdf: Scale parameter is ", beta, ", but must be positive!");
    }
  }
  real gumbel_cdf_t1(real y, real mu, real beta) {
    return exp(-exp(-(y - mu) / beta));
  }
}
