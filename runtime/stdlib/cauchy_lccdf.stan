// cauchy_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void cauchy_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("cauchy_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("cauchy_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void cauchy_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("cauchy_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("cauchy_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void cauchy_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("cauchy_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("cauchy_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real cauchy_lccdf_support(real y, real mu, real sigma) {
    if (y == positive_infinity()) return negative_infinity();
    return 0.0;
  }
  real cauchy_lccdf_t1(real y, real mu, real sigma) {
    real z = (y - mu) / sigma;
    return log(atan2(1.0, z) * 0.318309886183790671537767526745028724);
  }
}
