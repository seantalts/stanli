// double_exponential_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void double_exponential_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("double_exponential_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("double_exponential_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void double_exponential_lccdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("double_exponential_lccdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("double_exponential_lccdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void double_exponential_lccdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("double_exponential_lccdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("double_exponential_lccdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real double_exponential_lccdf_support(real y, real mu, real sigma) {
    if (y == positive_infinity()) return negative_infinity();
    return 0.0;
  }
  real double_exponential_lccdf_t1(real y, real mu, real sigma) {
    real z = (y - mu) / sigma;
    real zl = z < 0.0 ? z : 0.0;
    real zr = z < 0.0 ? 0.0 : z;
    real fl = log1p(-0.5 * exp(zl));
    real fr = -zr - 0.693147180559945309417232121458176568;
    return z < 0.0 ? fl : fr;
  }
}
