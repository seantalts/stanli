// uniform_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void uniform_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("uniform_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("uniform_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void uniform_cdf_check2(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("uniform_cdf: Lower bound parameter[", idx, "] is ", alpha, ", but must be finite!");
      reject("uniform_cdf: Lower bound parameter is ", alpha, ", but must be finite!");
    }
  }
  void uniform_cdf_check3(real beta, int idx) {
    if (is_inf(beta) || is_nan(beta)) {
      if (idx > 0)
        reject("uniform_cdf: Upper bound parameter[", idx, "] is ", beta, ", but must be finite!");
      reject("uniform_cdf: Upper bound parameter is ", beta, ", but must be finite!");
    }
  }
  void uniform_cdf_check4(real beta, real alpha, int idx) {
    if (!(beta > alpha)) {
      if (idx > 0)
        reject("uniform_cdf: Upper bound parameter[", idx, "] is ", beta,
               ", but must be greater than ", alpha);
      reject("uniform_cdf: Upper bound parameter is ", beta,
             ", but must be greater than ", alpha);
    }
  }
  real uniform_cdf_t1(real y, real alpha, real beta) {
    real yc1 = y > beta ? beta : y;
    real yc = y < alpha ? alpha : yc1;
    real p = (yc - alpha) / (beta - alpha);
    real mid_or_hi = y > beta ? 1.0 : p;
    return y < alpha ? 0.0 : mid_or_hi;
  }
}
