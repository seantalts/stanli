// uniform_lccdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void uniform_lccdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("uniform_lccdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("uniform_lccdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void uniform_lccdf_check2(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("uniform_lccdf: Lower bound parameter[", idx, "] is ", alpha, ", but must be finite!");
      reject("uniform_lccdf: Lower bound parameter is ", alpha, ", but must be finite!");
    }
  }
  void uniform_lccdf_check3(real beta, int idx) {
    if (is_inf(beta) || is_nan(beta)) {
      if (idx > 0)
        reject("uniform_lccdf: Upper bound parameter[", idx, "] is ", beta, ", but must be finite!");
      reject("uniform_lccdf: Upper bound parameter is ", beta, ", but must be finite!");
    }
  }
  void uniform_lccdf_check4(real beta, real alpha, int idx) {
    if (!(beta > alpha)) {
      if (idx > 0)
        reject("uniform_lccdf: Upper bound parameter[", idx, "] is ", beta,
               ", but must be greater than ", alpha);
      reject("uniform_lccdf: Upper bound parameter is ", beta,
             ", but must be greater than ", alpha);
    }
  }
  real uniform_lccdf_support(real y, real alpha, real beta) {
    if (y >= beta) return negative_infinity();
    return 0.0;
  }
  real uniform_lccdf_t1(real y, real alpha, real beta) {
    real yc = y < alpha ? alpha : y;
    real lp = log(beta - yc) - log(beta - alpha);
    return y < alpha ? 0.0 : lp;
  }
}
