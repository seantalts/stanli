// uniform_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void uniform_lcdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("uniform_lcdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("uniform_lcdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void uniform_lcdf_check2(real alpha, int idx) {
    if (is_inf(alpha) || is_nan(alpha)) {
      if (idx > 0)
        reject("uniform_lcdf: Lower bound parameter[", idx, "] is ", alpha, ", but must be finite!");
      reject("uniform_lcdf: Lower bound parameter is ", alpha, ", but must be finite!");
    }
  }
  void uniform_lcdf_check3(real beta, int idx) {
    if (is_inf(beta) || is_nan(beta)) {
      if (idx > 0)
        reject("uniform_lcdf: Upper bound parameter[", idx, "] is ", beta, ", but must be finite!");
      reject("uniform_lcdf: Upper bound parameter is ", beta, ", but must be finite!");
    }
  }
  void uniform_lcdf_check4(real beta, real alpha, int idx) {
    if (!(beta > alpha)) {
      if (idx > 0)
        reject("uniform_lcdf: Upper bound parameter[", idx, "] is ", beta,
               ", but must be greater than ", alpha);
      reject("uniform_lcdf: Upper bound parameter is ", beta,
             ", but must be greater than ", alpha);
    }
  }
  real uniform_lcdf_support(real y, real alpha, real beta) {
    if (y <= alpha) return negative_infinity();
    return 0.0;
  }
  real uniform_lcdf_t1(real y, real alpha, real beta) {
    real yc = y > beta ? beta : y;
    real lp = log(yc - alpha) - log(beta - alpha);
    return y > beta ? 0.0 : lp;
  }
}
