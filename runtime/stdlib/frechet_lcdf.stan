// frechet_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void frechet_lcdf_check1(real y, int idx) {
    if (!(y > 0.0)) {
      if (idx > 0)
        reject("frechet_lcdf: Random variable[", idx, "] is ", y, ", but must be positive!");
      reject("frechet_lcdf: Random variable is ", y, ", but must be positive!");
    }
  }
  void frechet_lcdf_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("frechet_lcdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("frechet_lcdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void frechet_lcdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0) || is_inf(sigma)) {
      if (idx > 0)
        reject("frechet_lcdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive finite!");
      reject("frechet_lcdf: Scale parameter is ", sigma, ", but must be positive finite!");
    }
  }
  real frechet_lcdf_t1(real y, real alpha, real sigma) {
    real y_inf = abs(y) == positive_infinity() ? 1.0 : 0.0;
    real ys = y_inf != 0.0 ? 1.0 : y;
    real neg_u = -exp(alpha * (log(sigma) - log(ys)));
    return y_inf != 0.0 ? 0.0 : neg_u;
  }
}
