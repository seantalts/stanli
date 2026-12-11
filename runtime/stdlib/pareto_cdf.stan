// pareto_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void pareto_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("pareto_cdf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("pareto_cdf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void pareto_cdf_check2(real y_min, int idx) {
    if (!(y_min > 0.0) || is_inf(y_min)) {
      if (idx > 0)
        reject("pareto_cdf: Scale parameter[", idx, "] is ", y_min, ", but must be positive finite!");
      reject("pareto_cdf: Scale parameter is ", y_min, ", but must be positive finite!");
    }
  }
  void pareto_cdf_check3(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("pareto_cdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("pareto_cdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  real pareto_cdf_t1(real y, real y_min, real alpha) {
    real ys = y <= y_min ? y_min : y;
    real p = -expm1(alpha * (log(y_min) - log(ys)));
    return y <= y_min ? 0.0 : p;
  }
}
