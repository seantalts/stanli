// pareto_lpdf(y | y_min, alpha), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void pareto_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("pareto_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("pareto_lpdf: Random variable is ", y,
             ", but must be not nan!");
    }
  }
  void pareto_check2(real y_min, int idx) {
    if (!(y_min > 0) || is_inf(y_min)) {
      if (idx > 0)
        reject("pareto_lpdf: Scale parameter[", idx, "] is ", y_min,
               ", but must be positive finite!");
      reject("pareto_lpdf: Scale parameter is ", y_min,
             ", but must be positive finite!");
    }
  }
  void pareto_check3(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("pareto_lpdf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("pareto_lpdf: Shape parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  real pareto_support(real y, real y_min) {
    return y < y_min ? negative_infinity() : 0;
  }
  real pareto_t1(real alpha) {
    return log(alpha);
  }
  real pareto_t2(real y, real alpha) {
    return -(alpha + 1.0) * log(y);
  }
  real pareto_t3(real y_min, real alpha) {
    return alpha * log(y_min);
  }
}
