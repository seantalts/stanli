// pareto_type_2_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void pareto_type_2_cdf_check1(real y, int idx) {
    if (!(y >= 0.0)) {
      if (idx > 0)
        reject("pareto_type_2_cdf: Random variable[", idx, "] is ", y,
               ", but must be nonnegative!");
      reject("pareto_type_2_cdf: Random variable is ", y, ", but must be nonnegative!");
    }
  }
  void pareto_type_2_cdf_check2(real lambda, int idx) {
    if (!(lambda > 0.0) || is_inf(lambda)) {
      if (idx > 0)
        reject("pareto_type_2_cdf: Scale parameter[", idx, "] is ", lambda, ", but must be positive finite!");
      reject("pareto_type_2_cdf: Scale parameter is ", lambda, ", but must be positive finite!");
    }
  }
  void pareto_type_2_cdf_check3(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("pareto_type_2_cdf: Shape parameter[", idx, "] is ", alpha, ", but must be positive finite!");
      reject("pareto_type_2_cdf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  void pareto_type_2_cdf_check4(real y, real mu, int idx) {
    if (!(y >= mu)) {
      if (idx > 0)
        reject("pareto_type_2_cdf: Random variable[", idx, "] is ", y,
               ", but must be greater than or equal to ", mu);
      reject("pareto_type_2_cdf: Random variable is ", y,
             ", but must be greater than or equal to ", mu);
    }
  }
  real pareto_type_2_cdf_t1(real y, real mu, real lambda, real alpha) {
    real u = (y - mu) / lambda;
    return -expm1(-alpha * log1p(u));
  }
}
