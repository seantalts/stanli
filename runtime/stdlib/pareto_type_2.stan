// pareto_type_2_lpdf(y | mu, lambda, alpha), for
// tools/stdlib_emit/gen_stdlib.py, which documents what each function name
// means. The arguments are in optable.hpp (STANLI_STDLIB_DENSITY_ARGS); the
// bound of check 1 prints as Stan Math prints it
// (STANLI_STDLIB_CHECK_BOUND_FORMATS).
functions {
  void pareto_type_2_check1(real y, real mu, int idx) {
    if (!(y >= mu)) {
      if (idx > 0)
        reject("pareto_type_2_lpdf: Random variable[", idx, "] is ", y,
               ", but must be greater than or equal to ", mu);
      reject("pareto_type_2_lpdf: Random variable is ", y,
             ", but must be greater than or equal to ", mu);
    }
  }
  void pareto_type_2_check2(real lambda, int idx) {
    if (!(lambda > 0) || is_inf(lambda)) {
      if (idx > 0)
        reject("pareto_type_2_lpdf: Scale parameter[", idx, "] is ", lambda,
               ", but must be positive finite!");
      reject("pareto_type_2_lpdf: Scale parameter is ", lambda,
             ", but must be positive finite!");
    }
  }
  void pareto_type_2_check3(real alpha, int idx) {
    if (!(alpha > 0) || is_inf(alpha)) {
      if (idx > 0)
        reject("pareto_type_2_lpdf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("pareto_type_2_lpdf: Shape parameter is ", alpha,
             ", but must be positive finite!");
    }
  }
  real pareto_type_2_t1(real alpha) {
    return log(alpha);
  }
  real pareto_type_2_t2(real lambda) {
    return -log(lambda);
  }
  real pareto_type_2_t3(real y, real mu, real lambda, real alpha) {
    real d = y - mu;
    real dbl_max = 1.7976931348623157e308;
    real u_raw = d / lambda;
    real d_norm = u_raw > dbl_max ? lambda : d;
    real lp_norm = log1p(d_norm / lambda);
    real lp_ovf = log(lambda + d) - log(lambda);
    return -(alpha + 1) * (u_raw > dbl_max ? lp_ovf : lp_norm);
  }
}
