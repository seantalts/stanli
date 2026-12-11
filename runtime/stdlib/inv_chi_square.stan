// inv_chi_square_lpdf(y | nu), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void inv_chi_square_check1(real nu, int idx) {
    if (!(nu > 0) || is_inf(nu)) {
      if (idx > 0)
        reject("inv_chi_square_lpdf: Degrees of freedom parameter[", idx,
               "] is ", nu, ", but must be positive finite!");
      reject("inv_chi_square_lpdf: Degrees of freedom parameter is ", nu,
             ", but must be positive finite!");
    }
  }
  void inv_chi_square_check2(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("inv_chi_square_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("inv_chi_square_lpdf: Random variable is ", y,
             ", but must be not nan!");
    }
  }
  real inv_chi_square_support(real y) {
    return y <= 0 ? negative_infinity() : 0;
  }
  real inv_chi_square_t1(real nu) {
    return -nu * (0.5 * log(2.0)) - lgamma(0.5 * nu);
  }
  real inv_chi_square_t2(real y, real nu) {
    return -(0.5 * nu + 1.0) * log(y);
  }
  real inv_chi_square_t3(real y) {
    return -0.5 * inv(y);
  }
}
