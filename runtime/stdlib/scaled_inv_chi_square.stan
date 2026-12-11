// scaled_inv_chi_square_lpdf(y | nu, s), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void scaled_inv_chi_square_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("scaled_inv_chi_square_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("scaled_inv_chi_square_lpdf: Random variable is ", y,
             ", but must be not nan!");
    }
  }
  void scaled_inv_chi_square_check2(real nu, int idx) {
    if (!(nu > 0) || is_inf(nu)) {
      if (idx > 0)
        reject("scaled_inv_chi_square_lpdf: Degrees of freedom parameter[", idx,
               "] is ", nu, ", but must be positive finite!");
      reject("scaled_inv_chi_square_lpdf: Degrees of freedom parameter is ", nu,
             ", but must be positive finite!");
    }
  }
  void scaled_inv_chi_square_check3(real s, int idx) {
    if (!(s > 0) || is_inf(s)) {
      if (idx > 0)
        reject("scaled_inv_chi_square_lpdf: Scale parameter[", idx, "] is ", s,
               ", but must be positive finite!");
      reject("scaled_inv_chi_square_lpdf: Scale parameter is ", s,
             ", but must be positive finite!");
    }
  }
  real scaled_inv_chi_square_support(real y) {
    return y <= 0 ? negative_infinity() : 0;
  }
  real scaled_inv_chi_square_t1(real nu) {
    real half_nu = 0.5 * nu;
    return half_nu * log(half_nu) - lgamma(half_nu);
  }
  real scaled_inv_chi_square_t2(real nu, real s) {
    return nu * log(s);
  }
  real scaled_inv_chi_square_t3(real y, real nu) {
    return -(0.5 * nu + 1.0) * log(y);
  }
  real scaled_inv_chi_square_t4(real y, real nu, real s) {
    return -0.5 * nu * square(s) * inv(y);
  }
}
