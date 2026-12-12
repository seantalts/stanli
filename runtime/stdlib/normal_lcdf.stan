// normal_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void normal_lcdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("normal_lcdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("normal_lcdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  void normal_lcdf_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("normal_lcdf: Location parameter[", idx, "] is ", mu, ", but must be finite!");
      reject("normal_lcdf: Location parameter is ", mu, ", but must be finite!");
    }
  }
  void normal_lcdf_check3(real sigma, int idx) {
    if (!(sigma > 0.0)) {
      if (idx > 0)
        reject("normal_lcdf: Scale parameter[", idx, "] is ", sigma, ", but must be positive!");
      reject("normal_lcdf: Scale parameter is ", sigma, ", but must be positive!");
    }
  }
  // Under stdlib_emit_primitives, std_normal_lcdf(scaled_y) takes x / sqrt(2).
  real normal_lcdf_t1(real y, real mu, real sigma) {
    return std_normal_lcdf((y - mu) / (sigma * 1.414213562373095048801688724209698079));
  }
}
