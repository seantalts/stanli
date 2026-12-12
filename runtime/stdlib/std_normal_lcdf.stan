// std_normal_lcdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void std_normal_lcdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("std_normal_lcdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("std_normal_lcdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  // Under stdlib_emit_primitives, std_normal_lcdf(scaled_y) takes x / sqrt(2).
  real std_normal_lcdf_t1(real y) {
    return std_normal_lcdf(y * 0.707106781186547524400844362104849039);
  }
}
