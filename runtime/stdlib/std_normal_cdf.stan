// std_normal_cdf, for tools/stdlib_emit/gen_stdlib.py.
functions {
  void std_normal_cdf_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("std_normal_cdf: Random variable[", idx, "] is ", y, ", but must be not nan!");
      reject("std_normal_cdf: Random variable is ", y, ", but must be not nan!");
    }
  }
  real std_normal_cdf_t1(real y) {
    return 0.5 * erfc(-y * 0.707106781186547524400844362104849039);
  }
}
