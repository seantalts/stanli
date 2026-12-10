// std_normal_lpdf(y), for tools/stdlib_emit/gen_stdlib.py, which documents
// what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS). Scalar (N == 1) calls inline into StanLIR;
// vector (N > 1) calls stay on the vector kernel.
functions {
  void std_normal_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("std_normal_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("std_normal_lpdf: Random variable is ", y,
             ", but must be not nan!");
    }
  }
  real std_normal_t1() {
    return -0.918938533204672741780329736405617639;  // -log(2 pi) / 2
  }
  real std_normal_t2(real y) {
    return -0.5 * square(y);
  }
}
