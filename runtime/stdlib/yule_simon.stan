// yule_simon_lpmf(y | alpha), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void yule_simon_check1(int y, int idx) {
    if (y < 1) {
      if (idx > 0)
        reject("yule_simon_lpmf: Outcome variable[", idx, "] is ", y,
               ", but must be greater than or equal to 1");
      reject("yule_simon_lpmf: Outcome variable is ", y,
             ", but must be greater than or equal to 1");
    }
  }
  void yule_simon_check2(real alpha, int idx) {
    if (!(alpha > 0.0) || is_inf(alpha)) {
      if (idx > 0)
        reject("yule_simon_lpmf: Shape parameter[", idx, "] is ", alpha,
               ", but must be positive finite!");
      reject("yule_simon_lpmf: Shape parameter is ", alpha, ", but must be positive finite!");
    }
  }
  real yule_simon_t1(real y) {
    return lgamma(y);
  }
  real yule_simon_t2(real y, real alpha) {
    real a1 = alpha + 1.0;
    return log(alpha) + lgamma(a1) - lgamma(y + a1);
  }
}
