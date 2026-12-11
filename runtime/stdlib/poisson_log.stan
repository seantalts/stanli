// poisson_log_lpmf(y | alpha), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void poisson_log_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("poisson_log_lpmf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("poisson_log_lpmf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void poisson_log_check2(real alpha, int idx) {
    if (is_nan(alpha)) {
      if (idx > 0)
        reject("poisson_log_lpmf: Log rate parameter[", idx, "] is ", alpha,
               ", but must be not nan!");
      reject("poisson_log_lpmf: Log rate parameter is ", alpha, ", but must be not nan!");
    }
  }
  real poisson_log_support(real y, real alpha) {
    if (alpha == positive_infinity() || (alpha == negative_infinity() && y != 0.0))
      return negative_infinity();
    return 0.0;
  }
  real poisson_log_t1(real y, real alpha) {
    real a_safe = y == 0.0 ? 0.0 : alpha;
    real prod = y * a_safe;
    return (y == 0.0 ? 0.0 : prod) - exp(alpha);
  }
  real poisson_log_t2(real y) {
    return -lgamma(y + 1.0);
  }
}
