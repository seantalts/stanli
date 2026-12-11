// poisson_lpmf(y | lambda), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void poisson_check1(int y, int idx) {
    if (y < 0) {
      if (idx > 0)
        reject("poisson_lpmf: Random variable[", idx, "] is ", y, ", but must be >= 0!");
      reject("poisson_lpmf: Random variable is ", y, ", but must be >= 0!");
    }
  }
  void poisson_check2(real lambda, int idx) {
    if (!(lambda >= 0.0)) {
      if (idx > 0)
        reject("poisson_lpmf: Rate parameter[", idx, "] is ", lambda,
               ", but must be nonnegative!");
      reject("poisson_lpmf: Rate parameter is ", lambda, ", but must be nonnegative!");
    }
  }
  real poisson_support(real y, real lambda) {
    if (is_inf(lambda) || (lambda == 0.0 && y != 0.0))
      return negative_infinity();
    return 0.0;
  }
  real poisson_t1(real y, real lambda) {
    // Use lmultiply (scalar libm log) so large counts y ~ 1000 do not
    // amplify packet block_log's 1-2 ULP error against -lgamma(y + 1).
    return lmultiply(y, lambda) - lambda;
  }
  real poisson_t2(real y) {
    return -lgamma(y + 1.0);
  }
}
