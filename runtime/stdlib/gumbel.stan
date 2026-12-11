// gumbel_lpdf(y | mu, beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in optable.hpp
// (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void gumbel_check1(real y, int idx) {
    if (is_nan(y)) {
      if (idx > 0)
        reject("gumbel_lpdf: Random variable[", idx, "] is ", y,
               ", but must be not nan!");
      reject("gumbel_lpdf: Random variable is ", y,
             ", but must be not nan!");
    }
  }
  void gumbel_check2(real mu, int idx) {
    if (is_inf(mu) || is_nan(mu)) {
      if (idx > 0)
        reject("gumbel_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be finite!");
      reject("gumbel_lpdf: Location parameter is ", mu,
             ", but must be finite!");
    }
  }
  void gumbel_check3(real beta, int idx) {
    if (!(beta > 0)) {
      if (idx > 0)
        reject("gumbel_lpdf: Scale parameter[", idx, "] is ", beta,
               ", but must be positive!");
      reject("gumbel_lpdf: Scale parameter is ", beta,
             ", but must be positive!");
    }
  }
  real gumbel_t1(real beta) {
    return -log(beta);
  }
  real gumbel_t2(real y, real mu, real beta) {
    real z = (y - mu) / beta;
    return -z - exp(-z);
  }
}
