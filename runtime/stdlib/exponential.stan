// exponential_lpdf(y | beta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void exponential_check1(real y, int idx) {
    if (!(y >= 0)) {
      if (idx > 0)
        reject("exponential_lpdf: Random variable[", idx, "] is ", y, ", but must be nonnegative!");
      reject("exponential_lpdf: Random variable is ", y, ", but must be nonnegative!");
    }
  }
  void exponential_check2(real beta, int idx) {
    if (!(beta > 0) || is_inf(beta)) {
      if (idx > 0)
        reject("exponential_lpdf: Inverse scale parameter[", idx, "] is ", beta, ", but must be positive finite!");
      reject("exponential_lpdf: Inverse scale parameter is ", beta, ", but must be positive finite!");
    }
  }
  real exponential_t1(real beta) {
    return log(beta);
  }
  real exponential_t2(real y, real beta) {
    return -beta * y;
  }
}
