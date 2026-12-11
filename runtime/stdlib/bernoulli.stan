// bernoulli_lpmf(y | theta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void bernoulli_check1(int y, int idx) {
    if (y < 0 || y > 1) {
      if (idx > 0)
        reject("bernoulli_lpmf: n[", idx, "] is ", y, ", but must be in the interval [0, 1]");
      reject("bernoulli_lpmf: n is ", y, ", but must be in the interval [0, 1]");
    }
  }
  void bernoulli_check2(real theta, int idx) {
    if (!(theta >= 0.0 && theta <= 1.0)) {
      if (idx > 0)
        reject("bernoulli_lpmf: Probability parameter[", idx, "] is ", theta,
               ", but must be in the interval [0, 1]");
      reject("bernoulli_lpmf: Probability parameter is ", theta,
             ", but must be in the interval [0, 1]");
    }
  }
  real bernoulli_t1(real y, real theta) {
    // Clamp the untaken arm away from 0/1 so AD never forms 0 / 0 at boundary
    // probabilities (theta == 0 with y == 0, or theta == 1 with y == 1).
    real t_one = y == 1.0 ? theta : 1.0;
    real t_zero = y == 1.0 ? 0.0 : theta;
    real l1 = log(t_one);
    real l0 = log1m(t_zero);
    return y == 1.0 ? l1 : l0;
  }
}
