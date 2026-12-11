// binomial_lpmf(n | N, theta), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void binomial_check1(int n, int N, int idx) {
    if (n < 0 || n > N) {
      if (idx > 0)
        reject("binomial_lpmf: Successes variable[", idx, "] is ", n,
               ", but must be in the interval [0, ", N, "]");
      reject("binomial_lpmf: Successes variable is ", n,
             ", but must be in the interval [0, ", N, "]");
    }
  }
  void binomial_check2(int N, int idx) {
    if (N < 0) {
      if (idx > 0)
        reject("binomial_lpmf: Population size parameter[", idx, "] is ", N,
               ", but must be >= 0!");
      reject("binomial_lpmf: Population size parameter is ", N, ", but must be >= 0!");
    }
  }
  void binomial_check3(real theta, int idx) {
    if (!(theta >= 0.0 && theta <= 1.0)) {
      if (idx > 0)
        reject("binomial_lpmf: Probability parameter[", idx, "] is ", theta,
               ", but must be in the interval [0, 1]");
      reject("binomial_lpmf: Probability parameter is ", theta,
             ", but must be in the interval [0, 1]");
    }
  }
  real binomial_t1(real n, real N) {
    return lchoose(N, n);
  }
  real binomial_t2(real n, real N, real theta) {
    // Clamp untaken log/log1m arms away from 0/1 to avoid 0 / 0 in AD.
    real t1 = n == 0.0 ? 1.0 : theta;
    real t2 = n == N ? 0.0 : theta;
    real p1 = n * log(t1);
    real p2 = (N - n) * log1m(t2);
    return (n == 0.0 ? 0.0 : p1) + (n == N ? 0.0 : p2);
  }
}
