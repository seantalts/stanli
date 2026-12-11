// beta_proportion_lpdf(y | mu, kappa), for tools/stdlib_emit/gen_stdlib.py,
// which documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void beta_proportion_check1(real mu, int idx) {
    if (!(mu > 0)) {
      if (idx > 0)
        reject("beta_proportion_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be positive!");
      reject("beta_proportion_lpdf: Location parameter is ", mu,
             ", but must be positive!");
    }
  }
  void beta_proportion_check2(real mu, int idx) {
    if (!(mu < 1.0)) {
      if (idx > 0)
        reject("beta_proportion_lpdf: Location parameter[", idx, "] is ", mu,
               ", but must be less than 1.000000");
      reject("beta_proportion_lpdf: Location parameter is ", mu,
             ", but must be less than 1.000000");
    }
  }
  void beta_proportion_check3(real kappa, int idx) {
    if (!(kappa > 0) || is_inf(kappa)) {
      if (idx > 0)
        reject("beta_proportion_lpdf: Precision parameter[", idx, "] is ",
               kappa, ", but must be positive finite!");
      reject("beta_proportion_lpdf: Precision parameter is ", kappa,
             ", but must be positive finite!");
    }
  }
  void beta_proportion_check4(real y, int idx) {
    if (!(y >= 0 && y <= 1)) {
      if (idx > 0)
        reject("beta_proportion_lpdf: Random variable[", idx, "] is ", y,
               ", but must be in the interval [0, 1]");
      reject("beta_proportion_lpdf: Random variable is ", y,
             ", but must be in the interval [0, 1]");
    }
  }
  // At y = 0 (or 1) the term of mu * kappa (or (1 - mu) * kappa) is
  // (alpha - 1) * -inf, as in Stan Math: +inf below 1, -inf above 1 and NaN
  // at 1.
  real beta_proportion_t1(real kappa) {
    return lgamma(kappa);
  }
  real beta_proportion_t2(real mu, real kappa) {
    real a = mu * kappa;
    real b = (1.0 - mu) * kappa;
    return -lgamma(a) - lgamma(b);
  }
  real beta_proportion_t3(real y, real mu, real kappa) {
    real a = mu * kappa;
    real b = (1.0 - mu) * kappa;
    return (a - 1.0) * log(y) + (b - 1.0) * log1m(y);
  }
}
