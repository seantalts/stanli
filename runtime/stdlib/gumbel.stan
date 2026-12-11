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
    // z = (y - mu) / beta rounds by up to 1.5 ulp, which exp(-z) amplifies by
    // |z|. Split 1 / beta = inv_beta + inv_b_lo once in the prologue when beta
    // is scalar so the loop adds only dc * inv_b_lo and exp(-z) * (1 - z_lo)
    // recovers full accuracy without fma in the loop. Clamping keeps infinities
    // and subnormal beta finite in both value and pullback.
    real inv_beta = inv(beta);
    real b_ok = (beta > 0.1) * (beta < 1e100);
    real b = fmin(beta, 1e100);
    real inv_b_lo = b_ok * fma(-b, inv_beta, 1.0) * inv_beta;
    real d = y - mu;
    real z = d * inv_beta;
    real dc = fmin(fmax(d, -1e13), 1e13);
    real z_lo = dc * inv_b_lo;
    real ez = exp(-z);
    return -z - ez + (abs(z) <= 710.0) * fmin(ez, 1e300) * z_lo;
  }
}
