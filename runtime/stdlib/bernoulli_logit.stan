// bernoulli_logit_lpmf(y | alpha), for tools/stdlib_emit/gen_stdlib.py, which
// documents what each function name means. The arguments are in
// optable.hpp (STANLI_STDLIB_DENSITY_ARGS).
functions {
  void bernoulli_logit_check1(int y, int idx) {
    if (y < 0 || y > 1) {
      if (idx > 0)
        reject("bernoulli_logit_lpmf: n[", idx, "] is ", y,
               ", but must be in the interval [0, 1]");
      reject("bernoulli_logit_lpmf: n is ", y, ", but must be in the interval [0, 1]");
    }
  }
  void bernoulli_logit_check2(real alpha, int idx) {
    if (is_nan(alpha)) {
      if (idx > 0)
        reject("bernoulli_logit_lpmf: Logit transformed probability parameter[", idx, "] is ",
               alpha, ", but must be not nan!");
      reject("bernoulli_logit_lpmf: Logit transformed probability parameter is ", alpha,
             ", but must be not nan!");
    }
  }
  real bernoulli_logit_t1(real y, real alpha) {
    // log(inv_logit(z)) = min(z, 0) - log1p(exp(-|z|)): one exp and one log1p,
    // exact for all z including |z| > 20 and +-inf without overflow.
    real z = (2.0 * y - 1.0) * alpha;
    real neg_z = -z;
    real neg_abs_z = z < 0.0 ? z : neg_z;
    real base = z < 0.0 ? z : 0.0;
    return base - log1p(exp(neg_abs_z));
  }
}
