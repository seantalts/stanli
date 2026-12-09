// The rating scale model of rating_scale_glm_loop.stan with its linear
// predictor vectorized by hand: each trip reads q[n]. The trips' rows take
// the same categorical_logit_glm rewrite.
data {
  int<lower=1> I;
  int<lower=1> J;
  int<lower=1> N;
  array[N] int<lower=1, upper=I> ii;
  array[N] int<lower=1, upper=J> jj;
  array[N] int<lower=0> y;
}
transformed data {
  int m = max(y);
}
parameters {
  vector<lower=0>[I] alpha;
  vector[I] beta;
  vector[m] kappa;
  vector[J] theta;
}
model {
  vector[N] q = theta[jj] .* alpha[ii] - beta[ii];
  alpha ~ lognormal(1, 1);
  beta ~ normal(0, 3);
  kappa ~ normal(0, 3);
  theta ~ normal(0, 1);
  for (n in 1 : N) {
    target += categorical_logit_lpmf(y[n] + 1 | cumulative_sum(append_row(0, q[n] - kappa)));
  }
}
