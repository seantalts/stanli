// An outlined loop with a per-trip local vector, an inner loop and
// log_sum_exp (test_parfor_loops).
data {
  int<lower=1> N;
  int<lower=1> K;
  vector[N] y;
}
parameters {
  vector[K] mu;
  real<lower=0> sigma;
  simplex[K] w;
}
model {
  mu ~ normal(0, 2);
  sigma ~ lognormal(0, 1);
  for (n in 1:N) {
    vector[K] lp;
    for (k in 1:K) lp[k] = log(w[k]) + normal_lpdf(y[n] | mu[k], sigma);
    target += log_sum_exp(lp);
  }
}
