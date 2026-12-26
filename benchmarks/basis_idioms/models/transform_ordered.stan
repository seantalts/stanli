data {
  int<lower=2> K;
  vector[K] y;
}
parameters {
  ordered[K] mu;
  real<lower=0> sigma;
}
model {
  y ~ normal(mu, sigma);
  mu ~ normal(0, 2);
  sigma ~ exponential(1);
}
