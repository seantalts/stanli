data {
  int<lower=1> N;
  real lo;
  real<lower=lo> hi;
  vector[N] y;
}
parameters {
  vector<lower=lo, upper=hi>[N] theta;
  real<lower=0> sigma;
}
model {
  y ~ normal(theta, sigma);
  sigma ~ exponential(1);
}
