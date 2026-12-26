data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=0, upper=1> theta;
  ordered[2] mu;
  vector<lower=0>[2] sigma;
}
model {
  for (i in 1 : N) {
    target += log_mix(theta,
                      normal_lpdf(y[i] | mu[1], sigma[1]),
                      normal_lpdf(y[i] | mu[2], sigma[2]));
  }
  theta ~ beta(2, 2);
  mu ~ normal(0, 2);
  sigma ~ exponential(1);
}
