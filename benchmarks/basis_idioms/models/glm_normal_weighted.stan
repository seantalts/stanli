data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  vector<lower=0>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] mu = alpha + X * beta;
  for (i in 1 : N) {
    target += w[i] * normal_lpdf(y[i] | mu[i], sigma);
  }
  alpha ~ normal(0, 2);
  beta ~ std_normal();
  sigma ~ exponential(1);
}
