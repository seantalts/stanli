data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  vector[N] offset_v;
  vector<lower=0>[N] w;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  vector[N] eta = alpha + X * beta + offset_v;
  for (i in 1 : N) {
    target += w[i] * bernoulli_logit_lpmf(y[i] | eta[i]);
  }
  alpha ~ normal(0, 2);
  beta ~ std_normal();
}
