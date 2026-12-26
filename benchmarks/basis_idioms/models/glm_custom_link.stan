data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  vector[N] p = inv_cloglog(alpha + X * beta);
  y ~ bernoulli(p);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
}
