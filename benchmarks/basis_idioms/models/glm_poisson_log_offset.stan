data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] offset_v;
  array[N] int<lower=0> y;
}
parameters {
  real alpha;
  vector[K] beta;
}
model {
  y ~ poisson_log(alpha + X * beta + offset_v);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
}
