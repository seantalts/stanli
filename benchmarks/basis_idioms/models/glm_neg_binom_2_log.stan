data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> phi;
}
model {
  y ~ neg_binomial_2_log_glm(X, alpha, beta, phi);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
  phi ~ exponential(1);
}
