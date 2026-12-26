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
  y ~ bernoulli_logit_glm(X, alpha, beta);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
}
