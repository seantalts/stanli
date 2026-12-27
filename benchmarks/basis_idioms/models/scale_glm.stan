data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  y ~ normal_id_glm(X, alpha, beta, sigma);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
  sigma ~ exponential(1);
}
