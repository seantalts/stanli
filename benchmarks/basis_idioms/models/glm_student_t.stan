data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real<lower=1> nu;
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  y ~ student_t(nu, alpha + X * beta, sigma);
  nu ~ gamma(2, 0.1);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
  sigma ~ exponential(1);
}
