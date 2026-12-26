data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> g1;
  array[N] int<lower=1, upper=G> g2;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> tau1;
  real<lower=0> tau2;
  vector[G] z1;
  vector[G] z2;
}
model {
  vector[G] r1 = tau1 * z1;
  vector[G] r2 = tau2 * z2;
  y ~ bernoulli_logit(alpha + beta * x + r1[g1] + r2[g2]);
  alpha ~ normal(0, 2);
  beta ~ std_normal();
  tau1 ~ exponential(1);
  tau2 ~ exponential(1);
  z1 ~ std_normal();
  z2 ~ std_normal();
}
