data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group;
  vector[N] x;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[G] z;
  real beta;
  real<lower=0> sigma;
}
model {
  vector[G] alpha = mu + tau * z;
  y ~ normal(alpha[group] + beta * x, sigma);
  mu ~ normal(0, 2);
  tau ~ exponential(1);
  z ~ std_normal();
  beta ~ std_normal();
  sigma ~ exponential(1);
}
