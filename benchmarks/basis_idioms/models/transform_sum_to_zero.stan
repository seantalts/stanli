data {
  int<lower=2> K;
  vector[K] y;
}
parameters {
  real mu;
  sum_to_zero_vector[K] eff;
  real<lower=0> sigma;
}
model {
  y ~ normal(mu + eff, sigma);
  mu ~ std_normal();
  eff ~ normal(0, sqrt(K * inv(K - 1.0)));
  sigma ~ exponential(1);
}
