data {
  int<lower=1> n;
  vector[n] y;
  matrix[n, n] S;
}
parameters {
  vector[n] mu;
  real<lower=0> scale;
}
model {
  matrix[n, n] Sigma = square(scale) * S;
  y ~ multi_normal(mu, Sigma);
  mu ~ std_normal();
  scale ~ lognormal(0, 0.5);
}
