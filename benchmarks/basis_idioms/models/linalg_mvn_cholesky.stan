data {
  int<lower=1> n;
  vector[n] y;
  cholesky_factor_cov[n] L_S;
}
parameters {
  vector[n] mu;
  real<lower=0> scale;
}
model {
  matrix[n, n] L = scale * L_S;
  y ~ multi_normal_cholesky(mu, L);
  mu ~ std_normal();
  scale ~ lognormal(0, 0.5);
}
