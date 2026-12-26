data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> group;
  vector[N] x;
  vector[N] y;
}
parameters {
  vector[2] mu;
  vector<lower=0>[2] tau;
  cholesky_factor_corr[2] L_Omega;
  matrix[2, G] z;
  real<lower=0> sigma;
}
model {
  matrix[G, 2] eff = (diag_pre_multiply(tau, L_Omega) * z)';
  vector[N] eta = (mu[1] + eff[group, 1]) + (mu[2] + eff[group, 2]) .* x;
  y ~ normal(eta, sigma);
  mu ~ std_normal();
  tau ~ exponential(1);
  L_Omega ~ lkj_corr_cholesky(2);
  to_vector(z) ~ std_normal();
  sigma ~ exponential(1);
}
