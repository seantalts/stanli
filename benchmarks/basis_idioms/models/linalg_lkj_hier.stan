data {
  int<lower=1> G;
  int<lower=2> K;
  array[G] vector[K] y;
}
parameters {
  vector[K] mu;
  vector<lower=0>[K] tau;
  cholesky_factor_corr[K] L_Omega;
}
model {
  matrix[K, K] L = diag_pre_multiply(tau, L_Omega);
  for (g in 1 : G) {
    y[g] ~ multi_normal_cholesky(mu, L);
  }
  mu ~ std_normal();
  tau ~ exponential(1);
  L_Omega ~ lkj_corr_cholesky(2.0);
}
