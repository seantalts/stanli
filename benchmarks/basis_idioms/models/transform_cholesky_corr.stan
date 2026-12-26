data {
  int<lower=2> K;
  int<lower=1> G;
  array[G] vector[K] y;
}
parameters {
  cholesky_factor_corr[K] L_Omega;
}
model {
  for (g in 1 : G) {
    y[g] ~ multi_normal_cholesky(rep_vector(0.0, K), L_Omega);
  }
  L_Omega ~ lkj_corr_cholesky(2.0);
}
