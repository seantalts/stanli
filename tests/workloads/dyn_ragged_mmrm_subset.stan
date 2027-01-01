// Longitudinal mixed-effects model for repeated measures (MMRM) with ragged
// missingness patterns, runtime-offset slicing, dynamic matrix subsetting, and
// dynamic Cholesky factorization.
data {
  int<lower=1> V;
  int<lower=1> G;
  int<lower=1> N;
  int<lower=1> M;
  array[N] int<lower=1, upper=M> start;
  array[N] int<lower=1, upper=V> len;
  array[N] int<lower=1, upper=G> arm;
  array[M] int<lower=1, upper=V> visit;
  vector[M] x_cov;
  vector[M] y;
}
parameters {
  matrix[G, V] mu_arm;
  real beta_x;
  array[G] cholesky_factor_corr[V] L_corr;
  array[G] vector<lower=0>[V] sigma_v;
}
model {
  to_vector(mu_arm) ~ normal(0, 2);
  beta_x ~ normal(0, 1);
  array[G] matrix[V, V] Sigma;
  for (g in 1:G) {
    L_corr[g] ~ lkj_corr_cholesky(2.0);
    sigma_v[g] ~ exponential(1.0);
    Sigma[g] = quad_form_diag(multiply_lower_tri_self_transpose(L_corr[g]),
                              sigma_v[g]);
  }
  for (i in 1:N) {
    int s = start[i];
    int e = s + len[i] - 1;
    array[len[i]] int idx = visit[s:e];
    matrix[len[i], len[i]] Lg = cholesky_decompose(Sigma[arm[i]][idx, idx]);
    vector[len[i]] mu = to_vector(mu_arm[arm[i], idx]) + beta_x * x_cov[s:e];
    target += multi_normal_cholesky_lpdf(y[s:e] | mu, Lg);
  }
}
