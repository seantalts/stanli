// Proper CAR spatial Poisson disease mapping with explicit log_determinant_spd
// coupled with a rectangular cholesky_factor_cov[18, 4] SEM factor block and
// sum_to_zero_matrix regional factor means.
data {
  int<lower=1> R;
  matrix[R, R] D;
  matrix[R, R] W;
  array[R] int<lower=0> y_pois;
  vector[R] log_off;
  matrix[R, 2] X;
  int<lower=1> N_sem;
  int<lower=1> P_sem;
  int<lower=1> D_sem;
  array[N_sem] int<lower=1, upper=2> g_sem;
  array[N_sem] vector[P_sem] y_sem;
}
parameters {
  real alpha;
  vector[2] beta;
  real<lower=0> tau;
  real<lower=0.0, upper=0.99> rho;
  vector[R] phi;
  vector[P_sem] mu_sem;
  cholesky_factor_cov[P_sem, D_sem] L_sem;
  vector<lower=0>[P_sem] sigma_sem;
  sum_to_zero_matrix[2, D_sem] B_reg;
}
model {
  matrix[R, R] Q = tau * (D - rho * W);
  alpha ~ normal(0, 1);
  beta ~ normal(0, 1);
  tau ~ gamma(2, 1);
  rho ~ beta(2, 1.5);
  target += 0.5 * log_determinant_spd(Q) - 0.5 * quad_form(Q, phi);
  y_pois ~ poisson_log(log_off + alpha + X * beta + phi);

  mu_sem ~ normal(0, 1);
  for (d in 1:D_sem) {
    L_sem[d, d] ~ normal(0.8, 0.4);
  }
  for (p in 1:P_sem) {
    for (d in 1:min(p - 1, D_sem)) {
      L_sem[p, d] ~ normal(0, 0.5);
    }
  }
  sigma_sem ~ exponential(2);
  to_vector(B_reg) ~ normal(0, 0.5);

  matrix[P_sem, P_sem] Sigma =
      tcrossprod(L_sem) + diag_matrix(square(sigma_sem));
  matrix[P_sem, P_sem] L_Sigma = cholesky_decompose(Sigma);
  array[2] vector[P_sem] mu_g;
  for (g in 1:2) {
    mu_g[g] = mu_sem + L_sem * B_reg[g]';
  }
  for (n in 1:N_sem) {
    y_sem[n] ~ multi_normal_cholesky(mu_g[g_sem[n]], L_Sigma);
  }
}
