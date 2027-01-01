// Remaining solver (ode_ckrk_tol), GP (gp_dot_prod_cov), matrix/multivariate
// Cholesky distributions (wishart_cholesky, inv_wishart_cholesky,
// multi_student_t_cholesky, lkj_cov), and scalar distributions
// (beta_neg_binomial, loglogistic, scaled_inv_chi_square).
functions {
  vector decay_rhs(real t, vector y, real k1, real k2) {
    return [-k1 * y[1], k1 * y[1] - k2 * y[2]]';
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  array[T] vector[2] y_ode;
  int<lower=2> D;
  array[D] vector[2] x_gp;
  vector[D] y_mt;
  int<lower=1> N_d;
  array[N_d] int<lower=0> y_bnb;
  array[N_d] real<lower=0> y_pos;
}
parameters {
  real<lower=0.05, upper=3.0> k1;
  real<lower=0.05, upper=3.0> k2;
  real<lower=0.1, upper=2.0> sigma_ode;
  real<lower=0.1, upper=3.0> sigma_gp;
  cholesky_factor_cov[D] L_w;
  cholesky_factor_cov[D] L_iw;
  cholesky_factor_corr[D] L_corr;
  cov_matrix[D] S_lkj;
  vector[D] mu_mt;
  real<lower=3.5, upper=12.0> nu_mt;
  real<lower=1.0, upper=8.0> r_bnb;
  real<lower=1.5, upper=8.0> a_bnb;
  real<lower=1.5, upper=8.0> b_bnb;
  real<lower=0.2, upper=4.0> alpha_ll;
  real<lower=1.5, upper=6.0> beta_ll;
  real<lower=2.5, upper=10.0> nu_sics;
  real<lower=0.3, upper=3.0> tau_sics;
}
model {
  // Cash-Karp ODE solver.
  array[T] vector[2] sol = ode_ckrk_tol(decay_rhs, [2.0, 0.2]', 0.0, ts,
                                        1e-8, 1e-8, 10000, k1, k2);
  for (t in 1:T) {
    y_ode[t] ~ normal(sol[t], sigma_ode);
  }
  k1 ~ lognormal(-0.5, 0.4);
  k2 ~ lognormal(-0.8, 0.4);
  sigma_ode ~ lognormal(-1.0, 0.4);

  // Dot-product GP covariance.
  matrix[D, D] K_dp = add_diag(gp_dot_prod_cov(x_gp, sigma_gp), 0.5);
  sigma_gp ~ lognormal(0.0, 0.4);

  // Multivariate Cholesky distributions & LKJ covariance prior.
  matrix[D, D] L_base = diag_pre_multiply(rep_vector(1.2, D),
                                          identity_matrix(D));
  L_w ~ wishart_cholesky(D + 4.0, L_base);
  L_iw ~ inv_wishart_cholesky(D + 5.0, L_base);
  S_lkj ~ lkj_cov(rep_vector(0.0, D), rep_vector(0.8, D), 2.0);
  y_mt ~ multi_student_t_cholesky(nu_mt, mu_mt, L_w);
  target += -0.05 * sum(diagonal(K_dp));
  mu_mt ~ std_normal();
  nu_mt ~ gamma(4, 0.6);
  L_corr ~ lkj_corr_cholesky(2.0);

  // Discrete & continuous scalar distributions.
  y_bnb ~ beta_neg_binomial(r_bnb, a_bnb, b_bnb);
  y_pos ~ loglogistic(alpha_ll, beta_ll);
  y_pos ~ scaled_inv_chi_square(nu_sics, tau_sics);
  r_bnb ~ gamma(3, 1);
  a_bnb ~ gamma(3, 1);
  b_bnb ~ gamma(3, 1);
  alpha_ll ~ lognormal(0.0, 0.4);
  beta_ll ~ lognormal(1.0, 0.3);
  nu_sics ~ gamma(4, 0.7);
  tau_sics ~ lognormal(0.0, 0.4);
}
