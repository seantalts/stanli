// 1D spatial Poisson Gaussian process integrated via
// laplace_marginal_tol_poisson_log_lpmf with a custom GP covariance UDF.
functions {
  matrix K_fun(array[] real x, real alpha, real rho) {
    return gp_exp_quad_cov(x, alpha, rho)
           + diag_matrix(rep_vector(5e-2, size(x)));
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0> y;
  array[N] int<lower=1, upper=N> y_idx;
  array[N] real x;
}
parameters {
  real<lower=0.05, upper=3.0> alpha;
  real<lower=0.1, upper=3.0> rho;
  real mu;
}
model {
  alpha ~ normal(0, 1.0);
  rho ~ gamma(3, 3);
  mu ~ normal(0.5, 1.0);
  target += laplace_marginal_tol_poisson_log_lpmf(
      y | y_idx, rep_vector(mu, N), 1, K_fun, (x, alpha, rho),
      (rep_vector(0.5, N), 1e-12, 500, 2, 50, 1));
}
