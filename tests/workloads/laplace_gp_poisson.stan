// 1D spatial Poisson Gaussian process integrated via higher-order
// laplace_marginal_tol with custom likelihood and covariance UDFs.
functions {
  real ll_fun(vector theta, array[] int y, real mu) {
    return poisson_log_lpmf(y | theta + mu);
  }
  matrix K_fun(array[] real x, real alpha, real rho) {
    return gp_exp_quad_cov(x, alpha, rho)
           + diag_matrix(rep_vector(1e-2, size(x)));
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0> y;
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
  target += laplace_marginal_tol(
      ll_fun, (y, mu), 1, K_fun, (x, alpha, rho),
      (rep_vector(0.3, N), 1e-12, 500, 2, 50, 1));
}
