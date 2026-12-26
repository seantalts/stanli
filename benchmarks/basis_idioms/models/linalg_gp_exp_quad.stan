data {
  int<lower=1> n;
  array[n] real x;
  vector[n] y;
}
parameters {
  real<lower=0> alpha;
  real<lower=0> rho;
  real<lower=0> sigma;
}
model {
  matrix[n, n] K = gp_exp_quad_cov(x, alpha, rho);
  matrix[n, n] L = cholesky_decompose(add_diag(K, square(sigma) + 1e-6));
  y ~ multi_normal_cholesky(rep_vector(0.0, n), L);
  alpha ~ lognormal(0, 0.5);
  rho ~ lognormal(0, 0.5);
  sigma ~ exponential(1);
}
