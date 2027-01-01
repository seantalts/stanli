// Generic custom-UDF laplace_marginal_tol (hessian_block_size = 2) for a
// spatial logistic-multinomial-normal model paired with a 5-D ARD
// gp_matern52_cov covariance UDF. The likelihood UDF uses only elementary ops
// and log_sum_exp so nested tangent IR compiles cleanly.
functions {
  real lmn_ll(vector theta, array[] int y_flat, vector mu_cat, int N, int K) {
    real lp = 0.0;
    int km1 = K - 1;
    for (n in 1:N) {
      int base = (n - 1) * km1;
      int ybase = (n - 1) * K;
      vector[K] eta;
      for (c in 1:km1) {
        eta[c] = mu_cat[c] + theta[base + c];
      }
      eta[K] = 0.0;
      real lse = log_sum_exp(eta);
      for (c in 1:K) {
        lp += y_flat[ybase + c] * (eta[c] - lse);
      }
    }
    return lp;
  }

  matrix K_lmn(array[] vector x, real alpha, array[] real rho, real r_cat,
               int K) {
    int N = size(x);
    int km1 = K - 1;
    matrix[N, N] K_sp = gp_matern52_cov(x, alpha, rho)
                        + diag_matrix(rep_vector(0.1, N));
    matrix[N * km1, N * km1] K_full;
    matrix[km1, km1] C_cat;
    C_cat[1, 1] = 1.0;
    C_cat[1, 2] = r_cat;
    C_cat[2, 1] = r_cat;
    C_cat[2, 2] = 1.0;
    for (i in 1:N) {
      for (j in 1:N) {
        real kij = K_sp[i, j];
        int ri = (i - 1) * km1;
        int rj = (j - 1) * km1;
        for (a in 1:km1) {
          for (b in 1:km1) {
            K_full[ri + a, rj + b] = kij * C_cat[a, b];
          }
        }
      }
    }
    return K_full;
  }
}
data {
  int<lower=1> N;
  int<lower=3, upper=3> K;
  int<lower=1> D;
  array[N * K] int<lower=0> y_flat;
  array[N] vector[D] x;
}
parameters {
  real<lower=0.2, upper=3.0> alpha;
  array[D] real<lower=0.2, upper=3.0> rho;
  real<lower=-0.7, upper=0.7> r_cat;
  vector[K - 1] mu_cat;
}
model {
  alpha ~ normal(0.8, 0.5);
  rho ~ gamma(4, 3);
  r_cat ~ normal(0, 0.3);
  mu_cat ~ normal(0, 1);
  target += laplace_marginal_tol(
      lmn_ll, (y_flat, mu_cat, N, K), 2, K_lmn, (x, alpha, rho, r_cat, K),
      (rep_vector(0.0, N * (K - 1)), 1e-12, 500, 1, 50, 1));
}
