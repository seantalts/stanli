// Multi-sensor seasonal GP (gp_exponential_cov + gp_periodic_cov +
// multi_gp_cholesky) combined with a tuple-returning UDF, reduce_sum_static
// with >6 shared active arguments, and a function returning vector log_lik.
functions {
  tuple(real, real) site_contrib(real y, real eta, real sigma, real shift) {
    real r = (y - (eta + shift)) / sigma;
    real lp = -0.5 * square(r) - log(sigma);
    return (lp, r);
  }

  real sensor_partial_sum(array[] int slice_ids, int start, int end,
                          vector y_flat, int T, matrix eta_mat, vector sigma,
                          vector bias_a, vector bias_b, real g_scale,
                          real g_shift, real g_mix, vector sens_w) {
    real acc = 0.0;
    for (k in 1:size(slice_ids)) {
      int s = slice_ids[k];
      int off = (s - 1) * T;
      real sw = sens_w[s];
      real sh = bias_a[s] + bias_b[s] + g_shift;
      for (t in 1:T) {
        real lin = g_scale * eta_mat[s, t] + g_mix * sw;
        tuple(real, real) res = site_contrib(y_flat[off + t], lin, sigma[s], sh);
        acc += res.1;
      }
    }
    return acc;
  }

  vector compute_log_lik(vector y_flat, int S, int T, matrix eta_mat,
                         vector sigma, vector bias_a, vector bias_b,
                         real g_scale, real g_shift, real g_mix,
                         vector sens_w) {
    vector[S] log_lik;
    for (s in 1:S) {
      int off = (s - 1) * T;
      real lp_s = 0.0;
      real sh = bias_a[s] + bias_b[s] + g_shift;
      real sw = sens_w[s];
      for (t in 1:T) {
        real lin = g_scale * eta_mat[s, t] + g_mix * sw;
        tuple(real, real) res = site_contrib(y_flat[off + t], lin, sigma[s], sh);
        lp_s += res.1;
      }
      log_lik[s] = lp_s;
    }
    return log_lik;
  }
}
data {
  int<lower=1> S;
  int<lower=1> T;
  array[T] real t_grid;
  array[S] int<lower=1, upper=S> sensor_ids;
  matrix[S, T] f_obs;
  vector[S * T] y_flat;
  matrix[S, T] x_cov;
}
parameters {
  real<lower=0.1, upper=3.0> alpha_tr;
  real<lower=0.2, upper=5.0> rho_tr;
  real<lower=0.1, upper=3.0> alpha_seas;
  real<lower=0.2, upper=5.0> rho_seas;
  real<lower=0.8, upper=1.2> period_seas;
  vector<lower=0.05>[S] w_gp;
  vector<lower=0.05>[S] sigma;
  vector[S] bias_a;
  vector[S] bias_b;
  vector[S] sens_w;
  real g_scale;
  real g_shift;
  real g_mix;
}
model {
  alpha_tr ~ normal(0.6, 0.4);
  rho_tr ~ gamma(3, 2);
  alpha_seas ~ normal(0.5, 0.4);
  rho_seas ~ gamma(3, 2);
  period_seas ~ normal(1.0, 0.05);
  w_gp ~ gamma(2, 2);
  sigma ~ gamma(2, 2);
  bias_a ~ normal(0, 0.5);
  bias_b ~ normal(0, 0.5);
  sens_w ~ normal(0, 0.5);
  g_scale ~ normal(1.0, 0.5);
  g_shift ~ normal(0, 0.5);
  g_mix ~ normal(0, 0.5);

  matrix[T, T] K_cov = gp_exponential_cov(t_grid, alpha_tr, rho_tr)
                       + gp_periodic_cov(t_grid, alpha_seas, rho_seas,
                                         period_seas)
                       + diag_matrix(rep_vector(0.05, T));
  matrix[T, T] L_cov = cholesky_decompose(K_cov);
  f_obs ~ multi_gp_cholesky(L_cov, w_gp);

  target += 0.5 * reduce_sum_static(sensor_partial_sum, sensor_ids, 2, y_flat,
                                    T, x_cov, sigma, bias_a, bias_b, g_scale,
                                    g_shift, g_mix, sens_w);
  vector[S] ll = compute_log_lik(y_flat, S, T, x_cov, sigma, bias_a, bias_b,
                                 g_scale, g_shift, g_mix, sens_w);
  target += 0.5 * sum(ll);
}
