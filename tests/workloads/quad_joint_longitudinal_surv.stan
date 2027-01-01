// Joint longitudinal-survival model exercising repeated per-subject
// integrate_1d cumulative-hazard integrals (with k >= 1.0 so t^(k-1) is
// nonsingular at t = 0) and interval-censored gamma_lcdf reporting delays.
functions {
  real hazard_fn(real t, real xc, array[] real theta, data array[] real x_r,
                 data array[] int x_i) {
    real k = theta[1];
    real lam = theta[2];
    real lin_base = theta[3];
    real alpha_assoc = theta[4];
    real m_slope = theta[5];
    real m_t = theta[6] + m_slope * t;
    return k * lam * pow(t, k - 1.0) * exp(lin_base + alpha_assoc * m_t);
  }
}
data {
  int<lower=1> N_subj;
  int<lower=1> N_obs;
  array[N_obs] int<lower=1, upper=N_subj> subj_id;
  vector[N_obs] t_obs;
  vector[N_obs] y_bio;
  vector[N_subj] x_cov;
  vector<lower=0>[N_subj] T_surv;
  array[N_subj] int<lower=0, upper=1> event;
  // Interval-censored gamma reporting delays.
  int<lower=1> N_delay;
  vector<lower=0>[N_delay] d_lo;
  vector<lower=0>[N_delay] d_hi;
  vector<lower=0>[N_delay] d_trunc;
}
transformed data {
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real beta0;
  real beta1;
  real beta2;
  real<lower=0> sigma_y;
  cholesky_factor_corr[2] L_b;
  vector<lower=0>[2] tau_b;
  matrix[2, N_subj] z_b;
  real<lower=1.0, upper=4.0> k_weib;
  real<lower=0.02, upper=3.0> lam_weib;
  real<lower=-2.0, upper=2.0> gamma_surv;
  real<lower=-1.5, upper=1.5> alpha_assoc;
  real<lower=0.5> delay_shape;
  real<lower=0.1> delay_rate;
}
model {
  beta0 ~ normal(0, 2);
  beta1 ~ normal(0, 1);
  beta2 ~ normal(0, 1);
  sigma_y ~ exponential(1);
  L_b ~ lkj_corr_cholesky(2);
  tau_b ~ exponential(2);
  to_vector(z_b) ~ std_normal();
  k_weib ~ gamma(3, 1.5);
  lam_weib ~ exponential(2);
  gamma_surv ~ normal(0, 1);
  alpha_assoc ~ normal(0, 0.5);
  delay_shape ~ gamma(3, 1);
  delay_rate ~ gamma(2, 2);

  matrix[2, N_subj] b = diag_pre_multiply(tau_b, L_b) * z_b;

  // Longitudinal biomarker likelihood.
  vector[N_obs] mu_y;
  for (n in 1:N_obs) {
    int s = subj_id[n];
    mu_y[n] = (beta0 + b[1, s]) + (beta1 + b[2, s]) * t_obs[n]
              + beta2 * x_cov[s];
  }
  y_bio ~ normal(mu_y, sigma_y);

  // Survival likelihood with per-subject integrate_1d cumulative hazard.
  for (s in 1:N_subj) {
    real lin_base = gamma_surv * x_cov[s];
    real m_int = beta0 + b[1, s] + beta2 * x_cov[s];
    real m_slope = beta1 + b[2, s];
    array[6] real theta_s = {k_weib, lam_weib, lin_base, alpha_assoc, m_slope,
                             m_int};
    if (event[s] == 1) {
      real m_T = m_int + m_slope * T_surv[s];
      target += log(k_weib) + log(lam_weib)
                + (k_weib - 1.0) * log(T_surv[s]) + lin_base
                + alpha_assoc * m_T;
    }
    target += -integrate_1d(hazard_fn, 0.0, T_surv[s], theta_s, x_r, x_i, 1e-10);
  }

  // Interval-censored, right-truncated gamma delay likelihood.
  for (m in 1:N_delay) {
    real lhi = gamma_lcdf(d_hi[m] | delay_shape, delay_rate);
    real ltrunc = gamma_lcdf(d_trunc[m] | delay_shape, delay_rate);
    if (d_lo[m] > 0.0) {
      real llo = gamma_lcdf(d_lo[m] | delay_shape, delay_rate);
      target += log_diff_exp(lhi, llo) - ltrunc;
    } else {
      target += lhi - ltrunc;
    }
  }
}
