// Population PK one-compartment oral absorption with Michaelis-Menten
// elimination solved per subject via ode_adams_tol inside reduce_sum,
// exercising parameter-packed RHS arguments and ODE reduce_sum cost accounting.
functions {
  vector pk_mm_rhs(real t, vector y, real ka, real vmax, real km, real vol) {
    real a_gut = y[1];
    real a_cent = y[2];
    real conc = a_cent / vol;
    real elim = vmax * conc / (km + conc);
    vector[3] dydt;
    dydt[1] = -ka * a_gut;
    dydt[2] = ka * a_gut - elim;
    dydt[3] = conc;
    return dydt;
  }

  real pk_partial_sum(array[] int slice_ids, int start, int end,
                      vector obs_conc, array[] real obs_time,
                      array[] int s_start, array[] int s_len,
                      array[] real dose, vector wt, vector ka, vector vmax,
                      vector vol, real km, real sigma) {
    real lp = 0.0;
    for (k in 1:size(slice_ids)) {
      int s = slice_ids[k];
      int off = s_start[s];
      int len = s_len[s];
      array[len] real ts = obs_time[off:(off + len - 1)];
      vector[3] y0 = [dose[s], 0.0, 0.0]';
      array[len] vector[3] sol = ode_adams_tol(
          pk_mm_rhs, y0, 0.0, ts, 1e-10, 1e-10, 10000, ka[s], vmax[s], km,
          vol[s]);
      for (j in 1:len) {
        real c_hat = sol[j, 2] / vol[s];
        lp += lognormal_lpdf(obs_conc[off + j - 1] | log(c_hat), sigma);
      }
    }
    return lp;
  }
}
data {
  int<lower=1> N_subj;
  int<lower=1> N_obs;
  array[N_subj] int<lower=1, upper=N_subj> subj_ids;
  array[N_subj] int<lower=1, upper=N_obs> s_start;
  array[N_subj] int<lower=1, upper=N_obs> s_len;
  array[N_obs] real<lower=0> obs_time;
  vector<lower=0>[N_obs] obs_conc;
  array[N_subj] real<lower=0> dose;
  vector[N_subj] wt;
}
parameters {
  vector[3] mu_log;
  vector<lower=0>[3] tau_subj;
  cholesky_factor_corr[3] L_subj;
  matrix[3, N_subj] z_subj;
  real beta_wt_v;
  real<lower=0.1> km;
  real<lower=0.02> sigma;
}
model {
  mu_log[1] ~ normal(0.0, 0.5);
  mu_log[2] ~ normal(1.2, 0.5);
  mu_log[3] ~ normal(1.5, 0.5);
  tau_subj ~ exponential(3);
  L_subj ~ lkj_corr_cholesky(2);
  to_vector(z_subj) ~ std_normal();
  beta_wt_v ~ normal(0.5, 0.3);
  target += lognormal_lpdf(km | 0.5, 0.5);
  sigma ~ gamma(3, 15);

  matrix[3, N_subj] eff = diag_pre_multiply(tau_subj, L_subj) * z_subj;
  vector[N_subj] ka = exp(mu_log[1] + eff[1]');
  vector[N_subj] vmax = exp(mu_log[2] + eff[2]');
  vector[N_subj] vol = exp(mu_log[3] + eff[3]' + beta_wt_v * wt);

  target += reduce_sum(pk_partial_sum, subj_ids, 2, obs_conc, obs_time,
                       s_start, s_len, dose, wt, ka, vmax, vol, km, sigma);
}
