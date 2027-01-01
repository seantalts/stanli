// Combined DAE kinetics (3-state Robertson-style system via dae_tol) and
// nonlinear equilibrium steady-state solves via both solve_newton_tol
// (competitive ligand binding) and solve_powell_tol (receptor occupancy).
functions {
  vector robertson_res(real t, vector yy, vector yp, vector k) {
    vector[3] res;
    res[1] = yp[1] + k[1] * yy[1] - k[2] * yy[2] * yy[3];
    res[2] = yp[2] - k[1] * yy[1] + k[2] * yy[2] * yy[3] + k[3] * square(yy[2]);
    res[3] = yy[1] + yy[2] + yy[3] - 1.0;
    return res;
  }

  vector binding_sys(vector z, real kd1, real kd2, real l_tot, real c_tot,
                     real r_tot) {
    real lf = exp(z[1]);
    real cf = exp(z[2]);
    real rf = exp(z[3]);
    real lr = lf * rf / kd1;
    real cr = cf * rf / kd2;
    vector[3] f;
    f[1] = lf + lr - l_tot;
    f[2] = cf + cr - c_tot;
    f[3] = rf + lr + cr - r_tot;
    return f;
  }

  vector pk_ss_sys(vector z, real kd, real r_syn, real k_deg, real k_int,
                   real dose_rate) {
    real c_f = exp(z[1]);
    real r_f = exp(z[2]);
    real rc = exp(z[3]);
    vector[3] f;
    f[1] = dose_rate - c_f - k_int * rc;
    f[2] = r_syn - k_deg * r_f - (c_f * r_f / kd - rc);
    f[3] = c_f * r_f / kd - rc - k_int * rc;
    return f;
  }
}
data {
  int<lower=1> T_dae;
  array[T_dae] real<lower=0> ts_dae;
  vector[3] k_ref;
  vector<lower=0>[T_dae] y1_obs;
  vector<lower=0>[T_dae] y2_obs;
  int<lower=1> N_bind;
  vector<lower=0>[N_bind] l_tot;
  vector<lower=0>[N_bind] c_tot;
  vector<lower=0>[N_bind] bound_obs;
  int<lower=1> N_ss;
  vector<lower=0>[N_ss] dose_rate;
  vector<lower=0>[N_ss] c_free_obs;
  vector<lower=0>[N_ss] r_tot_obs;
}
parameters {
  vector<lower=-1.5, upper=1.5>[3] log_k_rel;
  real<lower=0.01, upper=1.0> sigma_dae;
  real<lower=0.1, upper=8.0> kd1;
  real<lower=0.1, upper=8.0> kd2;
  real<lower=0.3, upper=10.0> r_tot;
  real<lower=0.01, upper=1.0> sigma_bind;
  real<lower=0.1, upper=8.0> kd_ss;
  real<lower=0.2, upper=8.0> r_syn;
  real<lower=0.1, upper=5.0> k_deg;
  real<lower=0.1, upper=5.0> k_int;
  real<lower=0.01, upper=1.0> sigma_ss;
}
model {
  log_k_rel ~ normal(0, 0.3);
  sigma_dae ~ gamma(3, 40);
  target += lognormal_lpdf(kd1 | 0, 0.5);
  target += lognormal_lpdf(kd2 | 0.5, 0.5);
  target += lognormal_lpdf(r_tot | 1.0, 0.4);
  sigma_bind ~ gamma(3, 30);
  target += lognormal_lpdf(kd_ss | 0, 0.5);
  target += lognormal_lpdf(r_syn | 0.5, 0.4);
  target += lognormal_lpdf(k_deg | -0.5, 0.4);
  target += lognormal_lpdf(k_int | -0.7, 0.4);
  sigma_ss ~ gamma(3, 30);

  vector[3] k = k_ref .* exp(log_k_rel);
  vector[3] yy0 = [1.0, 0.0, 0.0]';
  vector[3] yp0 = [-k[1], k[1], 0.0]';
  array[T_dae] vector[3] sol = dae_tol(robertson_res, yy0, yp0, 0.0, ts_dae,
                                       1e-12, 1e-12, 10000, k);
  for (t in 1:T_dae) {
    y1_obs[t] ~ normal(sol[t, 1], sigma_dae);
    y2_obs[t] ~ normal(sol[t, 2], sigma_dae);
  }

  for (i in 1:N_bind) {
    vector[3] z0 = [log(0.5 * l_tot[i]), log(0.5 * c_tot[i]),
                    log(0.5 * r_tot)]';
    vector[3] z_star = solve_newton_tol(binding_sys, z0, 1e-13, 1e-13, 1000,
                                        kd1, kd2, l_tot[i], c_tot[i], r_tot);
    real lr = exp(z_star[1] + z_star[3]) / kd1;
    target += lognormal_lpdf(bound_obs[i] | log(lr), sigma_bind);
  }

  for (j in 1:N_ss) {
    vector[3] z0 = [log(0.5 * dose_rate[j]), log(r_syn / k_deg),
                    log(0.2 * dose_rate[j])]';
    vector[3] z_star = solve_powell_tol(pk_ss_sys, z0, 1e-13, 1e-13, 1000,
                                        kd_ss, r_syn, k_deg, k_int,
                                        dose_rate[j]);
    real c_f = exp(z_star[1]);
    real r_t = exp(z_star[2]) + exp(z_star[3]);
    target += lognormal_lpdf(c_free_obs[j] | log(c_f), sigma_ss);
    target += lognormal_lpdf(r_tot_obs[j] | log(r_t), sigma_ss);
  }
}
