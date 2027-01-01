// Cognitive Signal Detection Theory model exercising owens_t and 20-point
// Gauss-Legendre quadrature paired with a 32-shard ragged map_rect panel.
functions {
  vector shard_ll(vector phi, vector theta, data array[] real x_r,
                  data array[] int x_i) {
    int ns = x_i[1];
    real lp = 0.0;
    for (i in 1:ns) {
      int base = (i - 1) * 6;
      real eta = theta[1] + phi[1] * x_r[base + 1] + phi[2] * x_r[base + 2]
                 + phi[3] * x_r[base + 3] + phi[4] * x_r[base + 4]
                 + phi[5] * x_r[base + 5] + phi[6] * x_r[base + 6]
                 + theta[2] * x_r[base + 1];
      lp += bernoulli_logit_lpmf(x_i[1 + i] | eta);
    }
    return [lp]';
  }
}
data {
  int<lower=1> N_sdt;
  array[N_sdt] int<lower=0, upper=1> stim;
  vector[N_sdt] x_sdt;
  array[N_sdt] int<lower=0, upper=1> y_sdt;
  vector[20] gl_x;
  vector[20] gl_w;

  int<lower=1> S;
  int<lower=1> max_n;
  array[S, max_n * 6] real x_r;
  array[S, 1 + max_n] int x_i;
}
parameters {
  real dprime;
  real beta_sdt;
  real crit;
  real<lower=-0.9, upper=0.9> rho_sdt;

  vector[6] phi;
  real<lower=0> sigma_re1;
  real<lower=0> sigma_re2;
  array[S] vector[2] z_theta;
}
model {
  dprime ~ normal(1.0, 1.0);
  beta_sdt ~ normal(0, 1);
  crit ~ normal(0, 1);
  rho_sdt ~ normal(0, 0.4);

  real scale_r = sqrt(1.0 + square(rho_sdt));
  real a_ow = rho_sdt / sqrt(1.0 + square(rho_sdt));
  for (n in 1:N_sdt) {
    real h = ((dprime + beta_sdt * x_sdt[n]) * stim[n] - crit) / scale_r;
    // Fixed 20-pt GL integral over [-1, 1] smoothing the decision threshold
    // combined with owens_t bivariate-normal CDF correction.
    real z_acc = 0.0;
    for (q in 1:20) {
      z_acc += gl_w[q] * exp(std_normal_lpdf(h + 0.15 * gl_x[q]));
    }
    real p_raw = Phi(h) - 2.0 * owens_t(h, a_ow) + 0.02 * z_acc;
    real p_clamped = fmin(fmax(p_raw, 1e-6), 1.0 - 1e-6);
    y_sdt[n] ~ bernoulli(p_clamped);
  }

  phi ~ normal(0, 1);
  sigma_re1 ~ exponential(2);
  sigma_re2 ~ exponential(2);
  array[S] vector[2] theta;
  for (s in 1:S) {
    z_theta[s] ~ std_normal();
    theta[s] = [sigma_re1 * z_theta[s, 1], sigma_re2 * z_theta[s, 2]]';
  }
  target += sum(map_rect(shard_ll, phi, theta, x_r, x_i));
}
