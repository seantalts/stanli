// Actuarial collective-risk frequency-severity model: deductible-truncated
// neg_binomial_2_lccdf counts paired with right-censored pareto_type_2
// claim severities.
data {
  int<lower=1> N_pol;
  int<lower=1> P;
  matrix[N_pol, P] X_pol;
  array[N_pol] int<lower=0> d_trunc;
  array[N_pol] int<lower=1> k_cnt;

  int<lower=1> N_sev;
  matrix[N_sev, P] X_sev;
  vector<lower=0>[N_sev] y_obs;
  array[N_sev] int<lower=0, upper=1> is_cens;
}
parameters {
  real a_freq;
  vector[P] beta_freq;
  real<lower=0> phi;
  real a_sev;
  vector[P] beta_sev;
  real<lower=0> alpha;
}
model {
  a_freq ~ normal(1, 1);
  beta_freq ~ normal(0, 1);
  phi ~ gamma(2, 0.5);
  a_sev ~ normal(1, 1);
  beta_sev ~ normal(0, 1);
  alpha ~ gamma(2, 0.5);

  vector[N_pol] log_mu = a_freq + X_pol * beta_freq;
  vector[N_pol] mu = exp(log_mu);
  for (n in 1:N_pol) {
    target += neg_binomial_2_lpmf(k_cnt[n] | mu[n], phi)
              - neg_binomial_2_lccdf(d_trunc[n] | mu[n], phi);
  }

  vector[N_sev] lam = exp(a_sev + X_sev * beta_sev);
  for (m in 1:N_sev) {
    if (is_cens[m] == 1) {
      target += pareto_type_2_lccdf(y_obs[m] | 0.0, lam[m], alpha);
    } else {
      target += pareto_type_2_lpdf(y_obs[m] | 0.0, lam[m], alpha);
    }
  }
}
