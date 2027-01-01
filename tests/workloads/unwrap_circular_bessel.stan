// Hierarchical circular statistics model (unwrap-style) exercising
// log_modified_bessel_first_kind and high-kappa von_mises concentrations.
data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> grp;
  vector<lower=-pi(), upper=pi()>[N] theta;
  vector[G] x_cov;
}
parameters {
  real mu0;
  real<lower=0> sigma_mu;
  vector[G] z_mu;
  real a_k;
  real b_k;
  real<lower=0> sigma_k;
  vector[G] z_k;
  real<lower=0> kappa_agree;
}
model {
  mu0 ~ normal(0.5, 1.0);
  sigma_mu ~ gamma(2, 4);
  z_mu ~ std_normal();
  a_k ~ normal(4.0, 1.0);
  b_k ~ normal(0, 1.0);
  sigma_k ~ gamma(2, 2);
  z_k ~ std_normal();
  kappa_agree ~ gamma(3, 0.05);

  vector[G] mu = mu0 + sigma_mu * z_mu;
  vector[G] kappa = exp(a_k + b_k * x_cov + sigma_k * z_k);
  for (n in 1:N) {
    int g = grp[n];
    target += von_mises_lpdf(theta[n] | mu[g], kappa[g]);
  }
  // Explicit Bessel log-normalizer agreement term across groups.
  real log_i0_agree = log_modified_bessel_first_kind(0, kappa_agree);
  for (g in 1:G) {
    real d = mu[g] - mu0;
    target += kappa_agree * cos(d) - log_i0_agree;
  }
}
