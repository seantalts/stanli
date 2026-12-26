data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
}
parameters {
  real hu_alpha;
  vector[K] hu_beta;
  real mu_alpha;
  vector[K] mu_beta;
}
model {
  vector[N] logit_hu = hu_alpha + X * hu_beta;
  vector[N] log_mu = mu_alpha + X * mu_beta;
  for (i in 1 : N) {
    if (y[i] == 0) {
      target += bernoulli_logit_lpmf(1 | logit_hu[i]);
    } else {
      target += bernoulli_logit_lpmf(0 | logit_hu[i])
                + poisson_log_lpmf(y[i] | log_mu[i])
                - log1m_exp(-exp(log_mu[i]));
    }
  }
  hu_alpha ~ normal(0, 2);
  hu_beta ~ std_normal();
  mu_alpha ~ normal(0, 2);
  mu_beta ~ std_normal();
}
