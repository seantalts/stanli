// MRP poststratification binomial_logit_glm with 6,000 cells, 128 repeated
// covariate rows, and crossed centered sum-to-zero random intercepts.
data {
  int<lower=1> N;
  int<lower=1> P;
  int<lower=1> n_state;
  int<lower=1> n_age;
  int<lower=1> n_edu;
  matrix[N, P] X;
  array[N] int<lower=1, upper=n_state> state;
  array[N] int<lower=1, upper=n_age> age;
  array[N] int<lower=1, upper=n_edu> edu;
  array[N] int<lower=1, upper=n_state * n_edu> st_edu;
  array[N] int<lower=1> trials;
  array[N] int<lower=0> y;
}
parameters {
  real intercept;
  vector[P] beta;
  real<lower=0> sigma_state;
  real<lower=0> sigma_age;
  real<lower=0> sigma_edu;
  real<lower=0> sigma_se;
  sum_to_zero_vector[n_state] a_state;
  sum_to_zero_vector[n_age] a_age;
  sum_to_zero_vector[n_edu] a_edu;
  sum_to_zero_vector[n_state * n_edu] a_se;
}
model {
  intercept ~ normal(0, 1.5);
  beta ~ normal(0, 1);
  sigma_state ~ gamma(2, 5);
  sigma_age ~ gamma(2, 5);
  sigma_edu ~ gamma(2, 5);
  sigma_se ~ gamma(2, 5);
  a_state ~ normal(0, sigma_state);
  a_age ~ normal(0, sigma_age);
  a_edu ~ normal(0, sigma_edu);
  a_se ~ normal(0, sigma_se);
  // N-element normal on a sum_to_zero_vector includes one extra -log(sigma).
  target += log(sigma_state) + log(sigma_age) + log(sigma_edu) + log(sigma_se);

  vector[N] alpha_cell =
      intercept + a_state[state] + a_age[age] + a_edu[edu] + a_se[st_edu];
  y ~ binomial_logit_glm(trials, X, alpha_cell, beta);
}
