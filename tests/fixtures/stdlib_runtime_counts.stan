// Counts that are known only as the program runs, in the stdlib's
// multinomial, multinomial_logit and dirichlet_multinomial
// (test_stdlib_matrix): the rows of Y, which the rolled loop reads one at a
// time, and draws of multinomial_rng, one of them with no trials.
data {
  int<lower=1> N;
  int<lower=1> K;
  array[N, K] int<lower=0> Y;
}
parameters {
  vector[K] beta;
  vector[K] log_alpha;
}
model {
  vector[K] theta = softmax(beta);
  vector[K] alpha = exp(log_alpha);
  for (n in 1:N) {
    target += multinomial_lpmf(Y[n] | theta);
    target += multinomial_logit_lpmf(Y[n] | beta);
    target += dirichlet_multinomial_lpmf(Y[n] | alpha);
    Y[n] ~ multinomial(theta);
    Y[n] ~ multinomial_logit(beta);
    Y[n] ~ dirichlet_multinomial(alpha);
  }
}
generated quantities {
  array[K] int y_rep = multinomial_rng(softmax(beta), 4);
  array[K] int z_rep = multinomial_rng(softmax(beta), 0);
  real y_mn = multinomial_lpmf(y_rep | softmax(beta));
  real y_ml = multinomial_logit_lpmf(y_rep | beta);
  real y_dm = dirichlet_multinomial_lpmf(y_rep | exp(log_alpha));
  real z_mn = multinomial_lpmf(z_rep | softmax(beta));
  real z_ml = multinomial_logit_lpmf(z_rep | beta);
  real z_dm = dirichlet_multinomial_lpmf(z_rep | exp(log_alpha));
}
