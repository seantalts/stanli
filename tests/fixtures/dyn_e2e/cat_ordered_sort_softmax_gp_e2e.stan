data {
  int<lower=2> K;
  int<lower=1> N;
  array[N] int<lower=1, upper=K> y_cat;
  array[N] int<lower=1, upper=K> y_ord;
  array[N] real x;
  real<lower=0> rho_tiny;
}
parameters {
  vector[K] beta;
  real alpha;
  real b;
  ordered[K - 1] c;
  real<lower=0> sigma;
}
model {
  beta ~ std_normal();
  alpha ~ std_normal();
  b ~ std_normal();
  c ~ std_normal();
  sigma ~ std_normal();
  target += categorical_logit_lpmf(y_cat | beta);
  target += ordered_logistic_lpmf(y_ord | alpha + b * to_vector(x), c);
  target += normal_lpdf(sort_asc(beta) | 0, 1);
  target += normal_lpdf(sort_desc(beta) | 0, 1);
  target += dot_self(softmax(beta)) + sum(log_softmax(beta));
  target += sum(gp_exp_quad_cov(x, sigma, rho_tiny));
}
generated quantities {
  vector[K] p = softmax(beta);
  vector[K] lp_sm = log_softmax(beta);
  vector[K] asc_out = sort_asc(beta);
  vector[K] desc_out = sort_desc(beta);
  matrix[N, N] K_under = gp_exp_quad_cov(x, sigma, rho_tiny);
}
