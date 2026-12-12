// Compiling log_prob again without the Jacobian must give transformed data
// the same draw. For s ~ lognormal(mu, 1), the optimum without the Jacobian
// is exp(mu - 1), and with it exp(mu).
transformed data {
  real mu = normal_rng(0, 1);
}
parameters {
  real<lower=0> s;
}
model {
  s ~ lognormal(mu, 1);
}
generated quantities {
  real mu_draw = mu;
}
