// optimize with and without the Jacobian, with modes known in closed form.
// Without it (CmdStan's jacobian = 0), the optimum is the mode of the density
// of the constrained values: sigma = (3 - 1) / 2 = 1 and o = (-1, 1), where
// lp = 2 log(1) - 2 * 1 = -2. With it, log(sigma) and log(o[2] - o[1]) join
// the density: sigma = 3 / 2 and o = (-a, a) with 2a^2 - 2a - 1 = 0, so
// a = (1 + sqrt(3)) / 2.
parameters {
  real<lower=0> sigma;
  ordered[2] o;
}
model {
  sigma ~ gamma(3, 2);
  o[1] ~ normal(-1, 1);
  o[2] ~ normal(1, 1);
}
