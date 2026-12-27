data {
  int<lower=1> T;
  vector[T] y;
}
parameters {
  real x0;
  vector[T - 1] innov;
  real<lower=0> sigma_state;
  real<lower=0> sigma_obs;
}
model {
  vector[T] x;
  x[1] = x0;
  for (t in 2 : T) {
    x[t] = x[t - 1] + sigma_state * innov[t - 1];
  }
  y ~ normal(x, sigma_obs);
  x0 ~ std_normal();
  innov ~ std_normal();
  sigma_state ~ exponential(1);
  sigma_obs ~ exponential(1);
}
