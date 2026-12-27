functions {
  vector decay_rhs(real t, vector state, real k) {
    return -k * state;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  real<lower=0> k;
  real<lower=0> sigma;
}
model {
  vector[1] y0 = [1.0]';
  array[T] vector[1] sol = ode_rk45(decay_rhs, y0, 0.0, ts, k);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][1];
  }
  y ~ normal(mu, sigma);
  k ~ lognormal(-0.5, 0.5);
  sigma ~ exponential(1);
}
