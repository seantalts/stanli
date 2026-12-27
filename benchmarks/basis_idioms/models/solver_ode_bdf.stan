functions {
  vector two_state_rhs(real t, vector state, real k1, real k2) {
    vector[2] dy;
    dy[1] = -k1 * state[1];
    dy[2] = k1 * state[1] - k2 * state[2];
    return dy;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  real<lower=0> k1;
  real<lower=0> k2;
  real<lower=0> sigma;
}
model {
  vector[2] y0 = [1.0, 0.0]';
  array[T] vector[2] sol = ode_bdf(two_state_rhs, y0, 0.0, ts, k1, k2);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][2];
  }
  y ~ normal(mu, sigma);
  k1 ~ lognormal(-0.5, 0.5);
  k2 ~ lognormal(-0.5, 0.5);
  sigma ~ exponential(1);
}
