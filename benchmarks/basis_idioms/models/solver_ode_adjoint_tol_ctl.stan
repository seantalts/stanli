functions {
  vector adj_rhs(real t, vector state, real k) {
    return -k * state;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
transformed data {
  vector[1] atol = [1e-6]';
}
parameters {
  real<lower=0> k;
  real<lower=0> sigma;
}
model {
  vector[1] y0 = [1.0]';
  array[T] vector[1] sol = ode_adjoint_tol_ctl(
      adj_rhs, y0, 0.0, ts, 1e-6, atol, 1e-6, atol, 1e-6, 1e-6, 1000, 10, 1,
      1, 1, k);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][1];
  }
  y ~ normal(mu, sigma);
  k ~ lognormal(-0.5, 0.5);
  sigma ~ exponential(1);
}
