functions {
  vector damped_osc_rhs(real t, vector state, real omega, real damp) {
    return [state[2], -square(omega) * state[1] - damp * state[2]]';
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  real<lower=0.1> omega;
  real<lower=0> damp;
  real<lower=0> sigma;
}
model {
  vector[2] y0 = [1.0, 0.0]';
  array[T] vector[2] sol_adams = ode_adams(damped_osc_rhs, y0, 0.0, ts, omega, damp);
  array[T] vector[2] sol_ckrk = ode_ckrk(damped_osc_rhs, y0, 0.0, ts, omega, damp);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = 0.5 * (sol_adams[t][1] + sol_ckrk[t][1]);
  }
  y ~ normal(mu, sigma);
  omega ~ lognormal(0.0, 0.5);
  damp ~ exponential(1);
  sigma ~ exponential(1);
}
