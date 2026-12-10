// An adjoint ODE solve with every input but t0 a parameter
// (test_ode_adjoint_direct): a damped nonlinear oscillator.
functions {
  vector osc(real t, vector y, real theta, real damping) {
    vector[2] dydt;
    dydt[1] = y[2];
    dydt[2] = -theta * y[1] - damping * y[2] * square(y[1]);
    return dydt;
  }
}
data {
  int<lower=1> T;
  array[T] real ts;
  array[T] vector[2] y_obs;
}
parameters {
  vector[2] y0;
  real<lower=0> theta;
  real<lower=0> damping;
}
model {
  array[T] vector[2] mu = ode_adjoint_tol_ctl(osc, y0, 0.0, ts, 1e-8,
                                              rep_vector(1e-8, 2), 1e-8,
                                              rep_vector(1e-8, 2), 1e-8, 1e-8,
                                              100000, 20, 1, 2, 2, theta,
                                              damping);
  y0 ~ normal(1, 1);
  theta ~ normal(1, 0.5);
  damping ~ normal(0.2, 0.1);
  for (t in 1:T) y_obs[t] ~ normal(mu[t], 0.1);
}
