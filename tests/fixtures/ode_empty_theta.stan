functions {
  array[] real decay_rhs(real t, array[] real y, array[] real theta,
                         array[] real x_r, array[] int x_i) {
    return {-0.5 * y[1]};
  }
}
data {
  array[1] real y0;
  array[1] real ts;
}
transformed data {
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  array[0] real theta;
}
model {
  target += integrate_ode_bdf(decay_rhs, y0, 0.0, ts, theta, x_r, x_i)[1, 1];
  target += integrate_ode_adams(decay_rhs, y0, 0.0, ts, theta, x_r, x_i)[1, 1];
}
