// The three other ways a model adds a Jacobian: `jacobian +=`, a callable
// transform and a user `_jacobian` function. Each turns a real parameter
// into a positive value with log Jacobian equal to the parameter. Without
// the Jacobian, x = z = w = 1 and lp = 3 * (2 log(1) - 2) = -6; with it,
// x = z = w = 3 / 2 and lp = 3 * (3 log(3 / 2) - 3).
functions {
  real exp_jacobian(real y) {
    jacobian += y;
    return exp(y);
  }
}
parameters {
  real a;
  real b;
  real c;
}
transformed parameters {
  real x = exp(a);
  jacobian += a;
  real z = lower_bound_jacobian(b, 0);
  real w = exp_jacobian(c);
}
model {
  x ~ gamma(3, 2);
  z ~ gamma(3, 2);
  w ~ gamma(3, 2);
}
