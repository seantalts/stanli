// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL ode_rk45: times has size 0
// CmdStan names the function that the model called, here ode_rk45, not the
// _tol form that the kernel calls.
functions {
  vector rhs(real t, vector y, real k) { return -k * y; }
}
data { array[0] real ts; }
parameters {
  real<lower=0> k;
  vector[2] y0;
}
model {
  array[0] vector[2] z = ode_rk45(rhs, y0, 0.0, ts, k);
  k ~ lognormal(0, 1);
  y0 ~ normal(0, 1);
}
