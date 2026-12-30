functions {
  vector sho(real t, vector y, real theta, int k) {
    vector[k] dydt;
    dydt[1] = y[2];
    dydt[2] = -y[1] - theta * y[2];
    return dydt;
  }
}
data { int T; array[T] real ts; vector[2] y0; }
parameters { real theta; }
model {
  array[T] vector[2] sol = ode_rk45(sho, y0, 0.0, ts, theta, 2);
  real acc = 0.0;
  for (t in 1:T) acc += sum(square(sol[t]));
  target += -0.1 * acc - 0.5 * theta * theta;
}
