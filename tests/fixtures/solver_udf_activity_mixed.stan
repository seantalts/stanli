// Each function is called once with data and once with parameters: the
// sites of one function get the activity of their own call.
functions {
  vector decay(real t, vector y, real k, vector c) {
    return -k * (y - c);
  }
  vector relax(real t, vector y, vector yp, real k, vector c) {
    return yp + k * (y - c);
  }
  vector shift(vector x, real k, vector c) {
    return x - k * c;
  }
  real bump(real x, real xc, array[] real theta, array[] real x_r,
            array[] int x_i) {
    return exp(-theta[1] * x * x);
  }
  real odes(vector y0, real t0, array[] real ts, real k, vector c) {
    return sum(ode_rk45(decay, y0, t0, ts, k, c)[size(ts)]);
  }
  real daes(vector y0, vector yp0, data real t0, data array[] real ts,
            real k, vector c) {
    return sum(dae(relax, y0, yp0, t0, ts, k, c)[size(ts)]);
  }
  real algebras(vector guess, real k, vector c) {
    return sum(solve_newton(shift, guess, k, c));
  }
  real quads(real a, real b, array[] real theta, data array[] real x_r,
             data array[] int x_i) {
    return integrate_1d(bump, a, b, theta, x_r, x_i, 1e-8);
  }
}
data {
  vector[2] y0;
  vector[2] c;
  array[3] real ts;
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real<lower=0> k;
  vector[2] y0_p;
  real<upper=0> t0_p;
  real<lower=0, upper=0.5> a_p;
}
model {
  k ~ lognormal(0, 0.5);
  y0_p ~ normal(1, 0.5);
  t0_p ~ normal(-0.5, 0.2);
  a_p ~ uniform(0, 0.5);
  target += odes(y0, 0, ts, k, c);
  target += odes(y0_p, t0_p, {t0_p + 1, t0_p + 2}, k, y0_p);
  target += daes(c, rep_vector(0, 2), 0, ts, k, c);
  target += daes(y0_p, -k * (y0_p - c), 0, ts, k, c);
  target += algebras(y0, k, c);
  target += algebras(y0, k, y0_p);
  target += quads(0, 1.5, {k}, x_r, x_i);
  target += quads(a_p, 1.5, {k}, x_r, x_i);
}
