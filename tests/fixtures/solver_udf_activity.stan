// Solvers called through functions whose formals are not declared data,
// with data or literal actual arguments. solver_udf_activity_data.stan is the
// same model with those formals declared data.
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
  real odes(vector y0, real t0, array[] real ts, real k, vector c,
            data vector atol) {
    real total = 0;
    total += sum(ode_rk45(decay, y0, t0, ts, k, c)[size(ts)]);
    total += sum(ode_rk45_tol(decay, y0, t0, ts, 1e-8, 1e-8, 100000, k, c)[1]);
    total += sum(ode_ckrk(decay, y0, t0, ts, k, c)[size(ts)]);
    total += sum(ode_ckrk_tol(decay, y0, t0, ts, 1e-8, 1e-8, 100000, k, c)[1]);
    total += sum(ode_bdf(decay, y0, t0, ts, k, c)[size(ts)]);
    total += sum(ode_bdf_tol(decay, y0, t0, ts, 1e-8, 1e-8, 100000, k, c)[1]);
    total += sum(ode_adams(decay, y0, t0, ts, k, c)[size(ts)]);
    total += sum(ode_adams_tol(decay, y0, t0, ts, 1e-8, 1e-8, 100000, k, c)[1]);
    total += sum(ode_adjoint_tol_ctl(decay, y0, t0, ts, 1e-8, atol, 1e-8, atol,
                                     1e-8, 1e-8, 100000, 50, 1, 2, 2, k,
                                     c)[size(ts)]);
    return total;
  }
  // dae takes its times as data, so only the states and c can differ.
  real daes(vector y0, vector yp0, data real t0, data array[] real ts,
            real k, vector c) {
    return sum(dae(relax, y0, yp0, t0, ts, k, c)[size(ts)])
           + sum(dae_tol(relax, y0, yp0, t0, ts, 1e-8, 1e-8, 100000, k, c)[1]);
  }
  real algebras(vector guess, real k, vector c) {
    return sum(solve_newton(shift, guess, k, c))
           + sum(solve_powell_tol(shift, guess, 1e-10, 1e-8, 1000, k, c));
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
  vector[2] atol;
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real<lower=0> k;
}
model {
  k ~ lognormal(0, 0.5);
  target += odes(y0, 0, ts, k, c, atol);
  target += daes(c, rep_vector(0, 2), 0, ts, k, c);
  target += algebras(y0, k, c);
  target += quads(0, 1.5, {k}, x_r, x_i);
}
