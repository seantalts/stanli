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
  array[] real decay_legacy(real t, array[] real y, array[] real theta,
                            array[] real x_r, array[] int x_i) {
    return {-theta[1] * (y[1] - x_r[1]), -theta[1] * (y[2] - x_r[2])};
  }
  vector shift_legacy(vector x, vector y, array[] real x_r, array[] int x_i) {
    return x - y;
  }
  // The legacy forms take t0, ts, x_r and x_i as data.
  real legacy(array[] real y0, data real t0, data array[] real ts,
              array[] real theta, data array[] real x_r,
              data array[] int x_i) {
    return sum(integrate_ode_rk45(decay_legacy, y0, t0, ts, theta, x_r,
                                  x_i)[size(ts)])
           + sum(integrate_ode_bdf(decay_legacy, y0, t0, ts, theta, x_r,
                                   x_i)[1]);
  }
  real legacy_algebra(vector guess, vector y, data array[] real x_r,
                      data array[] int x_i) {
    return sum(algebra_solver(shift_legacy, guess, y, x_r, x_i));
  }
  // A data argument derived from a formal and passed on to another
  // function.
  real inner(vector y0, real t0, array[] real ts, real k,
             vector c) {
    return sum(ode_rk45(decay, y0, t0, ts, k, c)[size(ts)]);
  }
  real outer(vector y0, array[] real ts, real k, vector c) {
    return inner(y0, 0, ts, k, 2 * c[1:2]);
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
  target += legacy(to_array_1d(y0), 0, ts, {k}, to_array_1d(c), x_i);
  target += legacy_algebra(rep_vector(k, 2), c, x_r, x_i);
  target += outer(y0, ts, k, c);
}
