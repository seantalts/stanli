// Time-varying SEIR epidemic model (S = 5 compartments, P = 11 active RHS
// parameters) solved with ode_adjoint_tol_ctl using an 8-term Fourier basis
// for log transmission rate beta(t).
functions {
  vector seir_tv_rhs(real t, vector y, real beta0, vector w, real sigma_lat,
                     real gamma_rec, real pop) {
    real log_beta = beta0;
    real angle = 2.0 * pi() * t / 40.0;
    for (m in 1:4) {
      log_beta += w[2 * m - 1] * cos(m * angle) + w[2 * m] * sin(m * angle);
    }
    real beta_t = exp(log_beta);
    real S = y[1];
    real E = y[2];
    real I = y[3];
    real inf_rate = beta_t * S * I / pop;
    real prog_rate = sigma_lat * E;
    real rec_rate = gamma_rec * I;
    vector[5] dydt;
    dydt[1] = -inf_rate;
    dydt[2] = inf_rate - prog_rate;
    dydt[3] = prog_rate - rec_rate;
    dydt[4] = rec_rate;
    dydt[5] = prog_rate;
    return dydt;
  }
}
data {
  int<lower=2> T;
  array[T] real<lower=0> ts;
  real<lower=0> pop;
  array[T] int<lower=0> cases;
}
parameters {
  real beta0;
  vector[8] w;
  real<lower=0.2, upper=3.0> sigma_lat;
  real<lower=0.1, upper=2.0> gamma_rec;
  real<lower=1.0, upper=200.0> I0;
  real<lower=0.5> phi;
}
model {
  beta0 ~ normal(-0.3, 0.4);
  w ~ normal(0, 0.15);
  sigma_lat ~ gamma(4, 4);
  gamma_rec ~ gamma(3, 6);
  I0 ~ normal(15, 10);
  phi ~ gamma(4, 0.2);

  vector[5] y0 = [pop - I0, 0.0, I0, 0.0, 0.0]';
  array[T] vector[5] sol = ode_adjoint_tol_ctl(
      seir_tv_rhs, y0, 0.0, ts, 1e-13, rep_vector(1e-13, 5), 1e-13,
      rep_vector(1e-13, 5), 1e-13, 1e-13, 10000, 100, 1, 2, 2, beta0, w,
      sigma_lat, gamma_rec, pop);
  for (t in 1:T) {
    real prev = (t == 1) ? 0.0 : sol[t - 1, 5];
    real inc = fmax(sol[t, 5] - prev, 1e-8);
    cases[t] ~ neg_binomial_2(inc, phi);
  }
}
