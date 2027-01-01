// 4-age-group seasonal SEIR epidemic model (S = 16 > 4 compartments) solved
// via stiff ode_bdf_tol with cosine seasonal forcing (opts out of the
// direct-Jacobian fast path), observing per-interval recovery increments.
functions {
  vector seir_age_rhs(real t, vector y, real beta0, real amp, real sigma_lat,
                      real gamma_rec, matrix C, vector pop) {
    int G = 4;
    real beta_t = beta0 * (1.0 + amp * cos(2.0 * pi() * t / 52.0));
    vector[G] I_frac;
    for (g in 1:G) {
      I_frac[g] = y[2 * G + g] / pop[g];
    }
    vector[G] foi = beta_t * (C * I_frac);
    vector[4 * G] dydt;
    for (g in 1:G) {
      real S_g = y[g];
      real E_g = y[G + g];
      real I_g = y[2 * G + g];
      real inf_rate = foi[g] * S_g;
      real prog_rate = sigma_lat * E_g;
      real rec_rate = gamma_rec * I_g;
      dydt[g] = -inf_rate;
      dydt[G + g] = inf_rate - prog_rate;
      dydt[2 * G + g] = prog_rate - rec_rate;
      dydt[3 * G + g] = rec_rate;
    }
    return dydt;
  }
}
data {
  int<lower=2> T;
  array[T] real<lower=0> ts;
  vector<lower=0>[4] pop;
  matrix<lower=0>[4, 4] C;
  array[T, 4] int<lower=0> cases;
}
parameters {
  real<lower=0.05, upper=2.0> beta0;
  real<lower=0.0, upper=0.5> amp;
  real<lower=0.2, upper=3.0> sigma_lat;
  real<lower=0.1, upper=2.0> gamma_rec;
  real<lower=5.0, upper=80.0> I0_tot;
  simplex[4] I0_split;
  real<lower=0.5> phi;
}
model {
  beta0 ~ normal(0.35, 0.15);
  amp ~ beta(2, 5);
  sigma_lat ~ gamma(4, 5);
  gamma_rec ~ gamma(3, 6);
  I0_tot ~ normal(16, 8);
  I0_split ~ dirichlet(rep_vector(2.0, 4));
  phi ~ gamma(4, 0.2);

  vector[16] y0 = rep_vector(0.0, 16);
  for (g in 1:4) {
    real ig = I0_tot * I0_split[g];
    y0[g] = pop[g] - ig;
    y0[8 + g] = ig;
  }
  array[T] vector[16] sol = ode_bdf_tol(
      seir_age_rhs, y0, 0.0, ts, 1e-12, 1e-12, 100000, beta0, amp, sigma_lat,
      gamma_rec, C, pop);
  for (t in 1:T) {
    for (g in 1:4) {
      real prev = (t == 1) ? 0.0 : sol[t - 1, 12 + g];
      real inc = fmax(sol[t, 12 + g] - prev, 1e-8);
      cases[t, g] ~ neg_binomial_2(inc, phi);
    }
  }
}
