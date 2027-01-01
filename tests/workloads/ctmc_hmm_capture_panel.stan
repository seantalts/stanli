// 20-state CTMC birth-death process (scale_matrix_exp_multiply at n = 20 > 16)
// paired with a 12-animal ragged 4-state movement HMM (hmm_marginal with
// row_stochastic_matrix and long-range dispersal step-length tails).
data {
  int<lower=2> S_ctmc;
  int<lower=1> K_dt;
  vector<lower=0>[K_dt] dt;
  array[K_dt, S_ctmc] int<lower=0> ctmc_counts;

  int<lower=1> n_anim;
  int<lower=1> K_hmm;
  int<lower=1> total_T;
  array[n_anim] int<lower=1> starts;
  array[n_anim] int<lower=1> lengths;
  vector<lower=0>[total_T] steps;
  vector[total_T] angles;
}
transformed data {
  matrix[S_ctmc, 1] p0 = rep_matrix(0.0, S_ctmc, 1);
  p0[1, 1] = 1.0;
}
parameters {
  real<lower=0, upper=8> lam;
  real<lower=0, upper=2> mu_d;
  real<lower=0, upper=2> sat;

  row_stochastic_matrix[K_hmm, K_hmm] Gamma;
  simplex[K_hmm] init_p;
  positive_ordered[K_hmm] mu_step;
  vector<lower=0>[K_hmm] shape_step;
  vector<lower=0>[K_hmm] kappa;
}
model {
  lam ~ gamma(3, 2);
  mu_d ~ gamma(2, 6);
  sat ~ exponential(8);
  {
    matrix[S_ctmc, S_ctmc] Q = rep_matrix(0.0, S_ctmc, S_ctmc);
    for (i in 1:S_ctmc) {
      if (i < S_ctmc) {
        real b = lam / (1.0 + sat * (i - 1));
        Q[i + 1, i] = b;
        Q[i, i] -= b;
      }
      if (i > 1) {
        real d = mu_d * (i - 1);
        Q[i - 1, i] = d;
        Q[i, i] -= d;
      }
    }
    matrix[S_ctmc, 1] p = p0;
    for (k in 1:K_dt) {
      p = scale_matrix_exp_multiply(dt[k], Q, p);
      vector[S_ctmc] pr = col(p, 1);
      for (i in 1:S_ctmc) {
        pr[i] = fmax(pr[i], 1e-12);
      }
      pr = pr / sum(pr);
      ctmc_counts[k] ~ multinomial(pr);
    }
  }

  for (k in 1:K_hmm) {
    vector[K_hmm] prior_row = rep_vector(1.0, K_hmm);
    prior_row[k] = 8.0;
    Gamma[k] ~ dirichlet(prior_row);
  }
  init_p ~ dirichlet(rep_vector(2.0, K_hmm));
  mu_step ~ gamma(2, 0.5);
  shape_step ~ gamma(3, 1);
  kappa ~ gamma(2, 0.5);

  vector[K_hmm] rate_step = shape_step ./ mu_step;
  for (a in 1:n_anim) {
    int L = lengths[a];
    int s0 = starts[a];
    matrix[K_hmm, L] log_omega;
    for (t in 1:L) {
      real st = steps[s0 + t - 1];
      real an = angles[s0 + t - 1];
      for (k in 1:K_hmm) {
        log_omega[k, t] = gamma_lpdf(st | shape_step[k], rate_step[k])
                          + von_mises_lpdf(an | 0.0, kappa[k]);
      }
    }
    target += hmm_marginal(log_omega, Gamma, init_p);
  }
}
