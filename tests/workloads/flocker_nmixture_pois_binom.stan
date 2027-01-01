// Ecological detection + N-mixture abundance model combining
// poisson_binomial_lpmf/lcdf (with extreme-difficulty opportunities hitting
// pb_linear_safe) and ragged max(y[i])..K log_sum_exp N-mixture summation.
data {
  int<lower=1> N_pb;
  int<lower=1> J_pb;
  int<lower=1> P_pb;
  array[N_pb] matrix[J_pb, P_pb] X_pb;
  array[N_pb] int<lower=0, upper=J_pb> y_det;
  array[N_pb] int<lower=0, upper=1> is_capped;

  int<lower=1> N_nm;
  int<lower=1> V_nm;
  int<lower=1> K_nm;
  matrix[N_nm, 2] X_lam;
  array[N_nm] matrix[V_nm, 2] X_p;
  array[N_nm, V_nm] int<lower=0, upper=K_nm> y_nm;
  array[N_nm] int<lower=0, upper=K_nm> max_y;
}
parameters {
  real a_pb;
  vector[P_pb] beta_pb;
  real<lower=0> sigma_pb;
  vector[N_pb] z_pb;

  real a_lam;
  vector[2] beta_lam;
  real<lower=0> sigma_nm;
  vector[N_nm] z_nm;
  real a_p;
  vector[2] beta_p;
}
model {
  a_pb ~ normal(0, 1.5);
  beta_pb ~ normal(0, 1);
  sigma_pb ~ exponential(2);
  z_pb ~ std_normal();
  for (i in 1:N_pb) {
    vector[J_pb] p = inv_logit(a_pb + sigma_pb * z_pb[i] + X_pb[i] * beta_pb);
    if (is_capped[i] == 1) {
      target += poisson_binomial_lcdf(y_det[i] | p);
    } else {
      target += poisson_binomial_lpmf(y_det[i] | p);
    }
  }

  a_lam ~ normal(2, 1);
  beta_lam ~ normal(0, 1);
  sigma_nm ~ exponential(2);
  z_nm ~ std_normal();
  a_p ~ normal(0, 1);
  beta_p ~ normal(0, 1);
  vector[N_nm] log_lam = a_lam + X_lam * beta_lam + sigma_nm * z_nm;
  for (i in 1:N_nm) {
    vector[V_nm] logit_p = a_p + X_p[i] * beta_p;
    int lo = max_y[i];
    vector[K_nm - lo + 1] lp;
    for (n_i in lo:K_nm) {
      real sum_b = 0.0;
      for (v in 1:V_nm) {
        sum_b += binomial_logit_lpmf(y_nm[i, v] | n_i, logit_p[v]);
      }
      lp[n_i - lo + 1] = poisson_log_lpmf(n_i | log_lam[i]) + sum_b;
    }
    target += log_sum_exp(lp);
  }
}
