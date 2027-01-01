// DINA Diagnostic Classification Model (measr-style): marginalizes over
// 2^K = 16 binary latent attribute profiles with ragged per-respondent item
// slices and log_sum_exp.
data {
  int<lower=1> R;
  int<lower=1> J;
  int<lower=1> C;
  int<lower=1> N_obs;
  array[N_obs] int<lower=1, upper=R> ii;
  array[N_obs] int<lower=1, upper=J> jj;
  array[N_obs] int<lower=0, upper=1> y;
  array[R] int<lower=1, upper=N_obs> start;
  array[R] int<lower=1, upper=J> num;
  array[J, C] int<lower=0, upper=1> xi;
}
parameters {
  simplex[C] nu;
  vector<lower=0, upper=0.45>[J] slip;
  vector<lower=0, upper=0.45>[J] guess;
}
model {
  nu ~ dirichlet(rep_vector(2.0, C));
  slip ~ beta(2, 6);
  guess ~ beta(2, 6);

  vector[C] log_nu = log(nu);
  matrix[J, C] log_p1;
  matrix[J, C] log_p0;
  for (j in 1:J) {
    real l1m_s = log1m(slip[j]);
    real l_s = log(slip[j]);
    real l_g = log(guess[j]);
    real l1m_g = log1m(guess[j]);
    for (c in 1:C) {
      if (xi[j, c] == 1) {
        log_p1[j, c] = l1m_s;
        log_p0[j, c] = l_s;
      } else {
        log_p1[j, c] = l_g;
        log_p0[j, c] = l1m_g;
      }
    }
  }
  for (r in 1:R) {
    vector[C] lp = log_nu;
    int s0 = start[r];
    int n_r = num[r];
    for (m in 0:(n_r - 1)) {
      int j = jj[s0 + m];
      if (y[s0 + m] == 1) {
        lp += log_p1[j]';
      } else {
        lp += log_p0[j]';
      }
    }
    target += log_sum_exp(lp);
  }
}
