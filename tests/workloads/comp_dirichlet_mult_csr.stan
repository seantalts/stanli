// Sparse (~37% zero) dirichlet_multinomial compositional regression with
// sum_to_zero_matrix paired with csr_matrix_times_vector feeding
// multinomial_logit reporting-delay counts.
data {
  int<lower=1> N;
  int<lower=2> K;
  int<lower=1> P;
  int<lower=1> G;
  matrix[N, P] X;
  array[N] int<lower=1, upper=G> grp;
  array[N, K] int<lower=0> y_dm;

  int<lower=1> M_row;
  int<lower=2> D_cat;
  int<lower=1> Q_col;
  int<lower=1> n_w;
  vector[n_w] csr_w;
  array[n_w] int<lower=1, upper=Q_col> csr_v;
  array[M_row + 1] int<lower=1> csr_u;
  array[M_row %/% D_cat, D_cat] int<lower=0> y_ml;
}
parameters {
  sum_to_zero_vector[K] alpha_0;
  sum_to_zero_matrix[P, K] B;
  matrix[G, K] G_eff;
  real<lower=0> sigma_g;
  real<lower=0> theta_dm;
  vector[Q_col] b_csr;
}
model {
  alpha_0 ~ normal(0, 2);
  to_vector(B) ~ normal(0, 1);
  sigma_g ~ exponential(2);
  to_vector(G_eff) ~ normal(0, sigma_g);
  theta_dm ~ gamma(2, 0.05);

  for (n in 1:N) {
    vector[K] eta = alpha_0 + (X[n] * B)' + G_eff[grp[n]]';
    y_dm[n] ~ dirichlet_multinomial(theta_dm * softmax(eta));
  }

  b_csr ~ normal(0, 1);
  vector[M_row] lin_rep =
      csr_matrix_times_vector(M_row, Q_col, csr_w, csr_v, csr_u, b_csr);
  for (g in 1:(M_row %/% D_cat)) {
    vector[D_cat] eta_g = segment(lin_rep, (g - 1) * D_cat + 1, D_cat);
    y_ml[g] ~ multinomial_logit(eta_g);
  }
}
