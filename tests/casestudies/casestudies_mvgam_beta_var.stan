// Source: nicholasjclark/mvgam (R/stan_assembly.R stationary VAR map + Dynamic GAM)
// URL: https://github.com/nicholasjclark/mvgam
// License: MIT (Copyright (c) 2021 Nicholas Clark)
functions {
  matrix sqrtm(matrix A) {
    int m = rows(A);
    matrix[m, m] evecs = eigenvectors_sym(A);
    vector[m] eigenvals = diagonal(quad_form(A, evecs));
    if (min(eigenvals) <= 1e-12 * max(eigenvals)) {
      reject("sqrtm needs a positive definite matrix");
    }
    return tcrossprod(diag_post_multiply(evecs, sqrt(sqrt(eigenvals))));
  }

  matrix partial_autocorrelation(matrix P_real) {
    return mdivide_left_spd(sqrtm(add_diag(tcrossprod(P_real), 1.0)), P_real);
  }

  array[,] matrix rev_mapping(array[] matrix P, matrix Sigma) {
    int p = size(P);
    int m = rows(Sigma);
    array[p, p] matrix[m, m] phi_for;
    array[p, p] matrix[m, m] phi_rev;
    array[p + 1] matrix[m, m] Sigma_for;
    array[p + 1] matrix[m, m] Sigma_rev;
    matrix[m, m] S_for;
    matrix[m, m] S_rev;
    array[p] matrix[m, m] S_for_list;
    array[p + 1] matrix[m, m] Gamma_trans;
    array[2, p] matrix[m, m] phiGamma;

    Sigma_for[p + 1] = Sigma;
    for (s in 1:p) {
      S_rev = sqrtm(add_diag(-tcrossprod(P[p - s + 1]), 1.0));
      S_for_list[p - s + 1] = mdivide_right_spd(
        mdivide_left_spd(S_rev, sqrtm(quad_form_sym(Sigma_for[p - s + 2], S_rev))),
        S_rev
      );
      Sigma_for[p - s + 1] = tcrossprod(S_for_list[p - s + 1]);
    }

    Sigma_rev[1] = Sigma_for[1];
    Gamma_trans[1] = Sigma_for[1];
    for (s in 0:(p - 1)) {
      S_for = S_for_list[s + 1];
      S_rev = sqrtm(Sigma_rev[s + 1]);
      phi_for[s + 1, s + 1] = mdivide_right_spd(S_for * P[s + 1], S_rev);
      phi_rev[s + 1, s + 1] = mdivide_right_spd(S_rev * P[s + 1]', S_for);
      Gamma_trans[s + 2] = phi_for[s + 1, s + 1] * Sigma_rev[s + 1];
      for (k in 1:s) {
        phi_for[s + 1, k] = phi_for[s, k]
                            - phi_for[s + 1, s + 1] * phi_rev[s, s - k + 1];
        phi_rev[s + 1, k] = phi_rev[s, k]
                            - phi_rev[s + 1, s + 1] * phi_for[s, s - k + 1];
        Gamma_trans[s + 2] = Gamma_trans[s + 2]
                             + phi_for[s, k] * Gamma_trans[s + 2 - k];
      }
      Sigma_rev[s + 2] = Sigma_rev[s + 1]
                         - quad_form_sym(Sigma_for[s + 1],
                                         phi_rev[s + 1, s + 1]');
    }

    for (i in 1:p) {
      phiGamma[1, i] = phi_for[p, i];
      phiGamma[2, i] = Gamma_trans[i]';
    }
    return phiGamma;
  }

  array[,] matrix stationary_map(array[] matrix A, matrix Sigma) {
    int p = size(A);
    int m = rows(Sigma);
    array[p] matrix[m, m] P;
    for (i in 1:p) {
      P[i] = partial_autocorrelation(A[i]);
    }
    return rev_mapping(P, Sigma);
  }
}
data {
  int<lower=1> T;
  int<lower=2> M;
  int<lower=1> K;
  matrix[T, K] X_smooth;
  matrix[K, K] S_pen;
  array[T, M] real<lower=0, upper=1> y;
}
parameters {
  vector[M] intercept;
  vector[K] b_smooth;
  real<lower=0> lambda_smooth;
  matrix[M, M] A_raw;
  vector<lower=0>[M] sigma_var;
  cholesky_factor_corr[M] L_Omega;
  array[T] vector[M] trend;
  vector<lower=0>[M] phi_beta;
}
transformed parameters {
  matrix[M, M] L_Sigma = diag_pre_multiply(sigma_var, L_Omega);
  cov_matrix[M] Sigma = multiply_lower_tri_self_transpose(L_Sigma);
  array[1] matrix[M, M] A_arr = {A_raw};
  array[2, 1] matrix[M, M] var_map = stationary_map(A_arr, Sigma);
  matrix[M, M] A_var = var_map[1, 1];
  cov_matrix[M] Gamma0 = 0.5 * (var_map[2, 1] + var_map[2, 1]');
  vector[T] smooth_eff = X_smooth * b_smooth;
}
model {
  intercept ~ normal(0, 1.5);
  lambda_smooth ~ exponential(1);
  target += -0.5 * lambda_smooth * quad_form(S_pen, b_smooth) + 0.5 * K * log(lambda_smooth);
  to_vector(A_raw) ~ std_normal();
  sigma_var ~ exponential(2);
  L_Omega ~ lkj_corr_cholesky(2);
  phi_beta ~ gamma(2, 0.2);

  trend[1] ~ multi_normal(rep_vector(0.0, M), Gamma0);
  for (t in 2:T) {
    trend[t] ~ multi_normal_cholesky(A_var * trend[t - 1], L_Sigma);
  }

  for (t in 1:T) {
    for (m in 1:M) {
      real mu = inv_logit(intercept[m] + smooth_eff[t] + trend[t][m]);
      target += beta_proportion_lpdf(y[t, m] | mu, phi_beta[m]);
    }
  }
}
