// Dense linear algebra, active spectral/QR decompositions, column-stochastic
// transform, and special functions (lambert_w0, inc_beta, student_t_qf).
data {
  int<lower=2> M;
  int<lower=2> K;
  matrix[M, K] X;
  vector[M] y;
  vector[K] w_obs;
  matrix[K, K] S_data;
  matrix[K, K] A_base;
}
parameters {
  matrix[K, K] B_raw;
  matrix[M, K] Z_qr;
  vector<lower=0.2, upper=3.0>[K] d_scale;
  column_stochastic_matrix[K, K] T_col;
  real<lower=0.05, upper=4.0> w_arg;
  real<lower=0.15, upper=0.85> p_q;
  real<lower=3.5, upper=12.0> nu_q;
  real<lower=1.2, upper=6.0> a_ib;
  real<lower=1.2, upper=6.0> b_ib;
  real<lower=0.15, upper=0.85> x_ib;
  real<lower=0.2, upper=3.0> sigma;
}
model {
  // Well-conditioned PSD matrix for chol2inv, trace_gen_quad_form, and eigen.
  matrix[K, K] W = A_base + diag_matrix(d_scale) + 0.05 * (B_raw' * B_raw);
  matrix[K, K] L_W = cholesky_decompose(W);
  matrix[K, K] W_inv = chol2inv(L_W);
  matrix[K, K] W_sq = matrix_power(W, 2);
  matrix[K, K] W_ginv = generalized_inverse(W_sq);

  // Active thin QR factorization.
  matrix[M, K] Q_thin = qr_thin_Q(Z_qr);
  matrix[K, K] R_thin = qr_thin_R(Z_qr);

  // Active SVD and nonsymmetric eigendecomposition (well-separated base).
  matrix[K, K] M_spec = diag_matrix(linspaced_vector(K, 1.5, 4.5))
                        + 0.08 * B_raw;
  vector[K] s_vals = singular_values(M_spec);
  matrix[K, K] U_svd = svd_U(M_spec);
  matrix[K, K] V_svd = svd_V(M_spec);
  complex_vector[K] e_vals = eigenvalues(M_spec);
  complex_matrix[K, K] e_vecs = eigenvectors(M_spec);

  // Priors.
  to_vector(B_raw) ~ std_normal();
  to_vector(Z_qr) ~ std_normal();
  d_scale ~ lognormal(0.0, 0.4);
  w_arg ~ lognormal(0.0, 0.5);
  p_q ~ beta(2, 2);
  nu_q ~ gamma(4, 0.6);
  a_ib ~ gamma(3, 1);
  b_ib ~ gamma(3, 1);
  x_ib ~ beta(2, 2);
  sigma ~ lognormal(0.0, 0.4);

  // Basis-invariant likelihood summaries from linalg & spectral quantities.
  target += -0.05 * trace_gen_quad_form(S_data, W_inv, A_base);
  target += -0.05 * sum(diagonal(W_ginv));
  target += -0.25 * dot_self(to_vector(Q_thin * R_thin - Z_qr));
  target += -0.25 * sum(square(s_vals - 2.5));
  target += -0.05 * sum(square(to_vector(U_svd * diag_matrix(s_vals) * V_svd')));
  target += -0.05 * sum(square(get_real(e_vals)));
  target += -0.01 * sum(square(to_vector(get_real(e_vecs))));
  target += normal_lpdf(y | X * (T_col * w_obs), sigma);

  // Special functions with active arguments in well-conditioned interior.
  real lw = lambert_w0(w_arg);
  real ib = inc_beta(a_ib, b_ib, x_ib);
  real tq = student_t_qf(p_q, nu_q, 0.0, 1.0);
  target += -0.5 * square(lw - 0.5) - 0.5 * square(ib - 0.5)
            - 0.25 * square(tq);
}
