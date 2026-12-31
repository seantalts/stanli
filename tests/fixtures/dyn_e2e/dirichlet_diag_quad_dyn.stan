data {
  int<lower=2> K;
  int<lower=1, upper=K> k_in;
  vector[K] alpha;
  matrix[K, K] S;
}
parameters {
  simplex[K] theta;
  vector[K] v;
}
model {
  int k = k_in;
  if (v[1] > 1e9) k = 2;
  v ~ std_normal();
  vector[k] ts = theta[1:k] / sum(theta[1:k]);
  target += dirichlet_lpdf(ts | alpha[1:k]);
  matrix[k, k] D = diag_matrix(v[1:k]);
  matrix[k, k] Q = quad_form_diag(S[1:k, 1:k], v[1:k]);
  target += sum(D) + sum(Q);
}
generated quantities {
  matrix[k_in, k_in] D_out = diag_matrix(v[1:k_in]);
  matrix[k_in, k_in] Q_out = quad_form_diag(S[1:k_in, 1:k_in], v[1:k_in]);
}
