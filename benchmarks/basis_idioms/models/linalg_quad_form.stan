data {
  int<lower=1> n;
  matrix[n, n] A;
  matrix[n, n] B;
}
parameters {
  real<lower=0> scale;
}
model {
  matrix[n, n] S = add_diag(scale * A, 1.0);
  matrix[n, n] Q = quad_form_sym(S, B);
  target += -0.5 * trace(Q) - 0.5 * log_determinant(symmetrize_from_lower_tri(Q));
  scale ~ lognormal(0, 0.5);
}
