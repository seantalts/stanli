data {
  int<lower=1> n;
  matrix[n, n] S;
  vector[n] y;
}
parameters {
  real<lower=0> jitter;
}
model {
  matrix[n, n] A = add_diag(S, jitter);
  matrix[n, n] L = cholesky_decompose(A);
  vector[n] z = mdivide_left_tri_low(L, y);
  target += -sum(log(diagonal(L))) - 0.5 * dot_self(z);
  jitter ~ exponential(1);
}
