// As eigen_pair.stan, but a loop over the data changes the diagonal of A
// between the two calls, so the second call must solve its own matrix.
// test_eigen also compiles it with STANLI_STRUCTURED_LOOPS=force, which keeps
// the loop as one op.
data {
  int<lower=2> N;
  matrix[N, N] X;
}
parameters {
  matrix[N, N] B;
}
model {
  matrix[N, N] A = B + B' + X;
  matrix[N, N] V = eigenvectors_sym(A);
  for (i in 1:N) {
    A[i, i] = A[i, i] + X[i, 1] * V[i, 1];
  }
  vector[N] lambda = eigenvalues_sym(A);
  to_vector(B) ~ normal(0, 1);
  target += 0.01 * dot_self(lambda) + sum(V[1]) - 0.5 * V[N, 2];
}
