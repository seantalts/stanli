// As eigen_pair.stan, but an element store changes A between the two calls,
// so the second call must solve its own matrix.
data {
  int<lower=2> N;
  matrix[N, N] X;
}
parameters {
  matrix[N, N] B;
}
model {
  matrix[N, N] A = B + B' + X;
  vector[N] lambda = eigenvalues_sym(A);
  A[1, 1] = A[1, 1] + lambda[N];
  matrix[N, N] V = eigenvectors_sym(A);
  to_vector(B) ~ normal(0, 1);
  target += 0.01 * dot_self(lambda) + sum(V[1]) - 0.5 * V[N, 2];
}
