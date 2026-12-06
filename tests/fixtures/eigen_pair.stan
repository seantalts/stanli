// eigenvalues_sym and eigenvectors_sym of one parameter matrix, in the model
// block and in generated quantities. share_symmetric_eigensolves pairs the
// model block's two calls; the generated quantities keep both solves.
// test_eigen compares the gradient with the pass on and off.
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
  matrix[N, N] V = eigenvectors_sym(A);
  to_vector(B) ~ normal(0, 1);
  target += 0.01 * dot_self(lambda) + sum(V[1]) - 0.5 * V[N, 2];
}
generated quantities {
  vector[N] gq_lambda;
  matrix[N, N] gq_V;
  {
    matrix[N, N] A = B + B' + X;
    gq_V = eigenvectors_sym(A);
    gq_lambda = eigenvalues_sym(A);
  }
}
