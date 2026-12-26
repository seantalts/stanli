data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=2> C;
  matrix[N, K] X;
  array[N] int<lower=1, upper=C> y;
}
parameters {
  vector[C] alpha;
  matrix[K, C] beta;
}
model {
  y ~ categorical_logit_glm(X, alpha, beta);
  alpha ~ std_normal();
  to_vector(beta) ~ std_normal();
}
