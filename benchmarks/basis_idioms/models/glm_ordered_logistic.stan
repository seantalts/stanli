data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=3> C;
  matrix[N, K] X;
  array[N] int<lower=1, upper=C> y;
}
parameters {
  vector[K] beta;
  ordered[C - 1] cutpoints;
}
model {
  y ~ ordered_logistic_glm(X, beta, cutpoints);
  beta ~ std_normal();
  cutpoints ~ normal(0, 2);
}
