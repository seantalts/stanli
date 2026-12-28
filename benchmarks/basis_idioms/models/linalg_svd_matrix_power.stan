data {
  int<lower=2> n;
  matrix[n, n] A;
  vector[n] y;
}
parameters {
  real<lower=0.1, upper=0.9> scale;
  vector[n] beta;
  real<lower=0> sigma;
}
model {
  matrix[n, n] M = scale * A;
  matrix[n, n] M3 = matrix_power(M, 3);
  tuple(matrix[n, n], vector[n], matrix[n, n]) usv = svd(M + diag_matrix(rep_vector(1.0, n)));
  y ~ normal(M3 * beta + usv.1 * (usv.2 .* beta), sigma);
  target += -0.05 * sum(log(usv.2));
  beta ~ std_normal();
  sigma ~ exponential(1);
}
