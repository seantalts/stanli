data {
  int<lower=2> K;
  int<lower=2, upper=K> k_in;
}
parameters {
  real x;
}
model {
  int k = k_in;
  if (x > 1e9) k = 2;
  x ~ std_normal();
  matrix[2, 2] A = [[0.0, 1.0], [x, 1.0]];
  target += determinant(A[1:k, 1:k]);
}
generated quantities {
  matrix[2, 2] A = [[0.0, 1.0], [x, 1.0]];
  real det_a = determinant(A);
}
