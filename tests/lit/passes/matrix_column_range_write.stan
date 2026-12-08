// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"R": 3, "C": 4, "x": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]], "idx": [3, 1]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
data {
  int R;
  int C;
  matrix[R, C] x;
  array[2] int idx;
}
parameters {
  real mu;
  vector[2] b;
}
model {
  matrix[R, C] m = x + mu;
  m[ : , 2 : 3] = rep_matrix(mu, R, 2);
  target += sum(m);
  mu ~ normal(0, 1);
  b ~ normal(0, 1);
}
