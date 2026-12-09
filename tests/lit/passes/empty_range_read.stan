// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 3, "K": 0, "y": [0.4, -1.1, 0.7], "idx": []}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
data {
  int N;
  int K;
  vector[N] y;
  array[K] int idx;
}
parameters {
  real mu;
}
model {
  vector[N] x = y + mu;
  target += sum(log1p_exp(x[1 : 0])) + sum(log1p_exp(x[idx]));
  y ~ normal(mu + x, 1);
}
