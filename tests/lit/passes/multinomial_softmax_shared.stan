// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"y": [1, 0, 4]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
data {
  array[3] int y;
}
parameters {
  vector[3] mu;
}
model {
  vector[3] theta = softmax(mu);
  mu ~ normal(0, 1);
  target += multinomial_lpmf(y | theta);
  target += -sum(theta);
}
