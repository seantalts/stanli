// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"y": [1, 0, 4], "z": [2, 3, 1], "phi": [0.2, 0.3, 0.5]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
// multinomial_lpmf and multinomial_logit_lpmf run from runtime/stdlib, with
// data counts and with data and parameter probabilities.
data {
  array[3] int y;
  array[3] int z;
  simplex[3] phi;
}
parameters {
  simplex[3] theta;
  vector[3] mu;
}
model {
  mu ~ normal(0, 1);
  target += multinomial_lpmf(y | theta);
  target += multinomial_logit_lpmf(z | mu);
  y ~ multinomial_logit(mu);
  target += multinomial_lpmf(z | phi);
}
