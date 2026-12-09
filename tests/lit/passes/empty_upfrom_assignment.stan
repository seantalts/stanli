// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 3, "y": [0.4, -1.1, 0.7]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
// On an array, `N + 1:` selects nothing. A vector rejects it, as Stan does.
data {
  int N;
  array[N] real y;
}
parameters {
  real mu;
}
model {
  array[N] real x = y;
  x[N + 1 : ] = y[N + 1 : ];
  y ~ normal(mu + to_vector(x), 1);
}
