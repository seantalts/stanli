// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 2, "K": 3, "Y": [[1, 0, 4], [2, 3, 0]]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
data {
  int<lower=1> N;
  int<lower=1> K;
  array[N, K] int Y;
}
parameters {
  array[N] vector[K] mu;
}
model {
  for (n in 1:N) {
    mu[n] ~ normal(0, 1);
    target += multinomial_lpmf(Y[n] | softmax(mu[n]));
  }
}
