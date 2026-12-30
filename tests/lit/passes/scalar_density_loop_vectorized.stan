// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 4, "y": [0.4, -1.1, 0.7, 2.0]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  for (n in 1:N) {
    y[n] ~ normal(mu, 1);
  }
  real ref = -0.5 * dot_self(y - mu);
  if (!(abs(target() - ref) <= 1e-12 * (1.0 + abs(ref)))) {
    reject("vectorized density loop mismatch: got ", target(), " want ", ref);
  }
}
