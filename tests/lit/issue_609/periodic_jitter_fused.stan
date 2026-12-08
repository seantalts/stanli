// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
parameters {
  real<lower=0> sigma;
  real<lower=0> l;
  real<lower=0> p;
  real<lower=0> tau;
}
model {
  matrix[3, 3] K = gp_periodic_cov({0.1, 0.9, 1.7}, sigma, l, p);
  for (i in 1:3) K[i, i] += tau;
  target += sum(K);
}
