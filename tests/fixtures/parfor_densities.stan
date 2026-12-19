// An outlined loop of density callouts: wiener and categorical_logit on a
// per-trip matrix product (test_parfor_loops).
data {
  int<lower=1> N;
  vector<lower=0.2>[N] rt;
  array[N] int<lower=1, upper=3> c;
  matrix[N, 2] X;
}
parameters {
  real<lower=0.5, upper=2> a;
  real v;
  matrix[2, 3] B;
}
model {
  v ~ normal(0, 1);
  to_vector(B) ~ normal(0, 1);
  for (n in 1:N) {
    target += wiener_lpdf(rt[n] | a, 0.1, 0.5, v);
    target += categorical_logit_lpmf(c[n] | (X[n] * B)');
  }
}
