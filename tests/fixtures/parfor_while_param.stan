// A loop whose trips run a While with a condition that reads a parameter:
// it must not be outlined, since a chunk keeps running after an earlier
// trip throws (test_parfor_loops).
data {
  int<lower=1> N;
  vector<lower=0>[N] y;
}
parameters {
  real<lower=0.5, upper=2> step;
  real mu;
}
model {
  for (n in 1:N) {
    real s = 0;
    int i = 0;
    while (s < y[n]) {
      s += step;
      i += 1;
    }
    target += normal_lpdf(y[n] | mu, 1) - 0.01 * i;
  }
}
