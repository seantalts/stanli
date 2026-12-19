// A loop with a value carried from trip to trip that depends on a
// parameter: its trips are not independent, so it must not be outlined
// (test_parfor_loops).
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real<lower=-1, upper=1> rho;
  real mu;
}
model {
  real prev = 0;
  for (n in 1:N) {
    target += normal_lpdf(y[n] | mu + rho * prev, 1);
    prev = y[n] - mu + 0.5 * prev;
  }
}
