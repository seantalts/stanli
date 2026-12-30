data { int lo_in; int hi_in; }
parameters { vector[5] y; real mu; real<lower=0> sigma; }
model {
  int lo = lo_in; int hi = hi_in;
  if (y[1] > 1e9) { lo = 1; hi = 2; }
  target += normal_lpdf(y[lo:hi] | mu, sigma);
  y[lo:hi] ~ normal(mu, sigma + 0.5);
  target += normal_lpdf(y | 0, 2) + exponential_lpdf(sigma | 1);
}
