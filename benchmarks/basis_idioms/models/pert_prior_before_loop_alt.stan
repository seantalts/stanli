data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  vector[N] y;
}
parameters {
  real alpha;
  real<lower=0> sigma;
}
model {
  target += std_normal_lpdf(alpha);
  for (i in lo : hi) {
    target += normal_lpdf(y[i] | alpha, sigma);
  }
}
