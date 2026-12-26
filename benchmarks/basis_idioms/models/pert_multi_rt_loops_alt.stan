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
  int mid = (lo + hi) %/% 2;
  for (i in lo : mid) {
    target += normal_lpdf(y[i] | alpha, sigma);
  }
  for (i in (mid + 1) : hi) {
    target += normal_lpdf(y[i] | alpha, sigma);
  }
  alpha ~ std_normal();
  sigma ~ exponential(1);
}
