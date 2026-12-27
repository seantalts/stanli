data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  vector[N] y;
  vector[N] x;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  for (i in lo : hi) {
    target += normal_lpdf(y[i] | alpha + beta * x[i], sigma);
  }
  alpha ~ std_normal();
  beta ~ std_normal();
  sigma ~ exponential(1);
}
