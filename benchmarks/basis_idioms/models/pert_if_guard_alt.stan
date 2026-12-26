data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  int<lower=0, upper=1> flag;
  vector[N] y;
}
parameters {
  real alpha;
  real<lower=0> sigma;
}
model {
  if (flag == 1) {
    for (i in lo : hi) {
      target += normal_lpdf(y[i] | alpha, sigma);
    }
  }
  alpha ~ std_normal();
  sigma ~ exponential(1);
}
