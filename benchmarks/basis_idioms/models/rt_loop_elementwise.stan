data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  vector[N] y;
}
parameters {
  vector[N] x;
  real<lower=0> sigma;
}
model {
  for (i in lo : hi) {
    real z = exp(0.25 * x[i]) - y[i];
    target += -0.5 * square(z / sigma) - log(sigma);
  }
  x ~ std_normal();
  sigma ~ lognormal(0, 0.5);
}
