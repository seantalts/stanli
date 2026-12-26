data {
  int<lower=1> N;
  int<lower=1> G;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  array[N] int<lower=1, upper=G> idx;
  vector[N] y;
}
parameters {
  vector[G] mu;
  real<lower=0> sigma;
}
model {
  vector[G] acc = rep_vector(0.0, G);
  for (i in lo : hi) {
    real r = y[i] - mu[idx[i]];
    acc[idx[i]] += -0.5 * square(r / sigma);
  }
  target += sum(acc) - (hi - lo + 1) * log(sigma);
  mu ~ std_normal();
  sigma ~ exponential(1);
}
