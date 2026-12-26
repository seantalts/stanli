data {
  int<lower=1> N;
  int<lower=1, upper=N> lo;
  int<lower=lo, upper=N> hi;
  array[N] int<lower=0, upper=1> mask;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  for (i in lo : hi) {
    if (mask[i] == 1) {
      int step = 0;
      real z = y[i] - mu;
      while (step < 2) {
        z = 0.5 * z;
        step += 1;
      }
      target += normal_lpdf(z | 0, sigma);
    } else {
      target += normal_lpdf(y[i] | mu, sigma);
    }
  }
  mu ~ std_normal();
  sigma ~ exponential(1);
}
