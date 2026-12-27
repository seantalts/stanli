functions {
  real partial_normal(array[] real y_slice, int start, int end, real mu,
                      real sigma, vector x) {
    return normal_lpdf(y_slice | mu + x[start : end], sigma);
  }
}
data {
  int<lower=1> N;
  array[N] real y;
  vector[N] x;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  target += reduce_sum(partial_normal, y, 8, mu, sigma, x);
  mu ~ std_normal();
  sigma ~ exponential(1);
}
