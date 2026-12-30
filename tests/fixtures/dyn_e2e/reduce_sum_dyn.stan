functions {
  real partial_sum(array[] real ys, int start, int end, vector mu, real sigma) {
    int k = end - start + 1;
    vector[k] loc = mu[start:end];
    return normal_lpdf(ys | loc, sigma);
  }
}
data { int N; array[N] real y; }
parameters { vector[N] mu; real<lower=0> sigma; }
model {
  target += reduce_sum(partial_sum, y, 2, mu, sigma);
  target += normal_lpdf(mu | 0.0, 2.0) + exponential_lpdf(sigma | 1.0);
}
