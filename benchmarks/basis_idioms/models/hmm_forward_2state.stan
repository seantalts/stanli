data {
  int<lower=1> T;
  vector[T] y;
}
parameters {
  simplex[2] init_p;
  array[2] simplex[2] trans;
  ordered[2] mu;
  real<lower=0> sigma;
}
model {
  array[T, 2] real log_alpha;
  for (k in 1 : 2) {
    log_alpha[1, k] = log(init_p[k]) + normal_lpdf(y[1] | mu[k], sigma);
  }
  for (t in 2 : T) {
    for (k in 1 : 2) {
      vector[2] acc;
      for (j in 1 : 2) {
        acc[j] = log_alpha[t - 1, j] + log(trans[j, k]);
      }
      log_alpha[t, k] = log_sum_exp(acc) + normal_lpdf(y[t] | mu[k], sigma);
    }
  }
  target += log_sum_exp(log_alpha[T]);
  mu ~ normal(0, 2);
  sigma ~ exponential(1);
}
