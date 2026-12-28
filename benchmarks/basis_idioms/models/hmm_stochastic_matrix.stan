data {
  int<lower=1> T;
  int<lower=2> K;
  vector[T] y;
}
parameters {
  column_stochastic_matrix[K, K] Gamma;
  simplex[K] rho;
  ordered[K] mu;
  real<lower=0> sigma;
}
model {
  matrix[K, T] log_omega;
  for (t in 1 : T) {
    for (k in 1 : K) {
      log_omega[k, t] = normal_lpdf(y[t] | mu[k], sigma);
    }
  }
  target += hmm_marginal(log_omega, Gamma', rho);
  mu ~ normal(0, 2);
  sigma ~ exponential(1);
}
