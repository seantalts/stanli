// A brms-shaped bernoulli GLM with a group intercept: with enough rows its
// fused kernel cuts the rows into chunks (row_kernel.hpp). test_capi gives it
// data and checks that the draws do not depend on threads_per_chain.
data {
  int N;
  int K;
  int G;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
  array[N] int<lower=1, upper=G> g;
  vector[N] Z;
}
parameters {
  vector[K] b;
  real a;
  real<lower=0> s;
  vector[G] z;
}
transformed parameters {
  vector[G] r = s * z;
}
model {
  vector[N] mu = rep_vector(0.0, N);
  mu += a;
  for (n in 1:N) mu[n] += r[g[n]] * Z[n];
  target += bernoulli_logit_glm_lpmf(y | X, mu, b);
  target += normal_lpdf(b | 0, 1) + normal_lpdf(a | 0, 1);
  target += normal_lpdf(s | 0, 1) + std_normal_lpdf(z);
}
