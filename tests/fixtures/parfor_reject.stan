// An outlined loop whose trips may reject or raise a domain error, at
// scattered trips: whatever the thread count, the error of the lowest
// failing trip must reach the caller (test_parfor_loops).
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
  real nu;
}
model {
  for (n in 1:N) {
    if (y[n] + mu > 2.5) reject("trip ", n, " rejected");
    target += normal_lpdf(y[n] | mu, nu + 3 - y[n]);
  }
}
