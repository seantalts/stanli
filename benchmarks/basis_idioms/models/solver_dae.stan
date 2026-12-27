functions {
  vector linear_dae_res(real t, vector y, vector yp, real k) {
    vector[2] res;
    res[1] = yp[1] + k * y[1];
    res[2] = y[1] + y[2] - 1.0;
    return res;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  real<lower=0> k;
  real<lower=0> sigma;
}
model {
  vector[2] y0 = [1.0, 0.0]';
  vector[2] yp0 = [-k, k]';
  array[T] vector[2] sol = dae(linear_dae_res, y0, yp0, 0.0, ts, k);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][2];
  }
  y ~ normal(mu, sigma);
  k ~ lognormal(-0.5, 0.5);
  sigma ~ exponential(1);
}
