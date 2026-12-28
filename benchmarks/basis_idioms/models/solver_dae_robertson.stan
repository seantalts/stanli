functions {
  vector robertson_res(real t, vector yy, vector yp, real k1, real k2, real k3) {
    vector[3] res;
    res[1] = -yp[1] - k1 * yy[1] + k2 * yy[2] * yy[3];
    res[2] = -yp[2] + k1 * yy[1] - k2 * yy[2] * yy[3] - k3 * square(yy[2]);
    res[3] = yy[1] + yy[2] + yy[3] - 1.0;
    return res;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  real<lower=0> k1;
  real<lower=0> k2;
  real<lower=0> sigma;
}
model {
  vector[3] yy0 = [1.0, 0.0, 0.0]';
  vector[3] yp0 = [-k1, k1, 0.0]';
  array[T] vector[3] sol = dae_tol(robertson_res, yy0, yp0, 0.0, ts, 1e-6, 1e-6, 10000, k1, k2, 3.0);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][1];
  }
  y ~ normal(mu, sigma);
  k1 ~ lognormal(-3.0, 0.5);
  k2 ~ lognormal(0.0, 0.5);
  sigma ~ exponential(1);
}
