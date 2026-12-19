// An outlined loop that calls integrate_1d on every trip (test_parfor_loops).
functions {
  real integrand(real x, real xc, array[] real theta, array[] real x_r,
                 array[] int x_i) {
    return exp(-theta[1] * square(x)) * (1 + x_r[1] * x);
  }
}
data {
  int<lower=1> N;
  array[N] real<lower=0> a;
}
parameters {
  real<lower=0.1, upper=5> s;
}
model {
  for (n in 1:N)
    target += log(integrate_1d(integrand, 0.0, a[n], {s}, {a[n]}, {0}, 1e-8));
}
