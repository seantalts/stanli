functions {
  real gauss_kernel(real x, real xc, array[] real theta, array[] real x_r,
                    array[] int x_i) {
    return exp(-0.5 * square((x - theta[1]) / theta[2]));
  }
}
data {
  real y;
}
transformed data {
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real mu;
  real<lower=0> scale;
}
model {
  real area = integrate_1d(gauss_kernel, 0.0, 2.0, {mu, scale}, x_r, x_i);
  y ~ normal(area, 0.5);
  mu ~ std_normal();
  scale ~ lognormal(0, 0.5);
}
