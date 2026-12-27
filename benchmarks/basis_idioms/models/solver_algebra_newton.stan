functions {
  vector equilibrium_sys(vector y, vector theta) {
    vector[2] f;
    f[1] = y[1] - theta[1] * y[2] - 1.0;
    f[2] = y[2] + theta[2] * square(y[1]) - 2.0;
    return f;
  }
}
data {
  vector[2] y;
}
parameters {
  vector<lower=0.1, upper=2.0>[2] theta;
  real<lower=0> sigma;
}
model {
  vector[2] y0 = [1.0, 1.0]';
  vector[2] root_newton = solve_newton(equilibrium_sys, y0, theta);
  vector[2] root_powell = solve_powell(equilibrium_sys, y0, theta);
  y ~ normal(0.5 * (root_newton + root_powell), sigma);
  theta ~ normal(0.5, 0.5);
  sigma ~ exponential(1);
}
