functions {
  vector coupled_rhs(real t, vector state, vector theta) {
    vector[3] dy;
    dy[1] = -theta[1] * state[1] + theta[2] * state[2];
    dy[2] = theta[1] * state[1] - (theta[2] + theta[3]) * state[2];
    dy[3] = theta[3] * state[2] - theta[4] * state[3];
    return dy;
  }
}
data {
  int<lower=1> T;
  array[T] real<lower=0> ts;
  vector[T] y;
}
parameters {
  vector<lower=0>[3] y0;
  vector<lower=0>[4] theta;
  real<lower=0> sigma;
}
model {
  array[T] vector[3] sol = ode_rk45(coupled_rhs, y0, 0.0, ts, theta);
  vector[T] mu;
  for (t in 1 : T) {
    mu[t] = sol[t][3];
  }
  y ~ normal(mu, sigma);
  y0 ~ lognormal(0, 0.5);
  theta ~ lognormal(-0.5, 0.5);
  sigma ~ exponential(1);
}
