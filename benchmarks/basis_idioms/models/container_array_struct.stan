data {
  int<lower=1> M;
  int<lower=1> K;
  array[M] vector[K] y;
}
parameters {
  array[M] vector[K] z;
  vector[K] mu;
  vector<lower=0>[K] tau;
}
model {
  array[M] vector[K] theta;
  for (m in 1 : M) {
    theta[m] = mu + tau .* z[m];
    y[m] ~ normal(theta[m], 1.0);
    z[m] ~ std_normal();
  }
  mu ~ std_normal();
  tau ~ exponential(1);
}
