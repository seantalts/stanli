data {
  int<lower=1> N;
  int<lower=0, upper=N> k_in;
  vector[N] x;
}
parameters {
  vector[N] y;
  real mu;
  real<lower=0> sigma;
}
model {
  int k = k_in;
  if (mu > 1e9) k = 1;
  y ~ std_normal();
  mu ~ std_normal();
  sigma ~ std_normal();
  target += normal_lpdf(y[1:k] | mu, sigma);
  target += sum(x[1:k]);
}
generated quantities {
  real s = sum(y[1:k_in]);
}
