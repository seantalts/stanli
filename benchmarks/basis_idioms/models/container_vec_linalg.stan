data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  vector[N] eta = X * beta;
  real q = dot_product(eta, y);
  real norm_sq = dot_self(eta);
  target += -0.5 * (norm_sq - 2.0 * q + dot_self(y)) / square(sigma)
            - N * log(sigma);
  beta ~ std_normal();
  sigma ~ exponential(1);
}
