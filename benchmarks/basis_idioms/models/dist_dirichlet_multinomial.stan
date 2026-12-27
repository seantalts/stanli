data {
  int<lower=1> N;
  int<lower=2> K;
  array[N, K] int<lower=0> y;
  vector[N] x;
}
parameters {
  vector[K] alpha;
  vector[K] beta;
  real<lower=0> phi;
}
model {
  for (n in 1 : N) {
    vector[K] eta = alpha + beta * x[n];
    target += dirichlet_multinomial_lpmf(y[n] | phi * softmax(eta));
  }
  alpha ~ std_normal();
  beta ~ std_normal();
  phi ~ exponential(1);
}
