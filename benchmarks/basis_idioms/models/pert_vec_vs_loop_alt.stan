data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  for (i in 1 : N) {
    target += normal_lpdf(y[i] | alpha + beta * x[i], sigma);
  }
  alpha ~ std_normal();
  beta ~ std_normal();
  sigma ~ exponential(1);
}
