data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] Xc;
  vector[N] Y;
  vector<lower=0>[N] se;
}
parameters {
  real Intercept;
  vector[K] b;
}
model {
  target += normal_lpdf(Y | Intercept + Xc * b, se);
  Intercept ~ normal(0, 2);
  b ~ std_normal();
}
