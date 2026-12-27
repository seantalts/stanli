functions {
  tuple(vector, real) project_summary(matrix Q, vector theta, real alpha) {
    vector[rows(Q)] mu = alpha + Q * theta;
    return (mu, mean(mu));
  }
}
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real alpha;
  vector[K] theta;
  real<lower=0> sigma;
}
model {
  tuple(matrix[N, K], matrix[K, K]) qr = qr_thin(X);
  tuple(vector[N], real) proj = project_summary(qr.1, theta, alpha);
  y ~ normal(proj.1, sigma);
  proj.2 ~ normal(0, 2);
  alpha ~ std_normal();
  theta ~ std_normal();
  sigma ~ exponential(1);
}
