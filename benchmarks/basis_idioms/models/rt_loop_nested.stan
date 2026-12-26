data {
  int<lower=1> M;
  int<lower=1> N;
  matrix[M, N] Y;
}
parameters {
  vector[M] row_eff;
  vector[N] col_eff;
  real<lower=0> sigma;
}
model {
  real lp = 0.0;
  for (i in 1 : M) {
    for (j in 1 : N) {
      lp += normal_lpdf(Y[i, j] | row_eff[i] + col_eff[j], sigma);
    }
  }
  target += lp;
  row_eff ~ std_normal();
  col_eff ~ std_normal();
  sigma ~ exponential(1);
}
