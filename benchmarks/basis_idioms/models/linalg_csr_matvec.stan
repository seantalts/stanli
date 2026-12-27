data {
  int<lower=1> R;
  int<lower=1> C;
  int<lower=1> NNZ;
  vector[NNZ] w;
  array[NNZ] int<lower=1, upper=C> v;
  array[R + 1] int<lower=1, upper=NNZ + 1> u;
  vector[R] y;
}
parameters {
  vector[C] beta;
  real<lower=0> sigma;
}
model {
  vector[R] mu = csr_matrix_times_vector(R, C, w, v, u, beta);
  y ~ normal(mu, sigma);
  beta ~ std_normal();
  sigma ~ exponential(1);
}
