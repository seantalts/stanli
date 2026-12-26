data {
  int<lower=1> R;
  int<lower=1> C;
  int<lower=1, upper=R> i0;
  int<lower=1, upper=C> j0;
  int<lower=1, upper=R> br;
  int<lower=1, upper=C> bc;
  vector[br] y;
}
parameters {
  matrix[R, C] A;
  vector[bc] v;
  real<lower=0> sigma;
}
model {
  matrix[br, bc] sub = block(A, i0, j0, br, bc);
  y ~ normal(sub * v, sigma);
  to_vector(A) ~ std_normal();
  v ~ std_normal();
  sigma ~ exponential(1);
}
