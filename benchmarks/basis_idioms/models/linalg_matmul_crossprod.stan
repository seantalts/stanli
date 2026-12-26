data {
  int<lower=1> n;
  matrix[n, n] A;
  matrix[n, n] B;
}
parameters {
  real<lower=0> scale;
}
model {
  matrix[n, n] C = scale * (A * B);
  matrix[n, n] G1 = crossprod(A) + C;
  matrix[n, n] G2 = tcrossprod(B) + C;
  target += -0.5 * (trace(G1) + trace(G2)) * square(scale);
  scale ~ lognormal(0, 0.5);
}
