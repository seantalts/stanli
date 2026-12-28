// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
parameters {
  real mu;
}
model {
  complex_vector[2] w;
  w[1] = to_complex(1, 2);
  mu ~ normal(0, 1);
}
