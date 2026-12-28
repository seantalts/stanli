// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"z": [1, 2]}
data {
  complex z;
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
}
