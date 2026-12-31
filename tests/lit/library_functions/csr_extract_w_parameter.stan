// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
parameters {
  matrix[2, 2] m;
}
model {
  vector[4] w = csr_extract_w(m);
  m[1, 1] ~ normal(sum(w), 1);
}
