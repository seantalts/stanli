parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
}
generated quantities {
  real s = 0;
  if (mu > 0) {
    real w = csr_extract_w([[mu]])[1];
    s = w;
  }
}
