parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
}
generated quantities {
  real s = 0;
  if (mu > 0) {
    vector[0] v;
    if (mu > 1) v = rep_vector(1.0, 2);
    else v = rep_vector(2.0, 3);
    s = sum(v);
  }
}
