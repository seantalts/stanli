functions {
  vector rhs(real t, vector y, real k) {
    real w = csr_extract_w([[k]])[1];
    return -w * y;
  }
}
transformed data {
  array[3] real ts = {0.5, 1.0, 1.5};
}
parameters {
  real<lower=0> k;
}
transformed parameters {
  array[3] vector[1] sol = ode_rk45(rhs, [1.0]', 0.0, ts, k);
}
model {
  k ~ lognormal(0, 1);
}
