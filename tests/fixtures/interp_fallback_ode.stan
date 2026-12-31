functions {
  vector rhs(real t, vector y, real k) {
    vector[0] v;
    if (k > 1) v = rep_vector(1.0, 2);
    else v = rep_vector(2.0, 3);
    return -sum(v) * y;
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
