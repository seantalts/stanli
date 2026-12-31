data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
}
generated quantities {
  array[N] real draws;
  for (n in 1:N) {
    real step = 0;
    int k = 0;
    while (k < 2) {
      step += mu * y[n];
      k += 1;
    }
    if (step > 0) {
      vector[0] v;
      if (mu > 1) v = rep_vector(1.0, 2);
      else v = rep_vector(2.0, 3);
      draws[n] = sum(v) + normal_rng(mu, 1.0);
    } else {
      draws[n] = normal_rng(-mu, 1.0);
    }
  }
}
