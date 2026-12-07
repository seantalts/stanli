transformed data { real shape = 2; }
parameters { real<lower=0> rate; }
model { rate ~ normal(0, 1); }
generated quantities {
  array[2] real draw;
  {
    // A local whose size is known only at run time.
    int n = rate > 0 ? 2 : 3;
    array[n] real temporary = gamma_rng(rep_vector(rate, n), 1.5);
    draw = temporary[1:2];
  }
}
