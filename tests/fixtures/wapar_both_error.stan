// log_prob and write_array both fail to lower: in each, the extent of a
// local depends on a parameter, which the lowering refuses.
data { array[2] int<lower=0> counts; }
parameters { row_vector[2] a; row_vector[3] b; }
model {
  int n = 2;
  while (a[1] > n) n += 1;
  vector[n] c = rep_vector(a[1], n);
  target += sum(c) + sum(b);
}
generated quantities {
  real nb = 0;
  {
    int m = 2;
    while (b[1] > m) m += 1;
    vector[m] d = rep_vector(b[1], m);
    for (i in 1:m)
      nb += neg_binomial_2_lpmf(counts[i] | 2.0, 1.5) + d[i];
  }
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: an extent or index is not an integer known at compile time: n
// STANLI-LIT-DATA: {"counts": [1, 2]}
