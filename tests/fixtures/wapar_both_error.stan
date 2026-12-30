// log_prob and write_array both fail to lower: in each, cholesky_decompose
// receives a non-square matrix, which lowering refuses.
data { array[2] int<lower=0> counts; }
parameters { row_vector[2] a; row_vector[3] b; }
model {
  matrix[0, 3] m = rep_matrix(a[1], 0, 3);
  target += sum(cholesky_decompose(m)) + sum(b);
}
generated quantities {
  real nb = 0;
  {
    matrix[0, 3] gm = rep_matrix(b[1], 0, 3);
    nb += sum(cholesky_decompose(gm));
    for (i in 1:2)
      nb += neg_binomial_2_lpmf(counts[i] | 2.0, 1.5);
  }
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: cholesky_decompose: needs a square matrix
// STANLI-LIT-DATA: {"counts": [1, 2]}
