// log_prob fails to lower while write_array lowers cleanly: cholesky_decompose
// requires a square matrix, which lowering refuses.
parameters { row_vector[2] a; row_vector[3] b; }
model {
  matrix[0, 3] m = rep_matrix(a[1], 0, 3);
  target += sum(cholesky_decompose(m)) + sum(b);
}
generated quantities { real s = sum(a) + sum(b); }

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: cholesky_decompose: needs a square matrix
