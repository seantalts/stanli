model {
  matrix[0, 3] M = rep_matrix(0.0, 0, 3);
  target += sum(eigenvalues_sym(M));
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: eigenvalues_sym: needs a square matrix
