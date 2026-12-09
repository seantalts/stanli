parameters { vector[2] v; }
model {
  matrix[3, 2] M = rep_matrix(0.0, 3, 2);
  M[:, 1] = v;
  target += sum(M);
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL vector[omni] assign: assigning variable M (3) and right hand side (2) must match in size
