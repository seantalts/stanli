parameters { real y; }
model {
  array[1] matrix[2, 3] a;
  matrix[3, 2] b = rep_matrix(y, 3, 2);
  a[1, :, :] = b;
  target += a[1, 1, 1];
  y ~ normal(0, 1);
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL matrix[omni] assign rows: assigning variable a (2) and right hand side rows (3) must match in size
