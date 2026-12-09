parameters { real y; }
model {
  vector[2] a = rep_vector(y, 2);
  a[1:0] = rep_vector(y, 1);
  target += a[1];
  y ~ normal(0, 1);
}

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL vector[negative_min_max] assign: assigning variable a (0) and right hand side (1) must match in size
