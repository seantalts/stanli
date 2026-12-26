// log_prob fails to lower while write_array lowers cleanly: the extent of
// `c` depends on a parameter, which the lowering refuses.
parameters { row_vector[2] a; row_vector[3] b; }
model {
  int n = 2;
  while (a[1] > n) n += 1;
  vector[n] c = rep_vector(a[1], n);
  target += sum(c) + sum(b);
}
generated quantities { real s = sum(a) + sum(b); }

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: an extent or index is not an integer known at compile time: n
