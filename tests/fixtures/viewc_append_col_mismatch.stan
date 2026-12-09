parameters { vector[2] a; vector[3] b; }
model { target += sum(append_col(a, b)); }

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL append_col: rows of A (2) and rows of B (3) must match in size
