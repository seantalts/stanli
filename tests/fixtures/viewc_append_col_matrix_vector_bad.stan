parameters { matrix[2, 2] M; vector[3] v; }
model { target += sum(append_col(M, v)); }

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL append_col: rows of A (2) and rows of B (3) must match in size
