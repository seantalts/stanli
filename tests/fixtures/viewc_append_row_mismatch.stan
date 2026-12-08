parameters { row_vector[2] a; row_vector[3] b; }
model { target += sum(append_row(a, b)); }

// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL append_row: columns of A (2) and columns of B (3) must match in size
