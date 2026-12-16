// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL lub_constrain: lb[2] is 1, but must be less than 0.500000
// STANLI-LIT-DATA: {"N": 3, "lo": [0, 1, 2], "hi": [1, 0.5, 3]}
data { int N; vector[N] lo; vector[N] hi; }
parameters { vector<lower=lo, upper=hi>[N] v; }
model { v ~ normal(0, 1); }
