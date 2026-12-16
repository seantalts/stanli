// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL lub_constrain: lb is 1, but must be less than nan
// STANLI-LIT-DATA: {"lo": 1, "hi": "NaN"}
data { real lo; real hi; }
parameters { real<lower=lo, upper=hi> v; }
model { v ~ normal(0, 1); }
