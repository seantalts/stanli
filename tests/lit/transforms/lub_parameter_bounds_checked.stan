// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL lub_constrain: lb is
// Bounds that depend on a parameter are checked on every evaluation.
parameters { real a; real<lower=a, upper=a - 1> v; }
model { a ~ normal(0, 1); v ~ normal(0, 1); }
