// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL lub_constrain: lb is 1, but must be less than 0.000000
// STANLI-LIT-DATA: {"lo": 1, "hi": 0}
// Data bounds are checked when the model is prepared. Invalid ones still
// fail at evaluation, with Stan's message.
data { real lo; real hi; }
parameters { real<lower=lo, upper=hi> v; }
model { v ~ normal(0, 1); }
