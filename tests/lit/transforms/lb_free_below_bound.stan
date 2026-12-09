// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL lb_free: Lower bounded variable[1] is
parameters {
  vector[2] p;
}
transformed parameters {
  vector[2] t = lower_bound_unconstrain(-exp(p), 0);
}
model {
  p ~ normal(0, 1);
}
