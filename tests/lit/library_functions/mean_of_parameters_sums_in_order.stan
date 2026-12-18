// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"d": [1e16, 1, -1e16, 1]}
// stanli's mean sums autodiff values and data alike in order, giving 0.25
// for both here. CmdStan sums data in Eigen's packets and gives 0.5 for d.
data {
  vector[4] d;
}
parameters {
  real t;
}
transformed parameters {
  vector[4] y = t * 0 + d;
}
model {
  if (mean(y) != 0.25) reject("mean(y) is ", mean(y));
  if (mean(d) != 0.25) reject("mean(d) is ", mean(d));
  t ~ normal(0, 1);
}
