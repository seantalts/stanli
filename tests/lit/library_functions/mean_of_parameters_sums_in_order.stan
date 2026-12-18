// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"d": [1e16, 1, -1e16, 1]}
// The mean of autodiff values sums them in order, as Stan Math's does, and
// gives 0.25 here. The mean of data is compensated and gives the exact 0.5,
// as CmdStan's Eigen packets do for these values.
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
  if (mean(d) != 0.5) reject("mean(d) is ", mean(d));
  t ~ normal(0, 1);
}
