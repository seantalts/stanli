// Ternaries covering both guarded arms that must not evaluate the untaken
// branch and changepoint/generated-quantities branches in StanLIR.
data {
  int<lower=1> N;
  array[N] real x;
  vector[N] y;
  real big;
}
parameters {
  array[2] real beta;
  real xc;
  real theta;
}
model {
  vector[N] mu;
  // Every statement that reads beta comes before the loop, so its adjoint is
  // still zero when the loop's lanes reach it in the reverse sweep. CSE merges
  // the lanes' beta[k] index ops into one slot that sums the lanes before
  // adding to beta, so a nonzero adjoint there would round differently with
  // and without CSE, as it does for any loop over beta[k] * x[n].
  beta ~ normal(0, 1);
  theta ~ normal(0, 1);
  // The untaken arm overflows to +inf and then becomes NaN; neither its value
  // nor its adjoint may reach the result.
  target += (theta > -50) ? -theta : (beta[2] + big + big) - (big + big);
  // log can poison an adjoint (0 * 1 / theta at theta = 0): must not evaluate untaken arm.
  target += (theta > 1) ? log(theta) : -0.5 * theta;
  // Division by zero in the untaken arm: must not evaluate untaken arm.
  target += (theta > 0) ? 1 / (1 + theta) : 1 / theta;
  // A short-circuit condition: must preserve short-circuit evaluation.
  target += (theta > 0 && xc > 0) ? beta[1] : beta[2];
  // A changepoint: loop-carried ternary with indexed arms lowered to If branches.
  for (n in 1:N)
    mu[n] = ((x[n] < xc) ? beta[1] : beta[2]) * x[n];
  y ~ normal(mu, 1);
}
generated quantities {
  // write_array lowers the ternary to an If branch; the cross-path harness
  // compares its compiled output with the interpreter.
  real pick = (xc < 0) ? beta[1] : -beta[2];
}
