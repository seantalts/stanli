// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"skip":[0,1,0,1,0,0,1,0,1,0,1,1,0,0,1,1,0,0,0,0,0,1,0,0,1,1,0,0,1,0,0,0,0,1,1,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,1,1,1,0,1,1,0,0,1,0,0,0,0,0,0,0,0,0,0,1],"y":[2,2,3,3,0,7,9,2,4,4,0,2,6,8,5,9,9,5,2,8,9,0,7,8,6,6,6,6,1,7,6,0,3,1,3,7,2,1,5,9,0,1,0,9,2,8,1,5,9,0,1,3,9,6,2,4,5,9,5,7,1,1,7,7,7,7,4,1,2,1,5,4,7,2,8,0,3,8,5,2,8,0,8,4,1,4,8,5,2,5,3,8,8,8,5,3,9,3,3,6],"x":[0,0,1,1,0,0,1,1,0,0,1,1,1,0,0,0,1,0,0,0,0,1,0,1,1,1,1,1,1,0,1,0,0,0,1,0,1,1,1,1,1,1,1,0,1,0,1,0,1,0,0,1,1,0,0,1,1,0,1,0,1,0,0,1,1,1,0,0,0,1,1,1,0,0,1,0,0,0,0,0,1,1,1,0,0,1,1,1,0,1,1,1,1,0,1,1,0,1,1,1]}
// STANLI-LIT-DUMP: log_prob:reduce
// STANLI-LIT-CHECK: ops=14 slots=
// STANLI-LIT-CHECK: s{{[0-9]+}}[{{(6[4-9]|[7-9][0-9]|100)}}] = EXPV
// Only the lanes with skip[i] == 0 read lambda afterwards. Dropping the
// stores of the other lanes before reroll left gaps in the lambda loop, and
// reroll emitted 194 ops with runs of scalar EXPV instead of one vector EXPV.
// The shape is ch15_m15_8 from tests/rethinking.
data {
  array[100] int<lower=0, upper=1> skip;
  array[100] int<lower=0> y;
  array[100] int x;
}
parameters {
  real a;
  real b;
}
model {
  vector[100] lambda;
  a ~ normal(0, 1);
  b ~ normal(0, 0.5);
  for (i in 1 : 100) {
    lambda[i] = a + b * x[i];
    lambda[i] = exp(lambda[i]);
  }
  for (i in 1 : 100)
    if (skip[i] == 0) y[i] ~ poisson(lambda[i]);
}
