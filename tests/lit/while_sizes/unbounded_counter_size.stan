// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL
// STANLI-LIT-DATA: {"N": 3}
// Under dynamic containers, a while-grown counter sizing a vector compiles and
// executes. Starting near INT32_MAX exercises wraparound to a negative extent
// without spinning 2^31 iterations in CI.
data {
  int N;
}
parameters {
  vector[N] mu;
}
model {
  int k = 2147483640;
  while (k >= 0) k += 1;
  vector[k] z = mu[1 : 1];
  z ~ normal(0, 1);
}
