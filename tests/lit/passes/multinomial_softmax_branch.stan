// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 2, "K": 3, "Y": [[1, 0, 4], [2, 3, 0]]}
// STANLI-LIT-DUMP: bounded_log_prob:lower
// A branch on a parameter runs as a StanLIR program, which fuses the
// softmax into the multinomial and passes the coefficient as a second operand.
// STANLI-LIT-CHECK-NOT: OP_SOFTMAX
// STANLI-LIT-CHECK: call_kernel   v{{[0-9]+}} <- v{{[0-9]+}} v{{[0-9]+}} OP_MULTINOMIAL_SOFTMAX_LPMF
// STANLI-LIT-CHECK: call_kernel   v{{[0-9]+}} <- v{{[0-9]+}} v{{[0-9]+}} OP_MULTINOMIAL_SOFTMAX_LPMF
data { int N; int K; array[N, K] int Y; }
parameters { array[N] vector[K] mu; real s; }
model {
  s ~ normal(0, 1);
  for (n in 1:N) {
    mu[n] ~ normal(0, 1);
    if (s > -100) {
      target += multinomial_lpmf(Y[n] | softmax(mu[n]));
      target += multinomial_lpmf(Y[n] | softmax(mu[n] * s));
    }
  }
}
