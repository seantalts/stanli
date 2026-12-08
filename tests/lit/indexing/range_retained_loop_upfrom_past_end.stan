// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: EVAL_FAIL vector[min] indexing: accessing element out of range. index 4 out of range; expecting index to be between 1 and 3
// STANLI-LIT-DATA: {"K": 4}
data { int K; }
parameters { real theta; }
model {
  vector[3] v = [1, 2, 3]';
  array[3] real a = {1, 2, 3};
  real s = 0;
  for (i in 1:40) {
    if (theta > i - 100) s += sum(v[K:]) + sum(a[K + 1:]);
  }
  target += -s;
  theta ~ normal(0, 1);
}
