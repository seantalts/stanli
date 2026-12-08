// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"N": 3, "last": [2, 3, 5]}
// Its checks of the legacy graph engine's pass dumps were removed with
// that engine; the case now checks the result only.
// The shape of cell_prob in examplemodels_mr_ss. The data never selects
// pr[6], so the store of 1 - sum(...) into it is never read. The store, the
// sum and the slice that feeds it are dropped after reroll, in the
// elide_stores stage.
functions {
  real cell(vector s, int last) {
    vector[6] pr;
    for (j in 1 : 5) pr[j] = s[j] * (1 - s[j]);
    pr[6] = 1 - sum(pr[1 : 5]);
    return pr[last];
  }
}
data {
  int N;
  array[N] int<lower=1, upper=6> last;
}
parameters {
  vector<lower=0, upper=1>[6] s;
}
model {
  for (i in 1 : N) target += cell(s, last[i]);
}
