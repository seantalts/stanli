// STANLI-LIT: PASS
// STANLI-LIT-EXPECT: OK
// STANLI-LIT-DATA: {"n": 3}
// Integer division stays integer where it is promoted to real: the bound
// is -1 / 2 = 0 and the location 7 / 2 = 3. Real division would reject.
data {
  int n;
}
parameters {
  real<lower=-1 / (n - 1), upper=1> rho;
}
model {
  real lb = -1 / (n - 1);
  real mu = 7 / 2;
  if (lb != 0 || mu != 3) reject("integer division was promoted: ", lb, " ", mu);
  rho ~ normal(7 / 2, 1);
}
