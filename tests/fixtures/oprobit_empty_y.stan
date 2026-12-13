data {
  array[0] int y;
}
parameters {
  real lambda;
  ordered[2] c;
}
model {
  target += ordered_probit_lpmf(y | lambda, c);
}
