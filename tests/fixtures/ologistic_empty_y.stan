data {
  array[0] int y;
}
parameters {
  vector[0] lambda;
  ordered[2] c;
}
model {
  target += ordered_logistic_lpmf(y | lambda, c);
}
