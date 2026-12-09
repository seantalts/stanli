// cat.stan with a generated categorical density of a random outcome. The
// runtime outcome is not a compile-time integer payload; write_array once ran
// in the MIR interpreter and now lowers to StanLIR (tests/test_capi.cpp).
data {
  int<lower=1> K;
  int<lower=1, upper=K> y;
  array[3] int<lower=1, upper=K> ys;
}
parameters {
  simplex[K] theta;
}
model {
  target += categorical_lpmf(y | theta);
  target += categorical_lpmf(ys | theta);
}
generated quantities {
  real categorical_value = categorical_lpmf(binomial_rng(1, 1.0) | theta);
}
