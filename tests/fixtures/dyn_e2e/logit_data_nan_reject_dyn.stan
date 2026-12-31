data {
  array[2] int y;
}
transformed data {
  vector[3] beta_nan = [0.1, not_a_number(), 0.3]';
}
parameters {
  real theta;
}
model {
  theta ~ std_normal();
  target += categorical_logit_lpmf(y | beta_nan);
}
