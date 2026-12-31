data {
  array[3] int ns_cat;
  array[3] int ns_mn_zero;
}
transformed data {
  vector[3] beta_pos = [positive_infinity(), 0.0, positive_infinity()]';
  vector[3] beta_neg = [negative_infinity(), 0.4, 2.1]';
  array[0] int empty_ns = rep_array(0, 0);
}
parameters {
  real theta;
}
model {
  theta ~ std_normal();
  target += categorical_logit_lpmf(ns_cat | beta_pos);
  target += multinomial_logit_lpmf(ns_mn_zero | beta_neg);
}
generated quantities {
  real lp_cat_neg_miss = categorical_logit_lpmf({2, 3} | beta_neg);
  real lp_cat_pos_hit = categorical_logit_lpmf({1, 3} | beta_pos);
  real lp_mn_pos_hit = multinomial_logit_lpmf({2, 0, 1} | beta_pos);
  real lp_mn_neg_zero = multinomial_logit_lpmf(ns_mn_zero | beta_neg);
  real lp_cat_empty = categorical_logit_lpmf(empty_ns | beta_neg);
  real lp_mn_empty = multinomial_logit_lpmf(empty_ns | rep_vector(0.0, 0));
}
