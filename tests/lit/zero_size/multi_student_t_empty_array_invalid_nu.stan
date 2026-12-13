// STANLI-LIT-EXPECT: EVAL_FAIL
// STANLI-LIT-DATA: {"nu": -1}
// Stan Math checks nu before it returns 0 for an empty array of outcomes.
data {
  array[0] vector[2] y;
  real nu;
}
parameters {
  vector[2] mu;
  cov_matrix[2] S;
}
model {
  y ~ multi_student_t(nu, mu, S);
  mu ~ normal(0, 1);
}
