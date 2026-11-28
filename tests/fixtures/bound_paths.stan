// The callable bound transforms in the graph and in a branch on a parameter,
// which runs in an island. tests/test_lower.cpp checks that both copies, and
// the interpreter's write_array, give the same bits: a scalar and a
// container longer than eight, general bounds and bounds -c and c, values
// near zero and in the tails.
parameters {
  real probe;
  vector[12] v;
  real s;
}
transformed parameters {
  vector[12] g_sym = lower_upper_bound_jacobian(v, -1, 1);
  vector[12] g_gen = lower_upper_bound_jacobian(v, -0.5, 2);
  real g_sym1 = lower_upper_bound_jacobian(s, -1, 1);
  real g_gen1 = lower_upper_bound_jacobian(s, -0.5, 2);
  vector[12] g_low = lower_bound_jacobian(v, 0.5);
  vector[12] g_up = upper_bound_jacobian(v, 0.5);
  vector[12] g_off = offset_multiplier_jacobian(v, 0.5, 1.5);
  vector[12] b_sym = rep_vector(0, 12);
  vector[12] b_gen = rep_vector(0, 12);
  real b_sym1 = 0;
  real b_gen1 = 0;
  vector[12] b_low = rep_vector(0, 12);
  vector[12] b_up = rep_vector(0, 12);
  vector[12] b_off = rep_vector(0, 12);
  if (probe > 0) {
    b_sym = lower_upper_bound_jacobian(v, -1, 1);
    b_gen = lower_upper_bound_jacobian(v, -0.5, 2);
    b_sym1 = lower_upper_bound_jacobian(s, -1, 1);
    b_gen1 = lower_upper_bound_jacobian(s, -0.5, 2);
    b_low = lower_bound_jacobian(v, 0.5);
    b_up = upper_bound_jacobian(v, 0.5);
    b_off = offset_multiplier_jacobian(v, 0.5, 1.5);
  }
}
model {
  probe ~ normal(0, 1);
  v ~ normal(0, 1);
  s ~ normal(0, 1);
}
