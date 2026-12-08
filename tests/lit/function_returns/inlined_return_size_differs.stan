// STANLI-LIT: XFAIL
// STANLI-LIT-EXPECT: COMPILE_FAIL log_prob cannot be compiled: function returns values of different types
// As container_return_size_differs, but stanc inlines g, so the result is
// stanc's own unsized local.
functions {
  vector g(real c) {
    if (c > 0) return rep_vector(1, 2);
    return rep_vector(2, 3);
  }
}
parameters {
  real mu;
}
model {
  mu ~ normal(0, 1);
  target += sum(g(-mu)) * mu;
}
