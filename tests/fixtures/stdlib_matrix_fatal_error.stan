// test_stdlib_matrix: a user function's fatal_error() stays a FatalError
// when its result is an argument of a density in runtime/stdlib/matrix,
// whose own fatal_error() raises std::invalid_argument. gen_fixtures.py
// runs no stanc passes on it, so that `checked` reaches stanli's lowering
// as a function.
functions {
  matrix checked(matrix L, real eta) {
    if (L[1, 1] > 1 || eta > 5)
      fatal_error("checked: L[1, 1] is ", L[1, 1], " and eta is ", eta);
    return L;
  }
}
data {
  matrix[2, 2] L;
}
parameters {
  real eta;
}
model {
  target += lkj_corr_cholesky_lpdf(checked(L, eta) | eta);
}
