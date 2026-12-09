// Library calls in a function whose formals are not declared data, called
// with data and parameters. kernel_udf_activity_data.stan declares the
// formals that receive data data.
functions {
  real kernels(vector x, matrix A, array[] real r, real s, vector v) {
    real total = sum(A \ v) + sum(v' / A) + sum(A * v) + sum(x' * A);
    total += fmax(s, v[1]) + fmin(v[2], s) + pow(s, v[1]) + pow(v[2], s);
    total += dot_product(x, v) + dot_product(to_vector(r), v) + sum(x .* v);
    total += sum(diag_pre_multiply(x, A) * v) + quad_form(A, v);
    total += sum(columns_dot_product(A, rep_matrix(v, 3)));
    total += log_sum_exp(x + v) + sum(append_row(x, v));
    return total;
  }
}
data {
  vector[3] x;
  matrix[3, 3] A;
  array[3] real r;
}
parameters {
  vector<lower=0>[3] v;
}
model {
  v ~ lognormal(0, 1);
  target += kernels(x, A, r, 1.5, v);
}
