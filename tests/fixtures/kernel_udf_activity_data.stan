// kernel_udf_activity.stan with the formals that receive data declared
// data.
functions {
  real kernels(data vector x, data matrix A, data array[] real r,
               data real s, vector v) {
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
