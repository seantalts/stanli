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
  real dens(vector y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma) + student_t_lpdf(y | 4, mu, sigma);
  }
  void add_lp(vector x, real s, vector v) {
    vector[3] scaled = x * s;
    target += dot_product(scaled, v);
    x ~ normal(v[1], s);
  }
  real local_sum(vector x, real s) {
    vector[3] scaled = x * s;
    return sum(scaled) + max(scaled) + prod(scaled);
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
  target += dens(x, v[1], 1.5);
  add_lp(x, 1.5, v);
  target += local_sum(x, 1.5) * v[2];
}
