// dims(), size(), num_elements(), rows() and cols() of parameters return the
// declared shape in every block and in a user function, on both engines.
// Each query reads only the shape; the values do not change it. The model
// block adds the integer sum of its queries to the target, so the log
// density at the origin is exactly that sum (the Jacobians below are zero
// there), and transformed parameters and generated quantities write the
// answers out. cholesky_factor_corr[3] has 3 unconstrained values but dims
// {3, 3}; dims(vector[n]) is {n, 1} and dims(row_vector[n]) is {1, n}, as in
// Stan Math. N = 3 keeps every array extent apart from the others, so a
// swapped axis changes an answer. dims_param_udf_o0 keeps a user function
// as a call.
functions {
  int shape_sum(vector x, matrix y, array[] vector z) {
    vector[3] unassigned;
    array[2] int dx = dims(x);
    array[2] int dy = dims(y);
    array[3] int dz = dims(z);
    int n = dx[1] + dx[2] + dy[1] + dy[2] + dz[1] + dz[2] + dz[3]
            + size(unassigned) + num_elements(y) + rows(y) + cols(y);
    unassigned = x;
    return n;
  }
}
data {
  int N;
}
parameters {
  real a;
  vector[3] v;
  row_vector[2] r;
  matrix[2, 3] m;
  array[N] vector[2] av;
  array[2, N] real ar;
  cholesky_factor_corr[3] L;
}
transformed parameters {
  // Integers cannot be transformed parameters, so the answers are reals.
  vector[3] t;
  array[2] real d_t = dims(t);
  array[2] real d_v = dims(v);
  array[2] real d_r = dims(r);
  array[2] real d_m = dims(m);
  array[3] real d_av = dims(av);
  array[2] real d_ar = dims(ar);
  array[2] real d_L = dims(L);
  real n_a = size(dims(a));
  real counts = size(m) + num_elements(m) + rows(m) + cols(m) + rows(v)
                + cols(v) + rows(r) + cols(r) + size(av) + num_elements(av)
                + size(ar) + num_elements(ar) + rows(L) + cols(L);
  t = v;
}
model {
  matrix[2, 3] lm;
  array[2] int d_lm = dims(lm);
  array[2] int d_v2 = dims(v);
  array[3] int d_av2 = dims(av);
  array[2] int d_ar2 = dims(ar);
  array[2] int d_L2 = dims(L);
  int shapes = d_lm[1] + d_lm[2] + d_v2[1] + d_v2[2] + d_av2[1] + d_av2[2]
               + d_av2[3] + d_ar2[1] + d_ar2[2] + d_L2[1] + d_L2[2]
               + size(dims(a)) + num_elements(lm) + shape_sum(v, m, av)
               + dims(av[1])[1] * 10 + dims(m[1])[2] + size(dims(ar[1]))
               + dims(ar[1])[1] + size(m[1]);
  lm = m;
  for (i in 1:dims(m)[1])
    for (j in 1:dims(m)[2])
      target += -0.5 * square(lm[i, j]);
  target += -0.5 * (square(a) + dot_self(v) + dot_self(r));
  for (x in av)
    target += -0.5 * dot_self(x);
  target += -0.5 * dot_self(to_vector(to_array_1d(ar)));
  target += shapes;
}
generated quantities {
  matrix[2, 3] g;
  array[2] int g_g = dims(g);
  array[2] int g_v = dims(v);
  array[2] int g_r = dims(r);
  array[3] int g_av = dims(av);
  array[2] int g_ar = dims(ar);
  array[2] int g_L = dims(L);
  int g_a = size(dims(a));
  int g_sum = shape_sum(v, m, av);
  array[2] int g_s1 = dims(av[2]);
  array[2] int g_s2 = dims(m[:, 2]);
  array[1] int g_s3 = dims(ar[2]);
  g = m;
}
