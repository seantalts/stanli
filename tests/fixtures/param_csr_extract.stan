data {
  vector[3] b;
}
parameters {
  vector[4] x;
}
model {
  matrix[2, 3] M = [[x[1] + 2.0, 0.0, x[2] - 3.0],
                    [0.0, x[3] + 4.0, x[4] + 5.0]];
  tuple(vector[4], array[4] int, array[3] int) t = csr_extract(M);
  vector[4] w = csr_extract_w(M);
  array[4] int v = csr_extract_v(M);
  array[3] int u = csr_extract_u(M);
  vector[2] y1 = csr_matrix_times_vector(2, 3, t.1, t.2, t.3, b);
  vector[2] y2 = csr_matrix_times_vector(2, 3, w, v, u, b);
  matrix[2, 3] D = csr_to_dense_matrix(2, 3, w, v, u);
  target += 0.25 * dot_self(y1) + 0.25 * dot_self(y2)
            + sum(square(D))
            + 0.01 * sum(to_vector(v))
            + 0.001 * sum(to_vector(u));
}
