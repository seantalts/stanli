// Shape queries of parameters passed to a user function that stays a call
// (no stanc3 passes, as in the shipping pipeline, which leaves inlining to
// the runtime). The function loops over array arguments with foreach, which
// stanc3 bounds with FnLength, sizes a local from an argument, and queries
// slices of its arguments. Each row extent counts ten times, so a swapped
// axis changes the answer. The log density at the origin is exactly the
// function's answer, 94, and generated quantities write it out again.
functions {
  int shape_sum(vector x, row_vector y, matrix z, array[] vector w,
                array[,] real u) {
    int n = 0;
    vector[size(x)] unassigned;
    for (e in w)
      n += dims(e)[1] + dims(e)[2];
    for (row in u)
      n += size(row);
    n += dims(x)[1] + dims(x)[2] + dims(y)[1] + dims(y)[2]
         + dims(z)[1] * 10 + dims(z)[2] + size(dims(w)) + dims(w)[1]
         + dims(u)[1] * 10 + dims(u)[2] + dims(z[1])[2] + dims(w[1])[1]
         + rows(z) + cols(y) + num_elements(w) + size(unassigned);
    unassigned = x;
    return n;
  }
}
data {
  int N;
}
parameters {
  vector[4] v;
  row_vector[2] r;
  matrix[2, 3] m;
  array[N] vector[2] av;
  array[2, N] real ar;
}
model {
  target += -0.5 * (dot_self(v) + dot_self(r) + sum(square(m)));
  for (x in av)
    target += -0.5 * dot_self(x);
  for (row in ar)
    for (x in row)
      target += -0.5 * square(x);
  target += shape_sum(v, r, m, av, ar);
}
generated quantities {
  int s = shape_sum(v, r, m, av, ar);
}
