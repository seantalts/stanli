data { int k1_in; int k2_in; }
parameters { vector[4] a; row_vector[4] b; }
model {
  int k1 = k1_in; int k2 = k2_in;
  if (a[1] > 1e9) { k1 = 1; k2 = 1; }
  vector[k1 + k2] vr = append_row(a[1:k1], a[1:k2]);
  row_vector[k1 + k2] vc = append_col(b[1:k1], b[1:k2]);
  array[k1] real r1;
  array[k2] real r2;
  for (i in 1:k1) r1[i] = a[i];
  for (i in 1:k2) r2[i] = b[i];
  real acc = 0.0;
  for (val in append_array(r1, r2)) acc += val * 0.5;
  target += sum(vr) + sum(vc) + acc;
}
