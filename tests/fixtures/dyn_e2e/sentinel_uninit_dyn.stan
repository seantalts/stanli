data { int k_in; }
parameters { real flag; }
model {
  int k = k_in; if (flag > 1e9) k = 3;
  vector[k] v;
  matrix[k, k] M;
  array[k] int ai;
  v[1] = 0.0; M[1, 1] = 0.0; ai[1] = 0;
  target += is_nan(v[2]) + is_nan(M[2, 2]) + (ai[2] == (-2147483647 - 1) ? 1.0 : 0.0);
}
