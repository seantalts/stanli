data { int n_in; int nk_in; array[6] int keep; }
parameters { vector[6] y; vector[6] rhs; }
model {
  int n = n_in; int nk = nk_in;
  if (y[1] > 1e9) { n = 4; nk = 1; }
  vector[6] a = y;
  a[2:n] = a[1:(n - 1)];
  vector[6] b = y;
  b[1:(n - 1)] = b[2:n];
  vector[6] c = y;
  c[keep[1:nk]] = rhs[1:nk];
  vector[6] d = y;
  d[keep[1:nk]] += rhs[1:nk];
  target += sum(square(a)) + sum(square(b)) + sum(square(c)) + sum(square(d));
}
