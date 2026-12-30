data { int g_in; int nk_in; array[6] int b; array[6] int keep; }
parameters { array[2] vector[6] xs; vector[6] a; }
model {
  int g = g_in; int nk = nk_in;
  if (a[1] > 1e9) { g = 1; nk = 1; }
  target += sum(exp(xs[g][keep[1:nk]])) + sum(exp(a[b[keep[1:nk]]]));
}
