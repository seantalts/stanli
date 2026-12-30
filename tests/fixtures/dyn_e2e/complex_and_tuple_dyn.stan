functions {
  tuple(vector, real) slice_pair(vector v, int lo, int hi) {
    vector[hi - lo + 1] s = v[lo:hi];
    return (s, sum(s));
  }
}
data { int lo_in; int hi_in; }
parameters { vector[5] x; }
model {
  int lo = lo_in; int hi = hi_in;
  if (x[1] > 1e9) { lo = 1; hi = 2; }
  tuple(vector[hi - lo + 1], real) tp = slice_pair(x, lo, hi);
  complex_vector[hi - lo + 1] cv = to_complex(tp.1, tp.1 * 0.5);
  target += sum(abs(cv)) + tp.2;
}
