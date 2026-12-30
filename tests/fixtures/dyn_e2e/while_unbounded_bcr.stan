functions {
  real run_dyn(real x, int target_n, int stop_at) {
    int k = 1;
    while (k < target_n) k *= 2;
    vector[k] v = rep_vector(x, k);
    int i = 0;
    real acc = 0.0;
    while (i < k) {
      i += 1;
      if (i == 3) continue;
      acc += v[i] * i;
      if (i == stop_at) return acc;
      if (i == 6) break;
    }
    return acc;
  }
}
data { int target_n_in; int stop_in; }
parameters { real x; }
model {
  int tn = target_n_in; if (x > 1e9) tn = target_n_in + 1;
  int st = stop_in; if (x > 1e9) st = stop_in - 1;
  target += run_dyn(x, tn, st);
}
