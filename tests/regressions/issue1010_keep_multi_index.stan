data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real m;
}
model {
  array[N] int keep = rep_array(0, N);
  int nk = 0;
  for (k in 1:N) {
    if (y[k] > m) {
      nk += 1;
      keep[nk] = k;
    }
  }
  target += sum(y[keep[1:nk]] - m);
}
