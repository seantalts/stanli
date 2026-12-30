data { int N; int s; int e; int n; }
parameters { vector[3] y0; vector[3] mu0; real<lower=0> d1; real r; real<lower=0> d2; }
model {
  vector[N] y = rep_vector(0.0, N);
  vector[N] mu = rep_vector(0.0, N);
  for (i in 1:3) { y[s + i - 1] = y0[i]; mu[s + i - 1] = mu0[i]; }
  matrix[n, n] L = [[d1, 0.0, 0.0], [r, d2, 0.0], [0.1 * r, 0.2 * r, 1.0]];
  int lo = s; int hi = e;
  if (d1 > 1e9) { lo = 1; hi = n; }
  target += multi_normal_cholesky_lpdf(y[lo:hi] | mu[lo:hi], L[1:n, 1:n]);
  target += sum(mdivide_left_tri_low(L, y[lo:hi]));
}
