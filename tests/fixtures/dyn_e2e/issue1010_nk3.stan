data { int N; array[N] int cond; }
parameters { vector[N] y; vector[N] mu; real<lower=0> sigma; }
model {
  array[N] int keep = rep_array(0, N);
  int nk = 0;
  for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; }
  y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
  target += normal_lpdf(y | 0, 2) + normal_lpdf(mu | 0, 2) + exponential_lpdf(sigma | 1);
}
