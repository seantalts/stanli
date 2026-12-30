data { int N; int nk_in; array[N] int keep; }
parameters { vector[N] y; vector[N] mu; real<lower=0> sigma; }
model {
  int nk = nk_in; if (y[1] > 1e9) nk = 1;
  y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
}
