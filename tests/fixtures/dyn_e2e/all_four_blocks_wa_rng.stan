data { int N; array[N] int cond; }
transformed data {
  array[N] int td_keep = rep_array(0, N);
  int td_nk = 0;
  for (i in 1:N) if (cond[i]) { td_nk += 1; td_keep[td_nk] = i; }
}
parameters { vector[N] z; real<lower=0> sigma; }
transformed parameters {
  real tp_sum;
  {
    int tp_k = (z[1] > 0.0) ? 3 : 2;
    vector[tp_k] tp_slice = z[1:tp_k];
    tp_sum = sum(tp_slice);
  }
}
model {
  target += normal_lpdf(z[td_keep[1:td_nk]] | 0.0, sigma) + tp_sum;
  target += normal_lpdf(z | 0.0, 2.0) + exponential_lpdf(sigma | 1.0);
}
generated quantities {
  int gq_k = (sigma > 1.0) ? 2 : 3;
  real gq_mean = mean(z[1:gq_k]);
  real gq_draw = normal_rng(gq_mean, sigma);
}
