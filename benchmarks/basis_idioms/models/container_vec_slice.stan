data {
  int<lower=1> N;
  int<lower=1, upper=N> start_idx;
  int<lower=1, upper=N> seg_len;
  vector[seg_len] y;
}
parameters {
  vector[N] x;
  real<lower=0> sigma;
}
model {
  vector[seg_len] s = segment(x, start_idx, seg_len);
  y ~ normal(s, sigma);
  x ~ std_normal();
  sigma ~ exponential(1);
}
