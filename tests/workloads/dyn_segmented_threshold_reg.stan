// Continuous segmented (hinge/changepoint) regression with parameter-dependent
// dynamic vector and matrix subsetting over the active regime.
data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector[N] z;
  vector[N] y;
}
parameters {
  real alpha;
  vector[P] beta;
  real gamma;
  real<lower=-1.0, upper=1.0> tau;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 1);
  gamma ~ normal(0, 2);
  tau ~ normal(0, 0.5);
  sigma ~ exponential(1);

  array[N] int keep_hi;
  array[N] int keep_lo;
  int nk = 0;
  int nlo = 0;
  for (i in 1:N) {
    if (z[i] > tau) {
      nk += 1;
      keep_hi[nk] = i;
    } else {
      nlo += 1;
      keep_lo[nlo] = i;
    }
  }
  if (nlo > 0) {
    vector[nlo] mu_lo = alpha + X[keep_lo[1:nlo]] * beta;
    target += normal_lpdf(y[keep_lo[1:nlo]] | mu_lo, sigma);
  }
  if (nk > 0) {
    vector[nk] z_hi = z[keep_hi[1:nk]];
    vector[nk] mu_hi = alpha + X[keep_hi[1:nk]] * beta + gamma * (z_hi - tau);
    target += normal_lpdf(y[keep_hi[1:nk]] | mu_hi, sigma);
  }
}
