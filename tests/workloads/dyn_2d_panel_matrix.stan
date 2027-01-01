// Continuous segmented dynamic panel regression exercising parameter-dependent
// 2D matrix allocation, 2D DynLoad/DynStore MA(1) recursion, and block column
// views inside loops.
data {
  int<lower=1> N;
  int<lower=1> T;
  int<lower=1> K;
  vector[N] z;
  matrix[N, K] X;
  matrix[N, T] Y;
}
parameters {
  real<lower=-1, upper=1> tau;
  vector[K] beta;
  real gamma;
  real<lower=0, upper=1> rho;
  real alpha;
  real<lower=0> sigma;
  real<lower=0> sigma_b;
}
model {
  tau ~ normal(0, 0.5);
  beta ~ normal(0, 1);
  gamma ~ normal(0, 1);
  rho ~ beta(2, 2);
  alpha ~ normal(0, 1);
  sigma ~ normal(0, 1);
  sigma_b ~ normal(0, 1);

  int nlo = 0;
  int nhi = 0;
  array[N] int keep_lo;
  array[N] int keep_hi;
  for (i in 1:N) {
    if (z[i] <= tau) {
      nlo += 1;
      keep_lo[nlo] = i;
    } else {
      nhi += 1;
      keep_hi[nhi] = i;
    }
  }

  real lp = 0;
  if (nlo > 0) {
    matrix[nlo, T] F_lo;
    matrix[nlo, T] Y_lo;
    matrix[nlo, K] X_lo;
    for (r in 1:nlo) {
      int idx = keep_lo[r];
      for (k in 1:K) {
        X_lo[r, k] = X[idx, k];
      }
      for (t in 1:T) {
        Y_lo[r, t] = Y[idx, t];
      }
    }
    vector[nlo] eta_lo = X_lo * beta;
    for (r in 1:nlo) {
      F_lo[r, 1] = alpha + eta_lo[r];
      for (t in 2:T) {
        F_lo[r, t] = alpha + eta_lo[r] + rho * (Y_lo[r, t - 1] - F_lo[r, t - 1]);
      }
    }
    for (t in 1:T) {
      matrix[nlo, 1] ft_m = block(F_lo, 1, t, nlo, 1);
      matrix[nlo, 1] yt_m = block(Y_lo, 1, t, nlo, 1);
      vector[nlo] ft = to_vector(ft_m);
      vector[nlo] yt = to_vector(yt_m);
      if (t == 1) {
        lp += normal_lpdf(yt | ft, sigma_b);
      } else {
        for (r in 1:nlo) {
          real resid = yt[r] - ft[r];
          lp += -0.5 * square(resid / sigma) - log(sigma);
        }
      }
    }
  }
  if (nhi > 0) {
    matrix[nhi, T] F_hi;
    matrix[nhi, T] Y_hi;
    matrix[nhi, K] X_hi;
    vector[nhi] hinge_hi;
    for (r in 1:nhi) {
      int idx = keep_hi[r];
      hinge_hi[r] = gamma * (z[idx] - tau);
      for (k in 1:K) {
        X_hi[r, k] = X[idx, k];
      }
      for (t in 1:T) {
        Y_hi[r, t] = Y[idx, t];
      }
    }
    vector[nhi] eta_hi = X_hi * beta + hinge_hi;
    for (r in 1:nhi) {
      F_hi[r, 1] = alpha + eta_hi[r];
      for (t in 2:T) {
        F_hi[r, t] = alpha + eta_hi[r] + rho * (Y_hi[r, t - 1] - F_hi[r, t - 1]);
      }
    }
    for (t in 1:T) {
      matrix[nhi, 1] ft_m = block(F_hi, 1, t, nhi, 1);
      matrix[nhi, 1] yt_m = block(Y_hi, 1, t, nhi, 1);
      vector[nhi] ft = to_vector(ft_m);
      vector[nhi] yt = to_vector(yt_m);
      if (t == 1) {
        lp += normal_lpdf(yt | ft, sigma_b);
      } else {
        for (r in 1:nhi) {
          real resid = yt[r] - ft[r];
          lp += -0.5 * square(resid / sigma) - log(sigma);
        }
      }
    }
  }
  target += lp;
}
