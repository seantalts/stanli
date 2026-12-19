// A model with matrix callouts and a While whose condition reads only data
// and a trip-local counter. Its While stays in the parent (never inside an
// OP_PAR_FOR child) while the independent loops outline (test_parfor_loops).
data {
  int<lower=1> N;
  array[N] vector[3] x;
  array[N] int<lower=0> steps;
}
parameters {
  cholesky_factor_corr[3] L;
  vector[3] m;
  vector<lower=0>[3] tau;
}
model {
  L ~ lkj_corr_cholesky(2);
  m ~ normal(0, 1);
  tau ~ lognormal(0, 0.5);
  for (n in 1:N) {
    matrix[3, 3] Ln = diag_pre_multiply(tau, L);
    vector[3] z = mdivide_left_tri_low(Ln, x[n] - m);
    real acc = 0;
    int i = 0;
    while (i < steps[n]) {
      acc += dot_self(z) / (i + 1);
      i += 1;
    }
    target += multi_normal_cholesky_lpdf(x[n] | m, Ln) - 1e-3 * acc;
  }
}
