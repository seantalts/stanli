// A Kalman filter in the shape of ctsem's loop, for test_stanlir_loops. Each
// subject's rows run through a 2-state continuous-time model. The row ranges,
// time steps and missing-value flags are data, so the per-row bookkeeping is
// data-only work that the loop engine can compute ahead. The matrix work
// depends on the parameters. A data-controlled while counts the observed
// components, a continue skips missing ones, and a break on the filtered
// state ends a subject early.
data {
  int<lower=1> S;
  int<lower=1> N;
  array[S] int<lower=1, upper=N> first;
  array[S] int<lower=1, upper=N> last;
  vector<lower=0>[N] dt;
  array[N, 2] real y;
  array[N, 2] int<lower=0, upper=1> seen;
}
parameters {
  real<upper=0> drift1;
  real drift21;
  real<upper=0> drift2;
  vector<lower=0>[2] diffusion;
  real<lower=0> noise;
  vector[2] init;
}
model {
  matrix[2, 2] drift = [[drift1, 0], [drift21, drift2]];
  for (s in 1:S) {
    vector[2] m = init;
    matrix[2, 2] P = diag_matrix(rep_vector(1, 2));
    for (i in first[s]:last[s]) {
      matrix[2, 2] F = matrix_exp(drift * dt[i]);
      m = F * m;
      P = quad_form_sym(P, F') + diag_matrix(diffusion * dt[i]);
      int observed = 0;
      int j = 1;
      while (j <= 2) {
        observed += seen[i, j];
        j += 1;
      }
      if (observed == 0) {
        continue;
      }
      for (k in 1:2) {
        if (seen[i, k] == 0) {
          continue;
        }
        real innovation = y[i, k] - m[k];
        real variance = P[k, k] + square(noise);
        vector[2] gain = P[:, k] / variance;
        m += gain * innovation;
        P -= gain * P[k, :];
        target += normal_lpdf(innovation | 0, sqrt(variance));
      }
      if (m[1] > 50) {
        break;
      }
    }
  }
  drift1 ~ normal(0, 1);
  drift21 ~ normal(0, 1);
  drift2 ~ normal(0, 1);
  diffusion ~ lognormal(0, 1);
  noise ~ lognormal(0, 1);
  init ~ normal(0, 2);
}
