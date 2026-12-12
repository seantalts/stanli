// Cumulative probit regression for an ordinal outcome with k levels, cluster
// intercepts, and censoring. Written for stanli's benchmarks (BSD-3-Clause).
//
// P(Y >= j) = Phi(alpha[j - 1] + eta), where alpha comes from the level
// probabilities pi: alpha[j - 1] = inv_Phi(P(Y >= j)). Row n is one of:
//   hi[n] > 0:  lo[n] <= Y - 1 < hi[n], an exact level or an interval, with
//               log P = log(Phi(alpha[lo] + eta) - Phi(alpha[hi] + eta));
//   hi[n] = 0, tail[n] = 1:  Y > lo[n], log P = log Phi(alpha[lo] + eta);
//   hi[n] = 0, tail[n] = -1: Y <= lo[n], log P = log Phi(-(alpha[lo] + eta)).
// The likelihood is a scalar loop over the rows.
data {
  int<lower=1> N;
  int<lower=1> p;
  int<lower=3> k;
  int<lower=1> Nc;
  matrix[N, p] X;
  array[N] int<lower=1, upper=Nc> cluster;
  array[N] int<lower=1, upper=k - 1> lo;
  array[N] int<lower=0, upper=k - 1> hi;
  array[N] int<lower=-1, upper=1> tail;
}
parameters {
  simplex[k] pi;
  vector[p] beta;
  real<lower=0> sigma_c;
  vector[Nc] z_c;
}
transformed parameters {
  vector[k - 1] alpha;
  vector[N] log_lik;
  {
    // Sum from the top level down, so that P(Y >= j) keeps its relative
    // accuracy when it is small; 1 minus a running sum would lose it.
    real at_least = 0;
    for (j in 2:k) {
      at_least += pi[k + 2 - j];
      alpha[k + 1 - j] = inv_Phi(at_least);
    }
    vector[N] eta = X * beta + sigma_c * z_c[cluster];
    for (n in 1:N) {
      real e_lo = alpha[lo[n]] + eta[n];
      if (hi[n] > 0)
        log_lik[n] = log_diff_exp(std_normal_lcdf(e_lo),
                                  std_normal_lcdf(alpha[hi[n]] + eta[n]));
      else
        log_lik[n] = std_normal_lcdf(tail[n] * e_lo);
    }
  }
}
model {
  pi ~ dirichlet(rep_vector(1, k));
  beta ~ normal(0, 2.5);
  sigma_c ~ exponential(1);
  z_c ~ std_normal();
  target += sum(log_lik);
}
