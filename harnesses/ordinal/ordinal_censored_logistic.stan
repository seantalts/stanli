// Cumulative logit regression for an ordinal outcome with k levels, cluster
// intercepts, and censoring. Written for stanli's benchmarks (BSD-3-Clause).
//
// The model and the data are those of ordinal_censored_probit.stan with the
// logistic link: P(Y >= j) = inv_logit(alpha[j - 1] + eta) and
// alpha[j - 1] = logit(P(Y >= j)). The likelihood is vectorized: the rows
// with an upper cut (hi[n] > 0) take log_inv_logit_diff, and the others
// log_inv_logit.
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
transformed data {
  int n_two = 0;
  for (n in 1:N) n_two += hi[n] > 0;
  array[n_two] int two;
  array[N - n_two] int one;
  {
    int a = 1;
    int b = 1;
    for (n in 1:N) {
      if (hi[n] > 0) {
        two[a] = n;
        a += 1;
      } else {
        one[b] = n;
        b += 1;
      }
    }
  }
  vector[N - n_two] sign_one = to_vector(tail[one]);
}
parameters {
  simplex[k] pi;
  vector[p] beta;
  real<lower=0> sigma_c;
  vector[Nc] z_c;
}
transformed parameters {
  // P(Y >= j) summed from the top level down, as in the probit model.
  vector[k - 1] alpha = logit(reverse(cumulative_sum(reverse(pi[2:k]))));
  vector[N] log_lik;
  {
    vector[N] eta = X * beta + sigma_c * z_c[cluster];
    log_lik[two] = log_inv_logit_diff(alpha[lo[two]] + eta[two],
                                      alpha[hi[two]] + eta[two]);
    log_lik[one] = log_inv_logit(sign_one .* (alpha[lo[one]] + eta[one]));
  }
}
model {
  pi ~ dirichlet(rep_vector(1, k));
  beta ~ normal(0, 2.5);
  sigma_c ~ exponential(1);
  z_c ~ std_normal();
  target += sum(log_lik);
}
