// A partial credit model, as gpcm_latent_reg_irt: each item has its own
// number of thresholds, so lowering unrolls the loop over responses, and
// pass_reroll_densities batches the trips of each width into rows that
// pass_fuse_categorical_glm rewrites as one categorical_logit_glm per item.
functions {
  real pcm(int y, real theta, vector beta) {
    vector[rows(beta) + 1] unsummed;
    vector[rows(beta) + 1] probs;
    unsummed = append_row(rep_vector(0.0, 1), theta - beta);
    probs = softmax(cumulative_sum(unsummed));
    return categorical_lpmf(y + 1 | probs);
  }
}
data {
  int<lower=1> I;
  int<lower=1> J;
  int<lower=1> N;
  array[N] int<lower=1, upper=I> ii;
  array[N] int<lower=1, upper=J> jj;
  array[N] int<lower=0> y;
}
transformed data {
  array[I] int m = rep_array(0, I);
  array[I] int pos;
  for (n in 1 : N) {
    if (y[n] > m[ii[n]]) {
      m[ii[n]] = y[n];
    }
  }
  pos[1] = 1;
  for (i in 2 : I) {
    pos[i] = m[i - 1] + pos[i - 1];
  }
}
parameters {
  vector<lower=0>[I] alpha;
  vector[sum(m)] beta;
  vector[J] theta;
}
model {
  alpha ~ lognormal(1, 1);
  beta ~ normal(0, 3);
  theta ~ normal(0, 1);
  for (n in 1 : N) {
    target += pcm(y[n], theta[jj[n]] .* alpha[ii[n]],
                  segment(beta, pos[ii[n]], m[ii[n]]));
  }
}
