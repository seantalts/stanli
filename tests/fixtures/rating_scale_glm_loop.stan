// A rating scale model, as grsm_latent_reg_irt: a rolled loop whose trips
// call rsm. pass_fuse_categorical_glm rewrites the trips' rows, which
// vectorize_loops makes, as one categorical_logit_glm call.
functions {
  real rsm(int y, real theta, real beta, vector kappa) {
    vector[rows(kappa) + 1] unsummed;
    vector[rows(kappa) + 1] probs;
    unsummed = append_row(rep_vector(0, 1), theta - beta - kappa);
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
  int m = max(y);
}
parameters {
  vector<lower=0>[I] alpha;
  vector[I] beta;
  vector[m] kappa;
  vector[J] theta;
}
model {
  alpha ~ lognormal(1, 1);
  beta ~ normal(0, 3);
  kappa ~ normal(0, 3);
  theta ~ normal(0, 1);
  for (n in 1 : N) {
    target += rsm(y[n], theta[jj[n]] .* alpha[ii[n]], beta[ii[n]], kappa);
  }
}
