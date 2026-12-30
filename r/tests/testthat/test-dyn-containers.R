test_that("dynamic-container models evaluate and sample", {
  skip_without_runtime()
  issue_code <- "
    data { int N; array[N] int cond; }
    parameters { vector[N] y; vector[N] mu; real<lower=0> sigma; }
    model {
      array[N] int keep = rep_array(0, N);
      int nk = 0;
      for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; }
      y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
      target += normal_lpdf(y | 0, 2) + normal_lpdf(mu | 0, 2) + exponential_lpdf(sigma | 1);
    }"
  issue_data <- list(N = 8L, cond = c(1L, 0L, 1L, 0L, 1L, 0L, 0L, 0L))
  m1 <- stanli_model(code = issue_code, data = issue_data)
  g1 <- log_prob_grad(m1, rep(0.1, m1$n_unconstrained))
  expect_true(is.finite(g1$lp))
  expect_true(all(is.finite(g1$grad)))
  fit1 <- sample_model(m1, chains = 1, warmup = 30, samples = 20, seed = 17, refresh = 0)
  expect_true(all(is.finite(fit1$draws)))
  expect_equal(dimnames(fit1$draws)[[3]], m1$columns)

  four_code <- "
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
    }"
  four_data <- list(N = 6L, cond = c(1L, 0L, 1L, 0L, 1L, 0L))
  m2 <- stanli_model(code = four_code, data = four_data)
  g2 <- log_prob_grad(m2, rep(0.1, m2$n_unconstrained))
  expect_true(is.finite(g2$lp))
  expect_true(all(is.finite(g2$grad)))
  fit2 <- sample_model(m2, chains = 1, warmup = 30, samples = 20, seed = 17, refresh = 0)
  expect_true(all(is.finite(fit2$draws)))
  expect_equal(dimnames(fit2$draws)[[3]], m2$columns)
})
