test_that("LOO matches the chain-aware matrix path and compares fits", {
  skip_without_runtime()
  skip_if_not_installed("loo")
  skip_if_not_installed("posterior")
  fit <- sample_model(log_lik_model(), chains = 4, warmup = 500, samples = 1000,
                      seed = 1, refresh = 0)
  ll <- stanli:::log_lik.stanli_fit(fit)
  if (requireNamespace("rstantools", quietly = TRUE))
    expect_identical(rstantools::log_lik(fit), ll)
  expect_true(is.array(ll))
  expect_false(inherits(ll, "draws"))
  expect_equal(unname(dim(ll)), c(1000L, 4L, 12L))
  expect_identical(dimnames(ll)[[3]], paste0("log_lik[", 1:12, "]"))
  expect_equal(unname(stanli:::log_lik.stanli_fit(fit, variable = "alternate")), unname(ll))
  expect_equal(unname(dim(stanli:::log_lik.stanli_fit(fit, variable = "scalar_ll"))),
               c(1000L, 4L, 1L))
  expect_error(stanli:::log_lik.stanli_fit(fit, variable = "missing"), "generated quantities block")
  expect_error(stanli:::log_lik.stanli_fit(fit, variable = "log"), "No variable 'log'")

  draws <- posterior::as_draws_matrix(posterior::as_draws_array(fit))
  mat <- as.matrix(draws[, paste0("log_lik[", 1:12, "]"), drop = FALSE])
  chain_id <- rep(1:4, each = 1000)
  expected <- loo::loo(mat, r_eff = loo::relative_eff(exp(mat), chain_id))
  expect_warning(actual <- loo::loo(fit), NA)
  expect_s3_class(actual, "psis_loo")
  expect_equal(actual$estimates, expected$estimates, tolerance = 1e-10)
  expect_equal(loo::loo(fit, variable = "alternate")$estimates,
               actual$estimates)
  expect_equal(loo::loo(fit, r_eff = rep(1, 12))$estimates,
               loo::loo(ll, r_eff = rep(1, 12))$estimates)
  second <- sample_model(log_lik_model(2), chains = 4, warmup = 500,
                         samples = 1000, seed = 2, refresh = 0)
  comparison <- loo::loo_compare(fit, second)
  expect_s3_class(comparison, "compare.loo")
  expect_equal(unname(as.matrix(comparison)),
               unname(as.matrix(loo::loo_compare(actual, loo::loo(second)))))
})

test_that("log likelihood retains singleton axes and excludes warmup", {
  skip_without_runtime()
  fit <- sample_model(log_lik_model(), chains = 1, warmup = 31, samples = 21,
                      thin = 2, save_warmup = TRUE, refresh = 0)
  expect_equal(unname(dim(stanli:::log_lik.stanli_fit(fit, "scalar_ll"))), c(11L, 1L, 1L))
  expect_equal(as.vector(stanli:::log_lik.stanli_fit(fit, "scalar_ll")),
               as.vector(fit$draws[17:27, , "scalar_ll"]))
  expect_error(stanli:::log_lik.stanli_fit(sample_model(es_model(), chains = 1, warmup = 10,
                                   samples = 10, refresh = 0)),
               "generated quantities block")
})

test_that("relative efficiency does not underflow for very negative log_lik", {
  skip_if_not_installed("loo")
  set.seed(4)
  base <- array(stats::rnorm(200 * 2 * 3, sd = 0.5), c(200L, 2L, 3L))
  ll <- base - 1000
  expect_true(all(exp(ll) == 0))
  r_eff <- stanli:::fit_loo_r_eff(ll)
  expect_true(all(is.finite(r_eff)))
  expect_equal(r_eff, loo::relative_eff(exp(base - 0.5)), tolerance = 1e-12)
  # A column without a finite maximum keeps loo's own answer.
  odd <- ll
  odd[, , 2L] <- -Inf
  expected <- suppressWarnings(loo::relative_eff(exp(odd)))
  got <- suppressWarnings(stanli:::fit_loo_r_eff(odd))
  expect_identical(is.finite(got[2L]), is.finite(expected[2L]))
  expect_equal(got[c(1L, 3L)], r_eff[c(1L, 3L)])
})

test_that("loo() and as_cstanfit()$loo() agree when log_lik is near -1000", {
  skip_without_runtime()
  skip_if_not_installed("loo")
  skip_if_not_installed("posterior")
  model <- stanli_model(code = "
    data { int N; vector[N] y; }
    parameters { real mu; }
    model { mu ~ normal(0, 1); y ~ normal(mu, 1); }
    generated quantities {
      vector[N] log_lik;
      for (n in 1:N) log_lik[n] = normal_lpdf(y[n] | mu, 1) - 1000;
    }", data = list(N = 6L, y = c(-0.4, 0.3, 1.2, -1.1, 0.8, 0.1)))
  fit <- sample_model(model, chains = 2, warmup = 200, samples = 300,
                      seed = 9, refresh = 0)
  expect_true(all(stanli:::log_lik.stanli_fit(fit) < -745))
  out <- loo::loo(fit)
  expect_true(all(is.finite(out$estimates)))
  expect_true(all(is.finite(out$diagnostics$pareto_k)))
  expect_true(all(is.finite(out$diagnostics$n_eff)))
  cstan <- as_cstanfit(fit)$loo()
  expect_equal(out$estimates, cstan$estimates, tolerance = 1e-12)
  expect_equal(out$diagnostics$pareto_k, cstan$diagnostics$pareto_k,
               tolerance = 1e-12)
  # Shifting log_lik by a constant leaves the relative efficiency alone.
  expect_equal(stanli:::fit_loo_r_eff(stanli:::log_lik.stanli_fit(fit)),
               stanli:::fit_loo_r_eff(stanli:::log_lik.stanli_fit(fit) + 1000), tolerance = 1e-12)
})

test_that("log_lik accepts indexed element names and tuple slot names", {
  cols <- c("log_lik[1]", "log_lik[2]", "ll:1", "ll:2[1]", "ll:2[2]")
  draws <- array(seq_len(4 * 2 * length(cols)), dim = c(4L, 2L, length(cols)),
                 dimnames = list(NULL, NULL, cols))
  sampler <- array(0, dim = c(4L, 2L, 1L), dimnames = list(NULL, NULL, "lp__"))
  fit <- structure(list(
    draws = draws, sampler = sampler, columns = cols,
    chains = 2L, warmup = 0L, samples = 4L, thin = 1L, save_warmup = FALSE,
    warmup_draws = 0L, seed = 1L), class = "stanli_fit")
  expect_identical(dimnames(stanli:::log_lik.stanli_fit(fit, variable = "log_lik[1]"))[[3L]],
                   "log_lik[1]")
  expect_identical(dimnames(stanli:::log_lik.stanli_fit(fit, variable = "ll:1"))[[3L]], "ll:1")
  expect_identical(dimnames(stanli:::log_lik.stanli_fit(fit, variable = "ll:2"))[[3L]],
                   c("ll:2[1]", "ll:2[2]"))
  expect_identical(dimnames(stanli:::log_lik.stanli_fit(fit, variable = "ll"))[[3L]],
                   c("ll:1", "ll:2[1]", "ll:2[2]"))
  expect_error(stanli:::log_lik.stanli_fit(fit, variable = "log"), "No variable 'log'", fixed = TRUE)
})
