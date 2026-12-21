# A NUTS fit as older versions saved it: no algorithm, sampler backend,
# chain id or metric.
legacy_fit <- function(sampler_names = c("lp__", "accept_stat__", "stepsize__",
                                         "treedepth__", "n_leapfrog__",
                                         "divergent__", "energy__")) {
  set.seed(11)
  columns <- c("mu", "theta[1]", "theta[2]")
  draws <- array(rnorm(30 * 2 * 3), c(30, 2, 3), dimnames = list(NULL, NULL, columns))
  sampler <- array(rnorm(30 * 2 * length(sampler_names)),
                   c(30, 2, length(sampler_names)),
                   dimnames = list(NULL, NULL, sampler_names))
  structure(list(draws = draws, sampler = sampler, columns = columns, model = NULL,
    unconstrained = array(0, c(30, 2, 3)), warmup = 10L, samples = 20L,
    thin = 1L, chains = 2L, save_warmup = TRUE, warmup_draws = 10L, seed = 1L,
    delta = 0.8, max_depth = 10L,
    report = list(warmup_seconds = 1:2, sampling_seconds = 3:4)),
    class = "stanli_fit")
}

test_that("fits that older versions saved still convert to every fit class", {
  fit <- legacy_fit()
  expect_identical(stanli:::fit_spec(fit), stanli:::fit_specs$sampling)
  expect_identical(stanli:::fit_metric(fit), "diag_e")
  meta <- as_cstanfit(fit)$metadata()
  expect_identical(meta$engine, "nuts")
  expect_identical(meta$metric, "diag_e")
  expect_identical(meta$sampler_diagnostics,
                   c("accept_stat__", "divergent__", "energy__", "n_leapfrog__",
                     "stepsize__", "treedepth__"))
  expect_s3_class(stanli:::as_rfit(fit), "stanli_rfit")
  skip_if_not_installed("rstan")
  sf <- as_stanfit(fit, model = NULL)
  expect_identical(sf@stan_args[[1L]]$sampler_t, "NUTS(diag_e)")
  expect_identical(sf@stan_args[[1L]]$control$metric, "diag_e")
})

test_that("the adapters share one check of a fit's arrays and metadata", {
  fit <- legacy_fit()
  fit$thin <- NULL
  expect_error(as_cstanfit(fit), "lacks sampling metadata")
  expect_s3_class(stanli:::as_rfit(fit), "stanli_rfit")
  # Each adapter needs only the fields that it reads: as_stanfit() reads
  # NUTS's delta, and as_cstanfit() and stanli:::as_rfit() the warmup draw count.
  fit <- legacy_fit()
  fit$delta <- NULL
  expect_s3_class(as_cstanfit(fit), "stanli_cstanfit")
  expect_s3_class(stanli:::as_rfit(fit), "stanli_rfit")
  fit <- legacy_fit()
  fit$warmup_draws <- NULL
  expect_error(as_cstanfit(fit), "lacks sampling metadata")
  expect_error(stanli:::as_rfit(fit), "lacks warmup metadata")
  fit <- legacy_fit()
  fit$samples <- 21L
  expect_error(as_cstanfit(fit), "sampling metadata do not agree")
  expect_s3_class(stanli:::as_rfit(fit), "stanli_rfit")
  fit <- legacy_fit()
  fit$warmup_draws <- 30L
  expect_error(stanli:::as_rfit(fit), "warmup metadata do not agree")
  # A NUTS fit needs its diagnostics for the sampling views, not for stanli:::as_rfit().
  fit <- legacy_fit("lp__")
  expect_error(as_cstanfit(fit), "sampling metadata do not agree")
  expect_s3_class(stanli:::as_rfit(fit), "stanli_rfit")
  skip_if_not_installed("rstan")
  fit <- legacy_fit()
  fit$thin <- NULL
  expect_error(as_stanfit(fit, model = NULL), "lacks sampling metadata")
  fit <- legacy_fit()
  fit$delta <- NULL
  expect_error(as_stanfit(fit, model = NULL), "lacks sampling metadata")
  fit <- legacy_fit()
  fit$warmup_draws <- NULL
  expect_s4_class(as_stanfit(fit, model = NULL), "stanfit")
})

test_that("nutpie and WALNUTS fits do not report a Stan metric", {
  nutpie <- legacy_fit()
  nutpie$algorithm <- "sampling"
  nutpie$sampler_backend <- "nutpie"
  nutpie["metric"] <- list(NULL)
  expect_identical(stanli:::fit_spec(nutpie), stanli:::fit_specs$nutpie)
  expect_null(stanli:::fit_metric(nutpie))
  cmd <- as_cstanfit(nutpie)
  expect_identical(cmd$metadata()$metric, NA_character_)
  expect_identical(cmd$metadata()$engine, "nuts")
  expect_error(cmd$inv_metric(), "sample_nutpie\\(\\) has no Stan inverse metric")
  expect_error(sample_more(nutpie), "sample_nutpie\\(\\) fits cannot be continued")
  # A fit that records its metric reports it, whatever made it.
  nutpie$metric <- "dense_e"
  expect_identical(as_cstanfit(nutpie)$metadata()$metric, "dense_e")

  walnuts <- legacy_fit(c("lp__", "stepsize__"))
  walnuts$algorithm <- "walnuts"
  walnuts$sampler_backend <- "walnuts"
  walnuts$delta <- NULL
  cmd <- as_cstanfit(walnuts)
  expect_identical(cmd$metadata()$metric, NA_character_)
  expect_identical(cmd$metadata()$engine, "walnuts")
  expect_identical(cmd$metadata()$sampler_diagnostics, character(0))
})

test_that("an unknown algorithm is an error", {
  fit <- legacy_fit()
  fit$algorithm <- "hmc"
  expect_error(stanli:::fit_spec(fit), "unknown algorithm 'hmc'")
  expect_error(as_cstanfit(fit), "unknown algorithm 'hmc'")
  args <- unclass(legacy_fit())[c("draws", "sampler", "unconstrained", "columns",
                                  "model", "seed", "report", "warmup", "samples",
                                  "thin", "chains")]
  expect_error(do.call(stanli:::new_stanli_fit, c(args, algorithm = "hmc")),
               "unknown algorithm 'hmc'")
  made <- do.call(stanli:::new_stanli_fit, args)
  expect_identical(made[c("algorithm", "sampler_backend", "chain_id",
                          "save_warmup", "warmup_draws")],
                   list(algorithm = "sampling", sampler_backend = "stan",
                        chain_id = 1L, save_warmup = FALSE, warmup_draws = 0L))
})

test_that("every producer records its algorithm, sampler backend and chain id", {
  skip_without_runtime()
  model <- stanli_model(code = "parameters { real mu; } model { mu ~ normal(0, 1); }")
  fits <- list(
    sampling = sample_model(model, chains = 1, warmup = 20, samples = 20,
                            seed = 1, refresh = 0, chain_id = 3L),
    fixed_param = sample_model(model, chains = 1, samples = 5, seed = 1,
                               refresh = 0, fixed_param = TRUE, chain_id = 3L),
    walnuts = sample_walnuts(model, chains = 1, warmup = 20, samples = 20,
                             seed = 1, refresh = 0, chain_id = 3L),
    pathfinder = pathfinder_model(model, seed = 1, draws = 50))
  backend <- c(sampling = "stan", fixed_param = "stan", walnuts = "walnuts",
               pathfinder = "stan")
  chain_id <- c(sampling = 3L, fixed_param = 3L, walnuts = 3L, pathfinder = 1L)
  for (name in names(fits)) {
    fit <- fits[[name]]
    expect_identical(fit$algorithm, name)
    expect_identical(fit$sampler_backend, backend[[name]])
    expect_identical(fit$chain_id, chain_id[[name]])
    expect_identical(stanli:::fit_spec(fit), stanli:::fit_specs[[name]])
    expect_true(all(c("warmup", "samples", "thin", "chains", "save_warmup",
                      "warmup_draws") %in% names(fit)))
  }
  expect_identical(as_cstanfit(fits$sampling)$metadata()$metric, "diag_e")
})
