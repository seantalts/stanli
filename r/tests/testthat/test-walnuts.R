walnuts_model <- function() {
  stanli_model(code = "
    parameters { real mu; real<lower=0> tau; }
    model { mu ~ normal(3, 2); tau ~ exponential(1); }
    generated quantities {
      real mu2 = 2 * mu;
      real z = normal_rng(0, 1);
    }")
}

walnuts_fit <- function(model = walnuts_model(), ...) {
  args <- utils::modifyList(list(model, chains = 2, seed = 7, warmup = 300,
                                 samples = 200, refresh = 0), list(...))
  do.call(sample_walnuts, args)
}

test_that("sample_walnuts returns a stanli_fit with WALNUTS's columns", {
  skip_without_runtime()
  model <- walnuts_model()
  fit <- walnuts_fit(model)
  expect_s3_class(fit, "stanli_fit")
  expect_identical(fit$algorithm, "walnuts")
  expect_identical(fit$sampler_backend, "walnuts")
  expect_identical(dim(fit$draws), c(200L, 2L, length(model$columns)))
  expect_identical(dimnames(fit$draws)[[3L]], model$columns)
  expect_identical(model$columns, c("mu", "tau", "mu2", "z"))
  expected_scols <- c("lp__", "accept_stat__", "stepsize__", "treedepth__",
                      "n_leapfrog__", "divergent__", "energy__",
                      "rev_fail__", "max_halvings__")
  expect_identical(dim(fit$sampler), c(200L, 2L, 9L))
  expect_identical(dimnames(fit$sampler)[[3L]], expected_scols)
  expect_identical(dim(fit$unconstrained), c(200L, 2L, 2L))
  expect_identical(fit$chains, 2L)
  expect_identical(fit$samples, 200L)
  expect_identical(fit$warmup, 300L)
  expect_identical(fit$max_error, 2)
  expect_identical(fit$metric, "diag_e")
  expect_length(fit$inv_metric, 2L)
  expect_true(all(vapply(fit$inv_metric, function(m) length(m) == 2L && all(is.finite(m) & m > 0), logical(1))))
  expect_null(fit$chain_seeds)
  expect_identical(fit$chain_id, 1L)
  step <- fit$sampler[, , "stepsize__"]
  expect_true(all(step > 0))
  expect_identical(apply(step, 2L, function(s) length(unique(s))), c(1L, 1L))
  expect_true(all(fit$sampler[, , "accept_stat__"] >= 0 & fit$sampler[, , "accept_stat__"] <= 1))
  expect_true(all(fit$sampler[, , "treedepth__"] >= 0 & fit$sampler[, , "treedepth__"] <= 10))
  expect_true(all(fit$sampler[, , "n_leapfrog__"] >= 1))
  expect_true(all(fit$sampler[, , "divergent__"] %in% c(0, 1)))
  expect_true(all(is.finite(fit$sampler[, , "energy__"])))
  expect_true(all(fit$sampler[, , "rev_fail__"] %in% c(0, 1)))
  expect_true(all(fit$sampler[, , "max_halvings__"] >= 0 & fit$sampler[, , "max_halvings__"] <= 5))
  expect_true(all(is.finite(fit$draws)))
  expect_length(fit$report$warmup_seconds, 2L)
  expect_length(fit$report$sampling_seconds, 2L)
  expect_true(all(is.finite(fit$report$warmup_seconds) & fit$report$warmup_seconds >= 0))
  expect_true(all(is.finite(fit$report$sampling_seconds) & fit$report$sampling_seconds >= 0))

  kept <- walnuts_fit(model, pars = c("mu", "mu2"))
  expect_identical(dimnames(kept$draws)[[3L]], c("mu", "mu2"))
  dropped <- walnuts_fit(model, pars = "z", include = FALSE)
  expect_identical(dimnames(dropped$draws)[[3L]], c("mu", "tau", "mu2"))
})

test_that("sample_walnuts draws are constrained and lp__ is the model's density", {
  skip_without_runtime()
  model <- walnuts_model()
  fit <- walnuts_fit(model)
  expect_equal(fit$draws[, , "mu"], fit$unconstrained[, , 1L])
  expect_equal(fit$draws[, , "tau"], exp(fit$unconstrained[, , 2L]))
  expect_identical(fit$draws[, , "mu2"], 2 * fit$draws[, , "mu"])
  z <- fit$draws[, , "z"]
  expect_gt(stats::sd(z), 0.5)
  expect_false(identical(z[, 1L], z[, 2L]))
  for (chain in 1:2) for (i in c(1L, 100L, 200L))
    expect_equal(unname(fit$sampler[i, chain, "lp__"]),
                 log_prob_grad(model, fit$unconstrained[i, chain, ])$lp)
})

test_that("sample_walnuts recovers a known posterior", {
  skip_without_runtime()
  fit <- sample_walnuts(walnuts_model(), chains = 4, seed = 3, warmup = 500,
                        samples = 1000, refresh = 0)
  s <- summary(fit)
  rownames(s) <- s$variable
  # mu ~ normal(3, 2) and tau ~ exponential(1): means 3 and 1, sds 2 and 1.
  truth <- list(mu = c(3, 2), tau = c(1, 1))
  for (name in names(truth)) {
    expect_lt(abs(s[name, "mean"] - truth[[name]][1L]),
              5 * s[name, "mcse_mean"])
    expect_lt(abs(s[name, "sd"] - truth[[name]][2L]), 5 * s[name, "mcse_sd"])
    expect_lt(s[name, "rhat"], 1.01)
  }
})

test_that("sample_walnuts is reproducible per seed and chains differ", {
  skip_without_runtime()
  model <- walnuts_model()
  a <- walnuts_fit(model, chains = 3)
  b <- walnuts_fit(model, chains = 3)
  expect_identical(a$draws, b$draws)
  expect_identical(a$sampler, b$sampler)
  other <- walnuts_fit(model, chains = 3, seed = 8)
  for (i in 1:3) for (j in 1:3) {
    expect_false(identical(a$unconstrained[, i, ], other$unconstrained[, j, ]))
    if (i < j)
      expect_false(identical(a$unconstrained[, i, ], a$unconstrained[, j, ]))
  }
})

test_that("sample_walnuts chain c uses chain_id + c - 1, as sample_model does", {
  skip_without_runtime()
  model <- walnuts_model()
  fit <- walnuts_fit(model, chains = 3)
  for (chain in 2:3) {
    one <- walnuts_fit(model, chains = 1, chain_id = chain)
    expect_identical(one$chain_id, as.integer(chain))
    expect_identical(one$draws[, 1L, ], fit$draws[, chain, ])
    expect_identical(one$sampler[, 1L, ], fit$sampler[, chain, ])
  }
  later <- walnuts_fit(model, chains = 2, chain_id = 2)
  expect_identical(later$draws[, 1L, ], fit$draws[, 2L, ])
})

test_that("sample_walnuts chain 1 starts where NUTS chain 1 starts", {
  skip_without_runtime()
  model <- walnuts_model()
  # A vanishing step leaves NUTS's one draw at its starting point.
  nuts <- sample_model(model, chains = 2, seed = 7, warmup = 0, samples = 1,
                       max_depth = 1, adapt_engaged = FALSE,
                       step_size = 1e-300, refresh = 0)
  start <- nuts$unconstrained[1L, , ]
  expect_true(all(start != 0))
  random <- walnuts_fit(model)
  given <- walnuts_fit(model, init = start)
  expect_identical(given$unconstrained, random$unconstrained)
  expect_identical(given$draws, random$draws)
  other <- walnuts_fit(model, init = start[2:1, ])
  expect_false(identical(other$unconstrained, random$unconstrained))
})

test_that("sample_walnuts takes init and init_radius", {
  skip_without_runtime()
  model <- walnuts_model()
  a <- walnuts_fit(model, init = c(0.5, -0.5))
  b <- walnuts_fit(model, init = matrix(c(0.5, -0.5), 2, 2, byrow = TRUE))
  expect_identical(a$draws, b$draws)
  expect_false(identical(a$draws, walnuts_fit(model)$draws))
  zero <- walnuts_fit(model, init_radius = 0)
  expect_identical(zero$draws, walnuts_fit(model, init = c(0, 0))$draws)
  expect_error(walnuts_fit(model, init = 1:3), "init must be")
  expect_error(walnuts_fit(model, init_radius = -1), "init_radius")
  expect_error(walnuts_fit(model, chain_id = 0), "chain_id")
})

test_that("sample_walnuts fits support diagnose and nuts_params but refuse sample_more", {
  skip_without_runtime()
  fit <- walnuts_fit()
  expect_error(sample_more(fit), "sample_more\\(\\) needs a NUTS fit.*walnuts")
  diag <- stanli_diagnose(fit)
  expect_s3_class(diag, "stanli_diagnose")
  expect_match(diag, "reversibility failure")
  # High rev_fail__ rate triggers a hint to raise max_error.
  noisy <- fit
  noisy$sampler[, , "rev_fail__"] <- 1
  noisy_diag <- stanli_diagnose(noisy)
  expect_match(noisy_diag, "Consider increasing max_error \\(currently 2\\)")
  np <- stanli:::nuts_params.stanli_fit(fit)
  expect_true(all(c("rev_fail__", "max_halvings__", "divergent__", "energy__") %in%
                  unique(np$Parameter)))
})

test_that("sample_walnuts uses Pathfinder starts with the requested seed and chain id", {
  skip_without_runtime()
  model <- walnuts_model()
  for (options in list(list(), list(num_iterations = 100L,
                                    num_elbo_draws = 10L,
                                    history_size = 3L, init_radius = 1))) {
    a <- walnuts_fit(model, chains = 2, seed = 303, chain_id = 5,
                     warmup = 30, samples = 10, pathfinder_init = options)
    starts <- .Call("stanli_r_pathfinder_inits", a$model$ptr, 303L, 2L,
                     stanli:::.pathfinder_init_options(options), 5L)
    explicit <- walnuts_fit(model, chains = 2, seed = 303, chain_id = 5,
                            warmup = 30, samples = 10, init = starts)
    expect_identical(a$unconstrained, explicit$unconstrained)
    expect_identical(a$draws, explicit$draws)
    expect_identical(a$sampler, explicit$sampler)
    again <- walnuts_fit(model, chains = 2, seed = 303, chain_id = 5,
                         warmup = 30, samples = 10, pathfinder_init = options)
    expect_identical(a$draws, again$draws)
    expect_false(identical(a$draws[, 1L, ], a$draws[, 2L, ]))
    one <- walnuts_fit(model, chains = 1, seed = 303, chain_id = 6,
                        warmup = 30, samples = 10, init = starts[2L, ])
    expect_identical(a$draws[, 2L, ], one$draws[, 1L, ])
  }
})

test_that("sample_walnuts runs Pathfinder after rebuilding random transformed data", {
  skip_without_runtime()
  model <- stanli_model(code = "
    transformed data { real center = normal_rng(0, 1); }
    parameters { real x; }
    model { x ~ normal(center, 1); }
    generated quantities { real location = center; }
  ", seed = 1)
  set.seed(21)
  before <- .Random.seed
  a <- walnuts_fit(model, chains = 2, seed = 12, warmup = 30,
                   samples = 10, pathfinder_init = list())
  starts <- .Call("stanli_r_pathfinder_inits", a$model$ptr, 12L, 2L,
                   stanli:::.pathfinder_init_options(list()), 1L)
  explicit <- walnuts_fit(a$model, chains = 2, seed = 12, warmup = 30,
                           samples = 10, init = starts)
  expect_identical(a$draws, explicit$draws)
  original <- walnuts_fit(model, chains = 2, seed = 1, warmup = 30,
                           samples = 10, pathfinder_init = list())
  expect_false(identical(a$draws[, , "location"],
                         original$draws[, , "location"]))
  expect_identical(.Random.seed, before)
})

test_that("sample_walnuts propagates Pathfinder initialization errors", {
  skip_without_runtime()
  model <- stanli_model(code = "
    parameters { real x; }
    model { target += negative_infinity(); }
  ")
  expect_error(walnuts_fit(model, chains = 1,
                           pathfinder_init = list(init_radius = 0)),
                "Pathfinder initialization failed", fixed = TRUE)
})

test_that("sample_walnuts validates Pathfinder options and explicit init exclusion", {
  skip_without_runtime()
  model <- walnuts_model()
  expect_error(walnuts_fit(model, init = c(0, 0), pathfinder_init = list()),
                "mutually exclusive", fixed = TRUE)
  for (value in list(1, list(1), list(not_an_option = 1),
                     list(num_iterations = 0), list(num_elbo_draws = 1.5),
                     list(history_size = TRUE), list(init_radius = NaN),
                     list(init_radius = -1)))
    expect_error(walnuts_fit(model, pathfinder_init = value), "pathfinder_init")
})

test_that("sample_walnuts fits convert to draws and cmdstanr-style objects", {
  skip_without_runtime()
  skip_if_not_installed("posterior")
  fit <- walnuts_fit()
  d <- posterior::as_draws_array(fit)
  expect_s3_class(d, "draws_array")
  expect_identical(posterior::variables(d), fit$columns)
  expect_identical(unname(posterior::niterations(d)), 200L)
  expect_identical(unname(posterior::nchains(d)), 2L)
  expect_identical(
    posterior::variables(posterior::as_draws_array(fit, include_sampler = TRUE)),
    c("lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__",
      "divergent__", "energy__", "rev_fail__", "max_halvings__", fit$columns)
  )

  cs <- as_cstanfit(fit)
  expect_identical(posterior::variables(cs$draws()), c("lp__", fit$columns))
  expect_identical(cs$summary("mu")$variable, "mu")
  expect_identical(cs$metadata()$engine, "walnuts")
  expected_diags <- sort(c("accept_stat__", "treedepth__", "stepsize__",
                           "divergent__", "n_leapfrog__", "energy__",
                           "rev_fail__", "max_halvings__"), method = "radix")
  expect_identical(cs$metadata()$sampler_diagnostics, expected_diags)
  expect_identical(dim(cs$sampler_diagnostics())[3L], 8L)
  expect_identical(cs$metadata()$metric, "diag_e")
  im <- cs$inv_metric()
  expect_length(im, 2L)
  expect_identical(dim(im[[1L]]), c(2L, 2L))
})

test_that("sample_walnuts fits convert to stanfit", {
  skip_without_runtime()
  skip_if_not_installed("rstan")
  fit <- walnuts_fit()
  sf <- as_stanfit(fit)
  expect_true(inherits(sf, "stanfit"))
  expect_identical(sf@stan_args[[1L]]$sampler_t, "WALNUTS")
  expect_null(sf@stan_args[[1L]]$control)
  expect_equal(as.vector(as.array(sf)[, , "mu"]), as.vector(fit$draws[, , "mu"]))
})

test_that("sample_walnuts checks its arguments", {
  skip_without_runtime()
  model <- walnuts_model()
  expect_error(sample_walnuts(list()), "stanli_model")
  expect_error(walnuts_fit(model, max_error = 0), "max_error")
  expect_error(walnuts_fit(model, chains = 0), "chains")
  expect_error(walnuts_fit(model, delta = 0.9), "delta is not available")
  expect_error(walnuts_fit(model, thin = 2, save_warmup = TRUE),
               "thin, save_warmup")
})

test_that("sample_walnuts prints progress only when refresh is positive", {
  skip_without_runtime()
  model <- walnuts_model()
  quiet <- capture.output(fit <- walnuts_fit(model, chains = 1))
  expect_identical(quiet, character(0))
  loud <- capture.output(fit <- walnuts_fit(model, chains = 1, refresh = 100))
  expect_true(any(grepl("Chain [1] Iteration:  500 / 500 [100%]  (Sampling)",
                        loud, fixed = TRUE)))
  expect_true(any(grepl("Chain [1] Iteration:    1 / 500 [  0%]  (Warmup)",
                        loud, fixed = TRUE)))
})

test_that("sample_walnuts selects columns after transformed-data RNG rebuild", {
  skip_without_runtime()
  code <- "
    transformed data { int<lower=1> k = 1 + poisson_rng(2); }
    parameters { vector[k] x; }
    model { x ~ std_normal(); }
    generated quantities { real s = sum(x); }"
  m <- stanli_model(code = code, seed = 1L)
  k0 <- length(m$columns) - 1L
  seed_b <- NULL
  k_b <- NULL
  for (cand in 2:50) {
    rebuilt <- stanli:::with_run_seed(m, cand)
    if (length(rebuilt$columns) != length(m$columns)) {
      seed_b <- cand
      k_b <- length(rebuilt$columns) - 1L
      break
    }
  }
  expect_false(is.null(seed_b))
  expect_false(identical(k_b, k0))

  expected_all <- c(paste0("x[", seq_len(k_b), "]"), "s")
  fit_all <- sample_walnuts(m, chains = 1, seed = seed_b, warmup = 10,
                            samples = 5, refresh = 0)
  expect_identical(fit_all$columns, expected_all)
  expect_identical(dim(fit_all$draws)[3L], length(expected_all))
  expect_identical(dimnames(fit_all$draws)[[3L]], expected_all)

  expected_x <- paste0("x[", seq_len(k_b), "]")
  fit_x <- sample_walnuts(m, chains = 1, seed = seed_b, warmup = 10,
                          samples = 5, refresh = 0, pars = "x")
  expect_identical(fit_x$columns, expected_x)
  expect_identical(dim(fit_x$draws)[3L], length(expected_x))
  expect_identical(dimnames(fit_x$draws)[[3L]], expected_x)
})

test_that("sample_walnuts parallel_chains matches sequential bitwise", {
  skip_without_runtime()
  model <- walnuts_model()
  seq_fit <- walnuts_fit(model, chains = 4, seed = 42, warmup = 80,
                         samples = 40, parallel_chains = 1)
  par2_fit <- walnuts_fit(model, chains = 4, seed = 42, warmup = 80,
                          samples = 40, parallel_chains = 2)
  par4_fit <- walnuts_fit(model, chains = 4, seed = 42, warmup = 80,
                          samples = 40, parallel_chains = 4)
  def_fit <- walnuts_fit(model, chains = 4, seed = 42, warmup = 80,
                         samples = 40)
  for (fit in list(par2_fit, par4_fit, def_fit)) {
    expect_identical(fit$draws, seq_fit$draws)
    expect_identical(fit$unconstrained, seq_fit$unconstrained)
    expect_identical(fit$sampler, seq_fit$sampler)
    expect_length(fit$report$sampling_seconds, 4L)
    expect_true(all(is.finite(fit$report$sampling_seconds) &
                    fit$report$sampling_seconds >= 0))
  }
  loud <- capture.output(
    walnuts_fit(model, chains = 2, seed = 42, warmup = 20, samples = 20,
                parallel_chains = 2, refresh = 20)
  )
  expect_true(any(grepl("Chain [1] Iteration:   40 / 40 [100%]  (Sampling)",
                        loud, fixed = TRUE)))
  expect_true(any(grepl("Chain [2] Iteration:   40 / 40 [100%]  (Sampling)",
                        loud, fixed = TRUE)))
  expect_error(walnuts_fit(model, parallel_chains = 0), "parallel_chains")
  expect_error(walnuts_fit(model, parallel_chains = -1), "parallel_chains")
  expect_error(walnuts_fit(model, parallel_chains = 1.5), "parallel_chains")
})
