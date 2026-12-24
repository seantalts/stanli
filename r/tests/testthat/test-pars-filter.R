pars_filter_code <- "
parameters {
  real alpha;
  vector[3] beta;
  matrix[2, 2] M;
}
transformed parameters {
  vector[5] tp;
  for (i in 1:5)
    tp[i] = alpha + beta[1] * i;
}
model {
  alpha ~ std_normal();
  beta ~ std_normal();
  to_vector(M) ~ std_normal();
}
generated quantities {
  vector[2] gq;
  gq[1] = alpha - beta[2];
  gq[2] = M[1, 2] + M[2, 1];
}
"

pars_filter_model <- function() {
  skip_without_runtime()
  stanli_model(code = pars_filter_code)
}

test_that("sample_model pars inclusion matches unfiltered draws bit-for-bit", {
  m <- pars_filter_model()
  full <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                       refresh = 0)

  # Whole declared variable names (scalar + vector + matrix)
  sub_base <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                           refresh = 0, pars = c("alpha", "beta"))
  expect_identical(sub_base$columns, c("alpha", "beta[1]", "beta[2]", "beta[3]"))
  expect_identical(dim(sub_base$draws), c(40L, 2L, 4L))
  expect_identical(dimnames(sub_base$draws)[[3L]], sub_base$columns)
  expect_identical(sub_base$draws,
                   full$draws[, , sub_base$columns, drop = FALSE])
  expect_identical(sub_base$sampler, full$sampler)

  # Variable order follows model column order and duplicates deduplicate cleanly
  sub_ord <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                          refresh = 0, pars = c("gq", "M", "beta", "beta"))
  expect_identical(sub_ord$columns,
                   c("beta[1]", "beta[2]", "beta[3]",
                     "M[1,1]", "M[2,1]", "M[1,2]", "M[2,2]",
                     "gq[1]", "gq[2]"))
  expect_identical(dim(sub_ord$draws), c(40L, 2L, 9L))
  expect_identical(sub_ord$draws,
                   full$draws[, , sub_ord$columns, drop = FALSE])

  # Downstream summary, cstanfit metadata, extract (via rstan), and diagnostics work
  s <- summary(sub_base)
  expect_identical(s$variable, sub_base$columns)
  expect_equal(s$mean, summary(full)$mean[match(sub_base$columns, full$columns)])
  if (requireNamespace("rstan", quietly = TRUE)) {
    ext <- rstan::extract(as_stanfit(sub_base))
    expect_identical(sort(names(ext)), c("alpha", "beta", "lp__"))
    expect_identical(dim(ext$beta), c(80L, 3L))
    expect_equal(ext$beta, rstan::extract(as_stanfit(full))$beta)
  }
  meta <- as_cstanfit(sub_base)$metadata()
  expect_identical(meta$stan_variables, c("lp__", "alpha", "beta"))
  expect_identical(meta$stan_variable_sizes,
                   list(lp__ = 1L, alpha = 1L, beta = 3L))
  diag_txt <- capture.output(print(stanli_diagnose(sub_base)))
  expect_true(length(diag_txt) > 0L)

  # Boundary shapes: chains = 1, samples = 1
  sub_1 <- sample_model(m, chains = 1, seed = 1, warmup = 20, samples = 1,
                        refresh = 0, pars = c("alpha", "gq"))
  full_1 <- sample_model(m, chains = 1, seed = 1, warmup = 20, samples = 1,
                         refresh = 0)
  expect_identical(dim(sub_1$draws), c(1L, 1L, 3L))
  expect_identical(sub_1$draws, full_1$draws[, , sub_1$columns, drop = FALSE])
})

test_that("sample_model include = FALSE excludes declared variables", {
  m <- pars_filter_model()
  full <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                       refresh = 0)

  # Exclude a whole transformed parameters vector
  excl_tp <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                          refresh = 0, pars = "tp", include = FALSE)
  expect_false(any(startsWith(excl_tp$columns, "tp[")))
  expect_identical(dim(excl_tp$draws)[3L], length(m$columns) - 5L)
  expect_identical(excl_tp$draws,
                   full$draws[, , excl_tp$columns, drop = FALSE])

  # Exclude multiple declared variables
  excl_mix <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                           refresh = 0, pars = c("tp", "beta", "M"),
                           include = FALSE)
  expect_identical(excl_mix$columns, c("alpha", "gq[1]", "gq[2]"))
  expect_identical(excl_mix$draws,
                   full$draws[, , excl_mix$columns, drop = FALSE])

  # Empty selection (n_keep = 0) returns 0-column draws array with sampler intact
  excl_all <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                           refresh = 0,
                           pars = c("alpha", "beta", "M", "tp", "gq"),
                           include = FALSE)
  expect_identical(excl_all$columns, character(0))
  expect_identical(dim(excl_all$draws), c(40L, 2L, 0L))
  expect_identical(excl_all$sampler, full$sampler)
  expect_identical(as_cstanfit(excl_all)$metadata()$stan_variables, "lp__")

  empty_inc <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                            refresh = 0, pars = character(0), include = TRUE)
  expect_identical(empty_inc$columns, character(0))
  expect_identical(dim(empty_inc$draws), c(40L, 2L, 0L))
  expect_identical(empty_inc$sampler, full$sampler)
})

test_that("sample_model handles zero-size declared variables cleanly", {
  skip_without_runtime()
  zero_code <- "
  parameters {
    real alpha;
  }
  transformed parameters {
    vector[0] z;
  }
  model {
    alpha ~ std_normal();
  }
  "
  m <- stanli_model(code = zero_code)
  fit_both <- sample_model(m, chains = 2, seed = 1, warmup = 20, samples = 15,
                           refresh = 0, pars = c("alpha", "z"))
  expect_identical(fit_both$columns, "alpha")
  expect_identical(dim(fit_both$draws), c(15L, 2L, 1L))

  fit_zero_only <- sample_model(m, chains = 2, seed = 1, warmup = 20,
                                samples = 15, refresh = 0, pars = "z")
  expect_identical(fit_zero_only$columns, character(0))
  expect_identical(dim(fit_zero_only$draws), c(15L, 2L, 0L))
  expect_identical(fit_zero_only$sampler, fit_both$sampler)

  if (requireNamespace("rstan", quietly = TRUE)) {
    sm <- as_stanmodel(zero_code)
    sf <- rstan::sampling(sm, chains = 2, iter = 35, warmup = 20, seed = 1,
                          refresh = 0, pars = "z", include = FALSE)
    expect_identical(dimnames(as.array(sf))$parameters, c("alpha", "lp__"))
  }
})

test_that("sample_more preserves filtered columns and matches unfiltered runs", {
  m <- pars_filter_model()
  full <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 20,
                       refresh = 0)
  sub <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 20,
                      refresh = 0, pars = c("alpha", "gq"))

  more_full <- sample_more(full, samples = 15, refresh = 0)
  more_sub <- sample_more(sub, samples = 15, refresh = 0)

  expect_identical(more_sub$columns, c("alpha", "gq[1]", "gq[2]"))
  expect_identical(dim(more_sub$draws), c(35L, 2L, 3L))
  expect_identical(more_sub$draws,
                   more_full$draws[, , c("alpha", "gq[1]", "gq[2]"),
                                   drop = FALSE])
})

test_that("sample_model rejects invalid pars/include selections", {
  m <- pars_filter_model()
  run <- function(...) sample_model(m, chains = 1, seed = 1, warmup = 20,
                                    samples = 10, refresh = 0, ...)

  expect_error(run(pars = "nonesuch"), "unknown variable: nonesuch")
  expect_error(run(pars = "nonesuch", include = FALSE),
               "unknown variable: nonesuch")
  # Indexed element names are rejected (whole declared variable names only)
  expect_error(run(pars = "beta[2]"), "unknown variable: beta\\[2\\]")
  expect_error(run(pars = "beta[99]"), "unknown variable: beta\\[99\\]")
  expect_error(run(pars = NULL, include = FALSE), "pars must be specified")
  expect_error(run(pars = 1), "character vector")
  expect_error(run(pars = NA_character_), "character vector")
  expect_error(run(pars = c("alpha", NA)), "character vector")
  expect_error(run(pars = "alpha", include = NA), "TRUE or FALSE")
  expect_error(run(pars = "alpha", include = "yes"), "TRUE or FALSE")
  expect_error(run(pars = "alpha", include = c(TRUE, FALSE)), "TRUE or FALSE")
})

test_that("fixed_param_fit uses C transpose and supports pars/include filtering", {
  m <- pars_filter_model()
  fp_full <- sample_model(m, chains = 2, seed = 1, samples = 25, refresh = 0,
                          fixed_param = TRUE)
  expect_identical(dim(fp_full$draws), c(25L, 2L, length(m$columns)))
  expect_identical(dimnames(fp_full$draws)[[3L]], m$columns)
  # Algebraic invariant across columns verifies [iter, chain, var] C transpose
  for (i in 1:5) {
    expect_equal(fp_full$draws[, , paste0("tp[", i, "]")],
                 fp_full$draws[, , "alpha"] + fp_full$draws[, , "beta[1]"] * i,
                 tolerance = 1e-12)
  }
  expect_equal(fp_full$draws[, , "gq[1]"],
               fp_full$draws[, , "alpha"] - fp_full$draws[, , "beta[2]"],
               tolerance = 1e-12)

  fp_sub <- sample_model(m, chains = 2, seed = 1, samples = 25, refresh = 0,
                         fixed_param = TRUE, pars = c("alpha", "gq"))
  expect_identical(fp_sub$columns, c("alpha", "gq[1]", "gq[2]"))
  expect_identical(dim(fp_sub$draws), c(25L, 2L, 3L))
  expect_identical(fp_sub$draws,
                   fp_full$draws[, , c("alpha", "gq[1]", "gq[2]"),
                                 drop = FALSE])

  fp_excl <- sample_model(m, chains = 2, seed = 1, samples = 25, refresh = 0,
                          fixed_param = TRUE, pars = "tp", include = FALSE)
  expect_false(any(startsWith(fp_excl$columns, "tp[")))
  expect_identical(fp_excl$draws,
                   fp_full$draws[, , fp_excl$columns, drop = FALSE])
})

test_that("approximation_fit algorithms produce exact [iter, chain, var] arrays via C transpose", {
  m <- pars_filter_model()

  check_invariants <- function(fit, ndraw) {
    expect_identical(dim(fit$draws), c(as.integer(ndraw), 1L, length(m$columns)))
    expect_identical(dimnames(fit$draws)[[3L]], m$columns)
    for (i in 1:5) {
      expect_equal(fit$draws[, 1L, paste0("tp[", i, "]")],
                   fit$draws[, 1L, "alpha"] + fit$draws[, 1L, "beta[1]"] * i,
                   tolerance = 1e-12)
    }
    expect_equal(fit$draws[, 1L, "gq[1]"],
                 fit$draws[, 1L, "alpha"] - fit$draws[, 1L, "beta[2]"],
                 tolerance = 1e-12)
    expect_equal(fit$draws[, 1L, "gq[2]"],
                 fit$draws[, 1L, "M[1,2]"] + fit$draws[, 1L, "M[2,1]"],
                 tolerance = 1e-12)
  }

  lp_fit <- laplace_model(m, seed = 1, draws = 30, refresh = 0)
  check_invariants(lp_fit, 30L)

  pf_fit <- pathfinder_model(m, seed = 1, draws = 30, refresh = 0)
  check_invariants(pf_fit, dim(pf_fit$draws)[1L])

  vb_fit <- suppressWarnings(
    variational_model(m, seed = 1, iter = 200, draws = 30, refresh = 0))
  check_invariants(vb_fit, 30L)
})

test_that("as_draws_array include_sampler works with filtered fits and saved warmup", {
  m <- pars_filter_model()
  fit <- sample_model(m, chains = 2, seed = 1, warmup = 25, samples = 30,
                      save_warmup = TRUE, refresh = 0,
                      pars = c("alpha", "beta"))

  da_post <- stanli:::as_draws_array(fit, include_sampler = TRUE, inc_warmup = FALSE)
  expect_identical(unname(dim(da_post)),
                   c(30L, 2L, dim(fit$sampler)[3L] + 4L))
  expect_identical(dimnames(da_post)[[3L]],
                   c(dimnames(fit$sampler)[[3L]], fit$columns))
  expect_equal(as.numeric(unclass(da_post)[, , "alpha"]), as.numeric(fit$draws[26:55, , "alpha"]))
  expect_equal(as.numeric(unclass(da_post)[, , "lp__"]), as.numeric(fit$sampler[26:55, , "lp__"]))

  da_all <- stanli:::as_draws_array(fit, include_sampler = TRUE, inc_warmup = TRUE)
  expect_identical(unname(dim(da_all)),
                   c(55L, 2L, dim(fit$sampler)[3L] + 4L))
  expect_equal(as.numeric(unclass(da_all)[, , "alpha"]), as.numeric(fit$draws[, , "alpha"]))
  expect_equal(as.numeric(unclass(da_all)[, , "lp__"]), as.numeric(fit$sampler[, , "lp__"]))
})

test_that("as_stanmodel sampling and as_stanfit work with C-level pars filtering", {
  skip_without_runtime()
  skip_if_not_installed("rstan")

  sm <- as_stanmodel(pars_filter_code)
  sf_full <- rstan::sampling(sm, chains = 2, iter = 70, warmup = 30, seed = 1,
                             refresh = 0)
  sf_excl <- rstan::sampling(sm, chains = 2, iter = 70, warmup = 30, seed = 1,
                             refresh = 0, pars = "tp", include = FALSE)
  kept <- setdiff(dimnames(as.array(sf_full))$parameters,
                  paste0("tp[", 1:5, "]"))
  expect_identical(dimnames(as.array(sf_excl))$parameters, kept)
  expect_equal(as.array(sf_excl), as.array(sf_full)[, , kept, drop = FALSE])
  expect_equal(rstan::log_prob(sf_excl, rep(0, 8)),
               rstan::log_prob(sf_full, rep(0, 8)))

  # Direct as_stanfit() on a filtered stanli_fit
  m <- stanli_model(code = pars_filter_code)
  sub <- sample_model(m, chains = 2, seed = 1, warmup = 30, samples = 40,
                      refresh = 0, pars = c("alpha", "beta"))
  sf_sub <- as_stanfit(sub)
  expect_identical(dimnames(as.array(sf_sub))$parameters,
                   c("alpha", "beta[1]", "beta[2]", "beta[3]", "lp__"))
  expect_equal(rstan::log_prob(sf_sub, rep(0, 8)),
               log_prob_grad(m, rep(0, 8))$lp, tolerance = 1e-12)
  u <- seq(-0.4, 0.4, length.out = 8)
  expect_equal(rstan::constrain_pars(sf_excl, u),
               rstan::constrain_pars(sf_full, u), tolerance = 1e-14)
  expect_equal(rstan::constrain_pars(sf_sub, u),
               rstan::constrain_pars(sf_full, u), tolerance = 1e-14)
})
